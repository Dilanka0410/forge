import json
import random
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable
from forge.sandbox.guard import redact_structure
from forge.context.loader import PromptCacheTracker, count_exact_tokens
from forge.config import get_configured_fallback_models


_STANDARD_MESSAGE_KEYS = {"role", "content", "tool_calls", "tool_call_id", "name"}
_STANDARD_TOOL_CALL_KEYS = {"id", "type", "function"}
_STANDARD_FUNCTION_KEYS = {"name", "arguments"}
RATE_LIMIT_BACKOFF_SCHEDULE = (4.0, 8.0, 16.0, 32.0)


class BudgetExceededError(Exception):
    pass


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True for LiteLLM RateLimitError or HTTP 429 rate-limit exceptions."""
    if type(exc).__name__ == "RateLimitError":
        return True
    if getattr(exc, "status_code", None) == 429:
        return True
    msg = str(exc).lower()
    return "429" in msg or "rate limit" in msg or "ratelimit" in msg or "too many requests" in msg


def _parse_retry_after_seconds(exc: Exception) -> float | None:
    """Extract retry-after duration (in seconds) from HTTP headers or error text."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is not None and hasattr(headers, "get"):
        raw_hdr = headers.get("retry-after") or headers.get("Retry-After")
        if raw_hdr is not None:
            try:
                return max(0.1, min(60.0, float(str(raw_hdr).strip())))
            except ValueError:
                pass

    msg = str(exc)
    m = re.search(
        r"(?:retry[- ]after[:=\s]+|try again in\s+)(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds?)?",
        msg,
        re.IGNORECASE,
    )
    if m:
        val = float(m.group(1))
        unit = (m.group(2) or "s").lower()
        if unit == "ms":
            val /= 1000.0
        return max(0.1, min(60.0, val))
    return None


def _is_retryable_error(exc: Exception) -> bool:
    if _is_rate_limit_error(exc):
        return True
    msg = str(exc).lower()
    status = getattr(exc, "status_code", None)
    if status in (429, 500, 502, 503, 504):
        return True
    return any(tok in msg for tok in ("429", "rate limit", "500", "502", "503", "504", "timeout", "temporarily"))


def _assemble_stream_response(
    stream_iter,
    on_token: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
):
    """Consume a LiteLLM streaming iterator, stream text tokens live, and assemble tool_calls."""
    content_parts: list[str] = []
    tc_map: dict[int, dict] = {}
    usage = None

    for chunk in stream_iter:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Cancelled via Esc during LLM stream.")
        if getattr(chunk, "usage", None) is not None:
            usage = chunk.usage
        choices = getattr(chunk, "choices", None)
        if not choices:
            continue
        delta = getattr(choices[0], "delta", None)
        if delta is None:
            continue

        c_delta = getattr(delta, "content", None)
        if isinstance(c_delta, str) and c_delta:
            content_parts.append(c_delta)
            if on_token is not None:
                on_token(c_delta)

        tc_deltas = getattr(delta, "tool_calls", None)
        if tc_deltas:
            for tc_d in tc_deltas:
                idx = int(getattr(tc_d, "index", 0) or 0)
                entry = tc_map.setdefault(
                    idx,
                    {"id": "", "type": "function", "name": "", "arguments": []},
                )
                if getattr(tc_d, "id", None):
                    entry["id"] = tc_d.id
                if getattr(tc_d, "type", None):
                    entry["type"] = tc_d.type
                fn_d = getattr(tc_d, "function", None)
                if fn_d is not None:
                    if getattr(fn_d, "name", None):
                        entry["name"] += fn_d.name
                    if getattr(fn_d, "arguments", None):
                        entry["arguments"].append(fn_d.arguments)

    content_str = "".join(content_parts)
    ordered_indices = sorted(tc_map.keys())
    tool_calls_objs = []
    tool_calls_dicts = []
    for idx in ordered_indices:
        raw = tc_map[idx]
        tc_id = raw["id"] or f"call_{idx}"
        tc_type = raw["type"] or "function"
        fn_name = raw["name"]
        fn_args = "".join(raw["arguments"])
        tool_calls_objs.append(
            SimpleNamespace(
                id=tc_id,
                type=tc_type,
                function=SimpleNamespace(name=fn_name, arguments=fn_args),
            )
        )
        tool_calls_dicts.append(
            {
                "id": tc_id,
                "type": tc_type,
                "function": {"name": fn_name, "arguments": fn_args},
            }
        )

    def _model_dump():
        payload: dict = {"role": "assistant", "content": content_str}
        if tool_calls_dicts:
            payload["tool_calls"] = tool_calls_dicts
        return payload

    msg = SimpleNamespace(
        content=content_str,
        tool_calls=tool_calls_objs or None,
        model_dump=_model_dump,
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


class ModelRouter:
    """FR-15: Multi-provider model router with role selection, jittered 429/5xx backoff, failover, and budget cap."""

    def __init__(
        self,
        models: list[str],
        budget_cap_usd: float = 0.60,
        max_retries: int = 4,
        role_models: dict[str, str] | None = None,
    ):
        self.models = models
        self.active_model = models[0] if models else ""
        self.budget_cap_usd = budget_cap_usd
        self.max_retries = max_retries
        self.role_models = role_models or self._load_role_models()
        self.total_tokens = 0
        self.total_cost_usd = 0.0
        self._lock = threading.Lock()
        self.cache_tracker = PromptCacheTracker()

    def _load_role_models(self) -> dict[str, str]:
        for path in (Path.home() / ".forge" / "settings.json", Path(".forge/settings.json")):
            if path.is_file():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    roles = data.get("models", {}).get("roles", {})
                    if isinstance(roles, dict):
                        return {str(k).lower(): str(v) for k, v in roles.items()}
                except Exception:
                    continue
        return {}

    def get_model_for_role(self, role: str) -> str:
        return self.role_models.get(role.lower(), self.models[0])

    def _sanitize_messages(self, messages: list[dict]) -> list[dict]:
        """Strip provider-specific extra fields and redact secrets before any LLM call."""
        normalized: list[dict] = []
        for msg in messages:
            raw = msg.model_dump() if hasattr(msg, "model_dump") else msg
            if not isinstance(raw, dict):
                normalized.append(raw)
                continue
            cleaned: dict = {}
            for key in _STANDARD_MESSAGE_KEYS:
                if key not in raw:
                    continue
                val = raw[key]
                if key == "tool_calls":
                    if not val:
                        continue
                    cleaned_tcs = []
                    for tc in val:
                        tc_raw = tc.model_dump() if hasattr(tc, "model_dump") else tc
                        if not isinstance(tc_raw, dict):
                            cleaned_tcs.append(tc_raw)
                            continue
                        tc_clean = {k: tc_raw[k] for k in _STANDARD_TOOL_CALL_KEYS if k in tc_raw}
                        if isinstance(tc_clean.get("function"), dict):
                            tc_clean["function"] = {
                                fk: tc_clean["function"][fk]
                                for fk in _STANDARD_FUNCTION_KEYS
                                if fk in tc_clean["function"]
                            }
                        cleaned_tcs.append(tc_clean)
                    cleaned[key] = cleaned_tcs
                elif key in ("name", "tool_call_id") and val is None:
                    continue
                else:
                    cleaned[key] = val
            normalized.append(cleaned)
        return redact_structure(normalized)

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        preferred_model: str | None = None,
        role: str | None = None,
        on_token: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ):
        with self._lock:
            if self.total_cost_usd >= self.budget_cap_usd:
                raise BudgetExceededError(
                    f"Budget cap reached (${self.total_cost_usd:.4f} / ${self.budget_cap_usd:.2f})."
                )

        import litellm
        litellm.suppress_debug_info = True
        litellm.drop_params = True

        safe_messages = self._sanitize_messages(messages)
        chosen = preferred_model or (self.get_model_for_role(role) if role else None)
        base_candidates = [chosen] + [m for m in self.models if m != chosen] if chosen else list(self.models)
        candidate_models = list(dict.fromkeys(base_candidates))
        last_error = None

        idx = 0
        while idx < len(candidate_models):
            model = candidate_models[idx]
            self.active_model = model
            for attempt in range(self.max_retries):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Cancelled via Esc before LLM request.")
                try:
                    kwargs: dict = {
                        "model": model,
                        "messages": safe_messages,
                        "timeout": 30,
                        "stream": True,
                        "reasoning_effort": "low",
                    }
                    if model.startswith("gemini/"):
                        kwargs["thinking"] = {"type": "enabled", "budget_tokens": 512}
                    if tools:
                        kwargs["tools"] = tools
                        kwargs["tool_choice"] = "auto"

                    raw_response = litellm.completion(**kwargs)
                    if not hasattr(raw_response, "choices") and hasattr(raw_response, "__iter__"):
                        response = _assemble_stream_response(
                            raw_response,
                            on_token=on_token,
                            cancel_event=cancel_event,
                        )
                    else:
                        response = raw_response
                        if on_token is not None:
                            content = getattr(response.choices[0].message, "content", None)
                            if isinstance(content, str) and content:
                                on_token(content)

                    usage = getattr(response, "usage", None)
                    toks = getattr(usage, "total_tokens", 0) if usage else 0
                    prompt_toks = getattr(usage, "prompt_tokens", 0) if usage else 0
                    cached_toks = 0
                    if usage is not None:
                        details = getattr(usage, "prompt_tokens_details", None)
                        if details is not None:
                            cached_toks = getattr(details, "cached_tokens", 0) or 0
                    if toks == 0:
                        toks = count_exact_tokens(safe_messages, model=model)

                    try:
                        cost = float(litellm.completion_cost(completion_response=response))
                    except Exception:
                        cost = (toks / 1_000_000) * 0.60  # Conservative fallback estimate

                    with self._lock:
                        self.total_tokens += int(toks)
                        self.total_cost_usd += cost
                        self.cache_tracker.record_request(
                            safe_messages,
                            cached_tokens_from_api=int(cached_toks),
                            prompt_tokens_from_api=int(prompt_toks),
                        )

                    return response

                except Exception as e:
                    last_error = e
                    short_err = str(e).splitlines()[0][:120]
                    if not _is_retryable_error(e):
                        print(f"  [Router] {model} non-retryable error ({short_err}); failing over")
                        break  # Fail over immediately on non-retryable error
                    if attempt + 1 < self.max_retries:
                        if _is_rate_limit_error(e) or getattr(e, "status_code", None) == 503:
                            hint = _parse_retry_after_seconds(e)
                            sched = RATE_LIMIT_BACKOFF_SCHEDULE[min(attempt, len(RATE_LIMIT_BACKOFF_SCHEDULE) - 1)]
                            delay = hint if hint is not None else round(sched + random.uniform(0, 0.5), 2)
                            print(
                                f"  [Router] {model} rate-limited/transient error; retrying in {delay:.1f}s "
                                f"(attempt {attempt + 1}/{self.max_retries})..."
                            )
                        else:
                            delay = (1.5 ** attempt) + random.uniform(0, 0.3)
                            print(f"  [Router] {model} retry {attempt + 1}/{self.max_retries} in {delay:.1f}s ({short_err})")
                        time.sleep(delay)
                    else:
                        print(f"  [Router] {model} exhausted {self.max_retries} attempt(s) ({short_err})")

            if last_error is not None and _is_rate_limit_error(last_error):
                for fb_model in get_configured_fallback_models(exclude=candidate_models):
                    candidate_models.append(fb_model)
                if idx + 1 < len(candidate_models):
                    next_model = candidate_models[idx + 1]
                    src_label = "primary model" if idx == 0 else model
                    print(f"  [Router] Rate limit on {src_label}; failing over to {next_model}")

            idx += 1

        raise RuntimeError(f"All providers failed. Last error: {last_error}")
