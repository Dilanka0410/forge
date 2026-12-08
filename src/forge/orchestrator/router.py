import asyncio
import json
import logging
import os
import random
import re
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Callable
from forge.sandbox.guard import redact_structure
from forge.context.loader import PromptCacheTracker, count_exact_tokens
from forge.config import (
    clean_env_value,
    get_configured_fallback_models,
    infer_provider_from_model,
    is_cross_provider_fallback_enabled,
)


_STANDARD_MESSAGE_KEYS = {"role", "content", "tool_calls", "tool_call_id", "name"}
_STANDARD_TOOL_CALL_KEYS = {"id", "type", "function"}
_STANDARD_FUNCTION_KEYS = {"name", "arguments"}
RATE_LIMIT_BACKOFF_SCHEDULE = (2.0, 4.0, 8.0)


class BudgetExceededError(Exception):
    pass


class UserCancelledError(InterruptedError):
    """Raised when the user interrupts execution (Esc / Ctrl+C); never a provider error."""

    def __init__(self, message: str = "Cancelled by user.", partial_content: str = ""):
        super().__init__(message)
        self.partial_content = partial_content


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True for LiteLLM RateLimitError or HTTP 429 rate-limit exceptions."""
    if type(exc).__name__ == "RateLimitError":
        return True
    if getattr(exc, "status_code", None) == 429:
        return True
    msg = str(exc).lower()
    return "429" in msg or "rate limit" in msg or "ratelimit" in msg or "too many requests" in msg


def _parse_retry_after_seconds(exc: Exception) -> float | None:
    """Extract retry-after duration (in seconds) from HTTP headers, Gemini retryDelay JSON, or error text."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is not None and hasattr(headers, "get"):
        raw_hdr = headers.get("retry-after") or headers.get("Retry-After")
        if raw_hdr is not None:
            try:
                return max(0.1, min(65.0, float(str(raw_hdr).strip())))
            except ValueError:
                pass

    msg = str(exc)
    # Match prose hints such as "Please retry in 37.406928343s." or "Retry-After: 5s" or "try again in 12s"
    m = re.search(
        r"(?:please\s+retry\s+in|retry[- ]?(?:after|in)|try again in)[:=\s]+(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds?)?",
        msg,
        re.IGNORECASE,
    )
    if m:
        val = float(m.group(1))
        unit = (m.group(2) or "s").lower()
        if unit == "ms":
            val /= 1000.0
        pad = 0.5 if val >= 10.0 else 0.0
        return max(0.1, min(65.0, round(val + pad, 2)))

    # Match Google RPC JSON `"retryDelay": "37s"`
    m_json = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)\s*(ms|s)?"', msg, re.IGNORECASE)
    if m_json:
        val = float(m_json.group(1))
        unit = (m_json.group(2) or "s").lower()
        if unit == "ms":
            val /= 1000.0
        pad = 0.5 if val >= 5.0 else 0.0
        return max(0.1, min(65.0, round(val + pad, 2)))
    return None


def _summarize_error(exc: Exception | None, max_len: int = 200) -> str:
    """Extract a clean single-line error message without dumping multi-line JSON payloads."""
    if exc is None:
        return "unknown error"
    raw = str(exc)
    # Unwrap JSON `"message": "..."` if present (e.g. Google/OpenAI raw HTTP JSON bodies)
    msg_match = re.search(r'"message"\s*:\s*"([^"]+)"', raw)
    if msg_match:
        extracted = msg_match.group(1).replace("\\n", " ").strip()
    else:
        extracted = " ".join(line.strip() for line in raw.splitlines() if line.strip())
    for prefix in ("litellm.MidStreamFallbackError:", "litellm.RateLimitError:", "vertex_ai_betaException -"):
        extracted = extracted.replace(prefix, "").strip()
    if len(extracted) > max_len:
        extracted = extracted[: max_len - 3].rstrip() + "..."
    return extracted or type(exc).__name__


_NON_RETRYABLE_ERROR_NAMES = frozenset(
    {
        "NotFoundError",
        "AuthenticationError",
        "BadRequestError",
        "PermissionDeniedError",
        "UnprocessableEntityError",
    }
)
_NON_RETRYABLE_STATUS_CODES = frozenset({400, 401, 403, 404, 422})
_DISABLEABLE_ERROR_CLASSES = frozenset({"auth_error", "bad_request", "model_not_found"})


def classify_error(exc: Exception | None) -> str:
    """Classify an exception into user_cancelled, auth_error, rate_limit, transient, bad_request, model_not_found, or unknown."""
    if exc is None:
        return "unknown"
    if isinstance(exc, (UserCancelledError, InterruptedError, asyncio.CancelledError, KeyboardInterrupt)):
        return "user_cancelled"

    ename = type(exc).__name__
    status = getattr(exc, "status_code", None)
    msg = str(exc).lower()

    if ename in ("AuthenticationError", "PermissionDeniedError") or status in (401, 403):
        return "auth_error"
    if ename == "NotFoundError" or status == 404:
        return "model_not_found"
    if ename in ("BadRequestError", "UnprocessableEntityError") or status in (400, 422):
        return "bad_request"
    if _is_rate_limit_error(exc):
        return "rate_limit"
    if (
        isinstance(exc, (ConnectionError, TimeoutError))
        or ename in ("APIConnectionError", "ServiceUnavailableError", "InternalServerError", "Timeout")
        or status in (500, 502, 503, 504)
    ):
        return "transient"
    if any(tok in msg for tok in ("invalid api key", "api key not valid", "unauthorized", "authentication")):
        return "auth_error"
    if "not found" in msg and "model" in msg:
        return "model_not_found"
    if any(tok in msg for tok in ("500", "502", "503", "504", "timeout", "timed out", "connection", "temporarily")):
        return "transient"
    return "unknown"


def _is_non_retryable_model_error(exc: Exception) -> bool:
    """Return True only for auth_error, bad_request, or model_not_found."""
    return classify_error(exc) in _DISABLEABLE_ERROR_CLASSES


def _is_retryable_error(exc: Exception) -> bool:
    kind = classify_error(exc)
    return kind in ("rate_limit", "transient")


def _supports_reasoning_effort(model: str) -> bool:
    """Pass reasoning_effort only for reasoning-capable model families (o1, o3, gpt-5, gemini-2.5)."""
    m = (model or "").lower()
    if "gpt-4o" in m:
        return False
    return any(tok in m for tok in ("o1", "o3", "gpt-5", "gemini-2.5"))


def _is_ollama_available() -> bool:
    """Return True if OLLAMA_API_BASE is set or http://localhost:11434 responds within 0.2s."""
    if clean_env_value(os.environ.get("OLLAMA_API_BASE")):
        return True
    try:
        with urllib.request.urlopen("http://localhost:11434", timeout=0.2):
            return True
    except Exception:
        return False


def _assemble_stream_response(
    stream_iter,
    on_token: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
):
    """Consume a LiteLLM streaming iterator, stream text tokens live, and close stream on exit/cancel."""
    content_parts: list[str] = []
    tc_map: dict[int, dict] = {}
    usage = None

    try:
        for chunk in stream_iter:
            if cancel_event is not None and cancel_event.is_set():
                raise UserCancelledError(
                    "Cancelled via Esc during LLM stream.",
                    partial_content="".join(content_parts),
                )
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
    finally:
        close_fn = getattr(stream_iter, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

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


def _get_provider_step_delay(model: str) -> float:
    """Return minimum inter-call spacing (seconds) for free-tier rate-limited providers."""
    raw = clean_env_value(os.environ.get("FORGE_STEP_DELAY", ""))
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    if (model or "").startswith(("gemini/", "groq/")):
        return 2.0
    return 0.0


def _format_provider_error_hint(provider: str, model: str, exc: Exception | None) -> str:
    """Build a clear, error-specific explanation without false credential advice on non-auth errors."""
    prov = provider or infer_provider_from_model(model) or "unknown"
    short_err = _summarize_error(exc, max_len=200)
    kind = classify_error(exc)

    if kind == "auth_error":
        action = f"Check your {prov.upper()} API key or run '/key {prov} <API_KEY>'."
    elif kind == "rate_limit":
        action = "Rate limit/quota reached; wait a moment and retry or switch models with '/model'."
    elif kind == "model_not_found":
        action = f"Model '{model}' was not found or is unavailable; switch models with '/model'."
    elif kind == "bad_request":
        action = "Provider rejected the request (400 Bad Request); check parameters or switch models with '/model'."
    elif kind == "transient":
        action = "Temporary network/server error after retries; please try again."
    else:
        action = "Check the error details above or switch models with '/model'."

    if not is_cross_provider_fallback_enabled():
        fb_note = "Cross-provider fallback is disabled (set FORGE_ALLOW_CROSS_PROVIDER_FALLBACK=1 to enable)."
        return f"Provider '{prov}' failed on model '{model}' ({short_err}). {action} {fb_note}"
    return f"Provider '{prov}' failed on model '{model}' ({short_err}). {action}"


class ModelRouter:
    """FR-15: Multi-provider model router with role selection, strict provider isolation, jittered backoff, and budget cap."""

    def __init__(
        self,
        models: list[str],
        budget_cap_usd: float = 0.60,
        max_retries: int = 4,
        role_models: dict[str, str] | None = None,
        strict_provider: bool | None = None,
    ):
        self.models = list(models)
        self.active_model = models[0] if models else ""
        self.budget_cap_usd = budget_cap_usd
        self.max_retries = max_retries
        self.role_models = role_models or self._load_role_models()
        self.strict_provider = strict_provider
        self._disabled_models: set[str] = set()
        self._last_llm_call_ts: float | None = None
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
        chosen = self.role_models.get(role.lower())
        if chosen and chosen not in self._disabled_models:
            return chosen
        for m in self.models:
            if m not in self._disabled_models:
                return m
        return self.models[0] if self.models else ""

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
        logging.getLogger("LiteLLM").setLevel(logging.ERROR)
        logging.getLogger("litellm").setLevel(logging.ERROR)

        allow_cross = is_cross_provider_fallback_enabled()
        safe_messages = self._sanitize_messages(messages)
        chosen = preferred_model or (self.get_model_for_role(role) if role else None)
        if chosen in self._disabled_models:
            chosen = None

        primary_ref = self.models[0] if self.models else (chosen or "")
        active_prov = infer_provider_from_model(primary_ref) if primary_ref else ""
        strict = (not allow_cross) and bool(self.strict_provider)
        if strict and chosen and active_prov and infer_provider_from_model(chosen) != active_prov:
            # Keep strict lock to primary provider when FORGE_MODEL/FORGE_PROVIDER is active
            chosen = self.models[0] if self.models else chosen

        base_candidates = [chosen] + [m for m in self.models if m != chosen] if chosen else list(self.models)
        if strict and active_prov:
            base_candidates = [m for m in base_candidates if infer_provider_from_model(m) == active_prov]

        explicit_primary = chosen or (base_candidates[0] if base_candidates else None)
        ollama_ok: bool | None = None

        candidate_models: list[str] = []
        for m in dict.fromkeys(base_candidates):
            if m in self._disabled_models:
                continue
            if m.startswith("ollama/") and m != explicit_primary:
                if ollama_ok is None:
                    ollama_ok = _is_ollama_available()
                if not ollama_ok:
                    continue
            candidate_models.append(m)

        if not candidate_models and allow_cross:
            for fb in get_configured_fallback_models(exclude=list(self._disabled_models)):
                if fb not in self._disabled_models:
                    candidate_models.append(fb)

        last_error = None
        disabled_during_call = False

        idx = 0
        while idx < len(candidate_models):
            model = candidate_models[idx]
            self.active_model = model
            long_wait_used = False
            for attempt in range(self.max_retries):
                if cancel_event is not None and cancel_event.is_set():
                    raise UserCancelledError("Cancelled via Esc before LLM request.")
                try:
                    min_spacing = _get_provider_step_delay(model)
                    if min_spacing > 0 and self._last_llm_call_ts is not None:
                        elapsed = time.monotonic() - self._last_llm_call_ts
                        remaining = min_spacing - elapsed
                        if remaining > 0.01:
                            time.sleep(remaining)
                            if cancel_event is not None and cancel_event.is_set():
                                raise UserCancelledError("Cancelled via Esc during pacing delay.")

                    kwargs: dict = {
                        "model": model,
                        "messages": safe_messages,
                        "timeout": 30,
                        "stream": True,
                    }
                    if _supports_reasoning_effort(model):
                        kwargs["reasoning_effort"] = "low"
                    if model.startswith("gemini/"):
                        gemini_key = clean_env_value(os.environ.get("GEMINI_API_KEY"))
                        kwargs["api_key"] = gemini_key or os.environ.get("GEMINI_API_KEY")
                        kwargs["vertex_project"] = None
                        kwargs["vertex_location"] = None
                        if "gemini-2.5" in model.lower():
                            kwargs["thinking"] = {"type": "enabled", "budget_tokens": 512}
                    if tools:
                        kwargs["tools"] = tools
                        kwargs["tool_choice"] = "auto"

                    self._last_llm_call_ts = time.monotonic()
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
                        if disabled_during_call or (self.models and self.models[0] in self._disabled_models):
                            self.models = [model] + [
                                m for m in self.models if m != model and m not in self._disabled_models
                            ]
                            self.active_model = model
                            for rk, rv in list(self.role_models.items()):
                                if rv in self._disabled_models:
                                    self.role_models[rk] = model

                    return response

                except (UserCancelledError, InterruptedError, asyncio.CancelledError, KeyboardInterrupt):
                    # User cancellation must never disable a model, trigger failover, or be reported as provider error
                    self._last_llm_call_ts = None
                    raise

                except Exception as e:
                    last_error = e
                    short_err = _summarize_error(e, max_len=120)
                    err_kind = classify_error(e)
                    if not _is_retryable_error(e):
                        if err_kind in _DISABLEABLE_ERROR_CLASSES:
                            disabled_during_call = True
                            with self._lock:
                                self._disabled_models.add(model)
                                self.models = [m for m in self.models if m not in self._disabled_models]
                                for rk, rv in list(self.role_models.items()):
                                    if rv == model:
                                        self.role_models.pop(rk, None)
                            print(f"  [Router] {model} {err_kind} ({short_err}); disabled for session, failing over")
                        else:
                            print(f"  [Router] {model} non-retryable error ({short_err}); failing over")
                        break  # Fail over immediately on non-retryable error
                    if attempt + 1 < self.max_retries:
                        err_lower = str(e).lower()
                        if "perday" in err_lower or '"quotavalue": "0"' in err_lower or "limit: 0" in err_lower:
                            print(f"  [Router] {model} daily/zero quota exhausted ({short_err}); failing over")
                            break
                        hint = _parse_retry_after_seconds(e)
                        if hint is not None and hint >= 15.0:
                            if long_wait_used:
                                print(f"  [Router] {model} still rate-limited after waiting ({short_err}); failing over")
                                break
                            long_wait_used = True
                        sched = RATE_LIMIT_BACKOFF_SCHEDULE[min(attempt, len(RATE_LIMIT_BACKOFF_SCHEDULE) - 1)]
                        delay = hint if hint is not None else round(sched + random.uniform(0, 0.5), 2)
                        if _is_rate_limit_error(e) or getattr(e, "status_code", None) == 503:
                            print(
                                f"  [Router] {model} rate-limited/transient error; retrying in {delay:.1f}s "
                                f"(attempt {attempt + 1}/{self.max_retries})..."
                            )
                        else:
                            print(f"  [Router] {model} temporary error; retry {attempt + 1}/{self.max_retries} in {delay:.1f}s ({short_err})")
                        time.sleep(delay)
                        # Advance virtual timestamp by `delay` so mocked time tests & retries don't double-sleep
                        if self._last_llm_call_ts is not None:
                            self._last_llm_call_ts -= delay
                    else:
                        print(f"  [Router] {model} exhausted {self.max_retries} attempt(s) ({short_err})")

            # Reset spacing tracker when switching to a fallback model
            self._last_llm_call_ts = None

            if last_error is not None and (
                _is_rate_limit_error(last_error) or (allow_cross and _is_non_retryable_model_error(last_error))
            ):
                exclude_set = set(candidate_models) | set(self._disabled_models)
                for fb_model in get_configured_fallback_models(
                    exclude=list(exclude_set),
                    active_model=model,
                    for_rate_limit=_is_rate_limit_error(last_error),
                ):
                    if fb_model.startswith("ollama/"):
                        if ollama_ok is None:
                            ollama_ok = _is_ollama_available()
                        if not ollama_ok:
                            continue
                    if fb_model not in candidate_models:
                        candidate_models.append(fb_model)
                if idx + 1 < len(candidate_models):
                    next_model = candidate_models[idx + 1]
                    src_label = "primary model" if idx == 0 else model
                    reason = "Rate limit" if _is_rate_limit_error(last_error) else "Unavailable model"
                    print(f"  [Router] {reason} on {src_label}; failing over to {next_model}")

            idx += 1

        failed_model = candidate_models[-1] if candidate_models else (primary_ref or "unknown")
        failed_prov = infer_provider_from_model(failed_model) or "unknown"
        hint = _format_provider_error_hint(failed_prov, failed_model, last_error)
        print(f"  [Router] {hint}")
        raise RuntimeError(f"All providers failed. {hint}")
