import hashlib
import json
import os
import re
import sys
import uuid
from pathlib import Path
from forge.sandbox.guard import WORKSPACE_ROOT, redact_secrets

OUTPUT_ARCHIVE_DIR = Path(".forge/outputs")
DEFAULT_CONTEXT_WINDOW = 128000
COMPACT_THRESHOLD_RATIO = 0.80

_TIKTOKEN_OFFLINE_FAILED = False
_TOKEN_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def load_forge_context(cwd: Path | None = None) -> str:
    """FR-09: Global -> Repo -> Local -> Nested Subdirectory FORGE.md hierarchy loader."""
    base = (cwd or Path.cwd()).resolve()
    candidates: list[Path] = [
        Path.home() / ".forge" / "FORGE.md",
        base / "FORGE.md",
        base / "FORGE.local.md",
    ]
    ignore = {".git", ".venv", "node_modules", "__pycache__", ".forge"}
    sub_mds: list[Path] = []
    for sub_md in base.rglob("FORGE.md"):
        if sub_md in candidates:
            continue
        if any(part in ignore for part in sub_md.parts):
            continue
        sub_mds.append(sub_md)

    sub_mds.sort(key=lambda p: (len(p.parts), str(p)))
    candidates.extend(sub_mds)

    sections = []
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve() if path.exists() else path
        if resolved in seen:
            continue
        seen.add(resolved)
        if path.is_file():
            content = path.read_text(encoding="utf-8", errors="replace").strip()
            if content:
                rel = path.name if path.parent == Path.home() / ".forge" else str(path.relative_to(base)).replace("\\", "/")
                sections.append(f"### Instructions from {rel}\n{redact_secrets(content)}")

    return "\n\n".join(sections)


def append_remember_rule(rule_text: str) -> str:
    """FR-09: /remember command appends persistent guidance directly to repo FORGE.md."""
    target = WORKSPACE_ROOT / "FORGE.md"
    existing = target.read_text(encoding="utf-8") if target.exists() else "# FORGE Project Memory\n"
    updated = existing.rstrip() + f"\n- {rule_text.strip()}\n"
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(updated, encoding="utf-8")
    os.replace(tmp, target)
    return f"Added rule to FORGE.md: '{rule_text.strip()}'"


def expand_at_mentions(user_input: str, cwd: Path | None = None) -> str:
    base = (cwd or Path.cwd()).resolve()
    mentions = re.findall(r"@([\w./\\-]+)", user_input)
    attached = []

    for rel_path in mentions:
        target = (base / rel_path).resolve()
        if target.is_file() and (target == base or base in target.parents) and ".env" not in target.name.lower():
            text = redact_secrets(target.read_text(encoding="utf-8", errors="replace"))
            if len(text) > 8000:
                text = text[:8000] + "\n...[truncated]..."
            attached.append(f"\n--- Attached File: {rel_path} ---\n{text}\n--- End of {rel_path} ---")

    return (user_input + "\n" + "\n".join(attached)) if attached else user_input


def get_compact_threshold_ratio(cwd: Path | None = None) -> float:
    """Read configurable auto-compaction threshold (default 0.80) from .forge/settings.json."""
    base = (cwd or Path.cwd()).resolve()
    for p in (Path.home() / ".forge" / "settings.json", base / ".forge" / "settings.json"):
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                ratio = float(data.get("context", {}).get("compactThreshold", COMPACT_THRESHOLD_RATIO))
                if 0.3 <= ratio <= 0.98:
                    return ratio
            except Exception:
                pass
    return COMPACT_THRESHOLD_RATIO


def _fast_provider_token_count(messages: list[dict], model: str = "openai/gpt-4o-mini") -> int:
    """Deterministic offline provider-aware token estimator (~4 chars/token + message framing)."""
    per_msg_overhead = 4 if "openai" in model or "gpt" in model else 5
    total = 3
    for m in messages:
        total += per_msg_overhead
        for key in ("role", "content", "name"):
            val = m.get(key)
            if isinstance(val, str) and val:
                words = _TOKEN_WORD_RE.findall(val)
                # Subword approximation: long identifiers split ~1 token per 4 chars
                toks = sum(max(1, (len(w) + 3) // 4) for w in words)
                total += toks
        if m.get("tool_calls"):
            total += max(8, len(json.dumps(m["tool_calls"])) // 4)
    return total


def count_exact_tokens(messages: list[dict], model: str = "openai/gpt-4o-mini") -> int:
    """FR-08: Provider-specific exact token counter via LiteLLM with instant offline fallback."""
    global _TIKTOKEN_OFFLINE_FAILED
    if not _TIKTOKEN_OFFLINE_FAILED:
        try:
            # Avoid 15s litellm import overhead if not already loaded unless tiktoken cache exists
            if "litellm" in sys.modules:
                import litellm
                return int(litellm.token_counter(model=model, messages=messages))
            tiktoken_cache = Path(os.environ.get("TIKTOKEN_CACHE_DIR", Path.home() / ".cache" / "tiktoken"))
            if tiktoken_cache.is_dir() and any(tiktoken_cache.iterdir()):
                import litellm
                return int(litellm.token_counter(model=model, messages=messages))
        except Exception:
            _TIKTOKEN_OFFLINE_FAILED = True
    return _fast_provider_token_count(messages, model=model)


def truncate_tool_output(raw_output: str, max_chars: int = 6000) -> str:
    """FR-08: Truncate huge tool outputs while archiving the full copy for retrieval via ReadOutput."""
    safe_out = redact_secrets(raw_output)
    if len(safe_out) <= max_chars:
        return safe_out

    OUTPUT_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    out_id = f"out_{uuid.uuid4().hex[:8]}"
    archive_path = OUTPUT_ARCHIVE_DIR / f"{out_id}.txt"
    archive_path.write_text(safe_out, encoding="utf-8")

    preview = safe_out[:max_chars]
    return (
        f"{preview}\n\n...[Output truncated ({len(safe_out)} chars total). "
        f"Full output saved under ID '{out_id}'. Call ReadOutput(output_id='{out_id}') to inspect]..."
    )


def read_archived_output(output_id: str, start_char: int = 0, length: int = 8000) -> dict:
    """Retrieve full copy of a truncated tool output."""
    clean_id = Path(output_id).name.replace(".txt", "")
    target = OUTPUT_ARCHIVE_DIR / f"{clean_id}.txt"
    if not target.is_file():
        return {"error": f"Archived output '{output_id}' not found."}
    text = target.read_text(encoding="utf-8", errors="replace")
    return {
        "output_id": clean_id,
        "total_chars": len(text),
        "content": text[start_char : start_char + length],
    }


def should_auto_compact(
    messages: list[dict],
    model: str = "openai/gpt-4o-mini",
    window_size: int = DEFAULT_CONTEXT_WINDOW,
    threshold_ratio: float | None = None,
) -> bool:
    ratio = threshold_ratio if threshold_ratio is not None else get_compact_threshold_ratio()
    used = count_exact_tokens(messages, model=model)
    return used >= int(window_size * ratio)


def _find_safe_split_index(messages: list[dict], desired_tail: int = 4) -> int:
    """Ensure compaction never cuts between an assistant tool_calls message and its tool responses."""
    idx = max(1, len(messages) - desired_tail)
    while idx > 1 and messages[idx].get("role") == "tool":
        idx -= 1
    return idx


def compact_messages(messages: list[dict], router) -> list[dict]:
    """FR-08: Auto-compact preserving static system prefix, original goal, plan, decisions, and unresolved errors."""
    if len(messages) <= 6:
        return messages

    system_msg = messages[0]
    first_user_goal = next((m for m in messages[1:] if m.get("role") == "user"), None)
    split_idx = _find_safe_split_index(messages, desired_tail=4)
    if split_idx <= 1:
        return messages

    recent_msgs = messages[split_idx:]
    old_msgs = messages[1:split_idx]

    summary_prompt = [
        {
            "role": "system",
            "content": (
                "Compact this coding session into a structured summary. You MUST preserve:\n"
                "1. Original Goal\n2. Approved Plan & To-Do Status\n"
                "3. Key Architectural/File Decisions\n4. Any Unresolved Errors."
            ),
        },
        {"role": "user", "content": redact_secrets(json.dumps(old_msgs, default=str))[:18000]},
    ]
    resp = router.chat(summary_prompt)
    summary_text = resp.choices[0].message.content or "Previous turns compacted."

    compacted = [system_msg]
    if first_user_goal and first_user_goal not in recent_msgs:
        compacted.append(first_user_goal)
    compacted.append({"role": "assistant", "content": f"[Compacted Context Summary]\n{summary_text}"})
    compacted.extend(recent_msgs)
    return compacted


class PromptCacheTracker:
    """FR-08: Track static prefix stability and provider prompt-cache hit rates (>= 60% target)."""

    def __init__(self):
        self.prefix_hashes: list[str] = []
        self.requests = 0
        self.prefix_hits = 0
        self.prompt_tokens = 0
        self.cached_tokens = 0

    def record_request(self, messages: list[dict], cached_tokens_from_api: int = 0, prompt_tokens_from_api: int = 0) -> None:
        self.requests += 1
        prefix_str = json.dumps(messages[:1], sort_keys=True) if messages else ""
        h = hashlib.sha256(prefix_str.encode("utf-8")).hexdigest()[:16]
        if self.prefix_hashes and self.prefix_hashes[-1] == h:
            self.prefix_hits += 1
        self.prefix_hashes.append(h)

        if prompt_tokens_from_api > 0:
            self.prompt_tokens += prompt_tokens_from_api
            self.cached_tokens += cached_tokens_from_api
        elif messages:
            sys_toks = count_exact_tokens(messages[:1])
            tot_toks = max(sys_toks, count_exact_tokens(messages))
            self.prompt_tokens += tot_toks
            if len(self.prefix_hashes) > 1 and self.prefix_hashes[-2] == h:
                self.cached_tokens += sys_toks

    @property
    def cache_hit_rate(self) -> float:
        if self.requests <= 1:
            return 1.0 if self.requests == 1 else 0.0
        if self.prompt_tokens > 0 and self.cached_tokens > 0:
            return round(self.cached_tokens / self.prompt_tokens, 4)
        return round(self.prefix_hits / max(1, self.requests - 1), 4)
