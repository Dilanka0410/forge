import json
import subprocess
from pathlib import Path

VALID_HOOK_EVENTS = {
    "SessionStart",
    "UserPromptSubmit",
    "PreToolUse",
    "PostToolUse",
    "Stop",
    "SubagentStop",
}


def _load_all_hooks() -> dict[str, list[dict]]:
    merged: dict[str, list[dict]] = {ev: [] for ev in VALID_HOOK_EVENTS}
    candidates = [
        Path.home() / ".forge" / "hooks.json",
        Path(".forge/hooks.json"),
        Path(".forge/settings.json"),
    ]
    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                source = data.get("hooks", data) if path.name == "settings.json" else data
                if isinstance(source, dict):
                    for ev in VALID_HOOK_EVENTS:
                        entries = source.get(ev, [])
                        if isinstance(entries, list):
                            merged[ev].extend(entries)
            except Exception:
                continue
    return merged


def run_hooks(event: str, payload: dict) -> tuple[bool, str]:
    """FR-11: Run user shell hooks passing JSON on stdin. Exit code 2 blocks and returns stderr."""
    if event not in VALID_HOOK_EVENTS:
        return True, ""

    hooks_by_event = _load_all_hooks()
    entries = hooks_by_event.get(event, [])
    if not entries:
        return True, ""

    tool_name = payload.get("tool_name", "")
    stdin_json = json.dumps({"event": event, **payload})

    for entry in entries:
        matcher = entry.get("tool", "*")
        if tool_name and matcher not in ("*", tool_name):
            continue

        cmd = entry.get("command", "")
        if not cmd:
            continue

        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                input=stdin_json,
                capture_output=True,
                text=True,
                timeout=15,
            )
            if proc.returncode == 2:
                feedback = proc.stderr.strip() or proc.stdout.strip() or f"Blocked by {event} hook."
                return False, feedback
        except subprocess.TimeoutExpired:
            return False, f"Hook timed out ({event}: {cmd})"
        except Exception as e:
            return False, f"Hook execution error: {e}"

    return True, ""
