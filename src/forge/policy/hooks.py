import json
import subprocess
from pathlib import Path

HOOKS_FILE = Path(".forge/hooks.json")


def run_hooks(event: str, tool_name: str, args: dict) -> tuple[bool, str]:
    """'.forge/hooks.json' එකේ configure කරලා තියෙන pre_tool / post_tool hooks run කරනවා."""
    if not HOOKS_FILE.is_file():
        return True, ""

    try:
        config = json.loads(HOOKS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return True, ""

    hooks = config.get(event, [])
    target_path = str(args.get("path", ""))

    for hook in hooks:
        if hook.get("tool") not in ("*", tool_name):
            continue
        cmd = hook.get("command", "").format(tool=tool_name, path=target_path)
        if not cmd:
            continue

        proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=15)
        if proc.returncode != 0 and event == "pre_tool":
            reason = proc.stderr.strip() or proc.stdout.strip() or "Blocked by pre_tool hook."
            return False, f"Hook Blocked ({cmd}): {reason}"

    return True, ""