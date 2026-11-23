import json
import os
from pathlib import Path

SESSION_FILE = Path(".forge/last_session.json")


def save_session(messages: list[dict], total_cost_usd: float, total_tokens: int) -> None:
    """Session state එක atomic විදිහට disk එකට save කරනවා."""
    SESSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = SESSION_FILE.with_suffix(".tmp")
    payload = {
        "messages": messages,
        "total_cost_usd": total_cost_usd,
        "total_tokens": total_tokens,
    }
    tmp_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_file, SESSION_FILE)


def load_last_session() -> dict | None:
    """අන්තිමට save වුණු session එක load කරනවා (--resume සඳහා)."""
    if not SESSION_FILE.is_file():
        return None
    try:
        return json.loads(SESSION_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None