import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

SESSION_FILE = Path(".forge/last_session.json")
_SESSION_LOCK = threading.RLock()


def save_session(
    messages: list[dict],
    total_cost_usd: float,
    total_tokens: int,
    turn_count: int = 0,
    permission_mode: str | None = None,
) -> None:
    """Atomically persist session state to disk (crash-safe against kill -9)."""
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "turn_count": turn_count,
        "permission_mode": permission_mode,
        "messages": messages,
        "total_cost_usd": total_cost_usd,
        "total_tokens": total_tokens,
    }
    with _SESSION_LOCK:
        SESSION_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = SESSION_FILE.with_name(f".{SESSION_FILE.name}.{uuid.uuid4().hex[:6]}.tmp")
        tmp_file.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(tmp_file, SESSION_FILE)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.01)


def load_last_session() -> dict | None:
    """Load the most recently saved session state for --resume."""
    with _SESSION_LOCK:
        if not SESSION_FILE.is_file():
            return None
        try:
            return json.loads(SESSION_FILE.read_text(encoding="utf-8"))
        except Exception:
            return None
