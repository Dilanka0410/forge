import copy
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

CHECKPOINT_FILE = Path(".forge/checkpoints.json")
TURN_ARCHIVE_FILE = Path(".forge/turn_snapshots.json")
_CHECKPOINT_LOCK = threading.RLock()


def _load_json(path: Path) -> list[dict]:
    with _CHECKPOINT_LOCK:
        if not path.is_file():
            return []
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return []


def _save_json(path: Path, items: list[dict]) -> None:
    with _CHECKPOINT_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:6]}.tmp")
        tmp.write_text(json.dumps(items[-100:], indent=2, default=str), encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.01)


def snapshot_file(path: Path) -> None:
    """Atomically snapshot a file's prior content before modifying it."""
    items = _load_json(CHECKPOINT_FILE)
    existed = path.exists()
    old_content = path.read_text(encoding="utf-8", errors="replace") if existed else None

    items.append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "path": str(path),
            "existed": existed,
            "content": old_content,
        }
    )
    _save_json(CHECKPOINT_FILE, items)


def record_turn_checkpoint(turn_number: int, messages: list[dict]) -> None:
    """FR-10: Record both conversation state and file checkpoint index at each turn."""
    turns = _load_json(TURN_ARCHIVE_FILE)
    file_cp_count = len(_load_json(CHECKPOINT_FILE))
    turns.append(
        {
            "turn": turn_number,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "file_checkpoint_index": file_cp_count,
            "messages": copy.deepcopy(messages),
        }
    )
    _save_json(TURN_ARCHIVE_FILE, turns)


def rewind_last(target_turn: int | None = None) -> tuple[str, list[dict] | None]:
    """FR-10: Restore both conversation and file state to an earlier turn (or undo last file edit)."""
    turns = _load_json(TURN_ARCHIVE_FILE)
    file_items = _load_json(CHECKPOINT_FILE)

    if turns:
        chosen = None
        if target_turn is not None:
            for idx, t in enumerate(turns):
                if t["turn"] == target_turn:
                    chosen = t
                    _save_json(TURN_ARCHIVE_FILE, turns[:idx])
                    break
        else:
            chosen = turns.pop()
            _save_json(TURN_ARCHIVE_FILE, turns)

        if chosen:
            cut_idx = chosen.get("file_checkpoint_index", 0)
            to_undo = file_items[cut_idx:]
            for cp in reversed(to_undo):
                target = Path(cp["path"])
                if not cp["existed"]:
                    if target.exists():
                        target.unlink()
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:6]}.tmp")
                    tmp.write_text(cp["content"] or "", encoding="utf-8")
                    os.replace(tmp, target)

            _save_json(CHECKPOINT_FILE, file_items[:cut_idx])
            return (
                f"Rewound to Turn {chosen['turn']}: Restored {len(to_undo)} file change(s) and conversation history.",
                chosen["messages"],
            )

    # Fallback: undo single last file checkpoint if no turn snapshot exists
    if not file_items:
        return "No checkpoints available to rewind.", None

    last = file_items.pop()
    _save_json(CHECKPOINT_FILE, file_items)
    target = Path(last["path"])

    if not last["existed"]:
        if target.exists():
            target.unlink()
        return f"Rewound: Deleted newly created file '{target.name}'.", None

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(last["content"] or "", encoding="utf-8")
    os.replace(tmp, target)
    return f"Rewound: Restored '{target.name}' to previous state.", None
