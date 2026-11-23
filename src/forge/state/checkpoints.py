import json
from datetime import datetime, timezone
from pathlib import Path

CHECKPOINT_FILE = Path(".forge/checkpoints.json")


def _load_checkpoints() -> list[dict]:
    if not CHECKPOINT_FILE.is_file():
        return []
    try:
        return json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_checkpoints(items: list[dict]) -> None:
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_FILE.write_text(json.dumps(items[-30:], indent=2), encoding="utf-8")


def snapshot_file(path: Path) -> None:
    """File එකක් වෙනස් කරන්න කලින් පරණ state එක checkpoint එකක් විදිහට save කරනවා."""
    items = _load_checkpoints()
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
    _save_checkpoints(items)


def rewind_last() -> str:
    """අන්තිමට AI එක කරපු file වෙනස undo (rollback) කරනවා."""
    items = _load_checkpoints()
    if not items:
        return "No checkpoints available to rewind."

    last = items.pop()
    _save_checkpoints(items)
    target = Path(last["path"])

    if not last["existed"]:
        if target.exists():
            target.unlink()
        return f"Rewound: Deleted newly created file '{target.name}'."

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(last["content"] or "", encoding="utf-8")
    return f"Rewound: Restored '{target.name}' to previous state ({last['timestamp']})."