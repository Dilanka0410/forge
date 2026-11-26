import json
import os
import uuid
from pathlib import Path

MEMORY_FILE = Path(".forge/memory.json")


def _load_store() -> dict[str, str]:
    if not MEMORY_FILE.is_file():
        return {}
    try:
        return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def remember_fact(key: str, value: str) -> dict:
    """Persist a cross-session project fact atomically."""
    store = _load_store()
    store[key.strip()] = value.strip()
    MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = MEMORY_FILE.with_name(f".{MEMORY_FILE.name}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(store, indent=2), encoding="utf-8")
    os.replace(tmp, MEMORY_FILE)
    return {"status": "saved", "key": key, "total_memories": len(store)}


def recall_facts(query: str = "") -> dict:
    """Retrieve persisted cross-session project memories."""
    store = _load_store()
    if not query.strip():
        return {"memories": store}

    q = query.lower()
    matched = {k: v for k, v in store.items() if q in k.lower() or q in v.lower()}
    return {"memories": matched}
