import json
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
    """Project එකට අදාළ වැදගත් කරුණක් sessions අතර මතක තියාගන්න save කරනවා."""
    store = _load_store()
    store[key.strip()] = value.strip()
    MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    MEMORY_FILE.write_text(json.dumps(store, indent=2), encoding="utf-8")
    return {"status": "saved", "key": key, "total_memories": len(store)}


def recall_facts(query: str = "") -> dict:
    """Save කරපු project memories ආයේ ලබාගන්නවා."""
    store = _load_store()
    if not query.strip():
        return {"memories": store}

    q = query.lower()
    matched = {k: v for k, v in store.items() if q in k.lower() or q in v.lower()}
    return {"memories": matched}