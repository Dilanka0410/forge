import hashlib
from pathlib import Path
from forge.sandbox.guard import validate_path
from forge.state.checkpoints import snapshot_file

_READ_HASHES: dict[str, str] = {}


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_file(path: str, start_line: int = 1, end_line: int | None = None) -> dict:
    """File එකක් කියවලා line numbers එක්ක return කරනවා."""
    try:
        p = validate_path(path)
    except PermissionError as e:
        return {"error": str(e)}

    if not p.exists():
        return {"error": f"File not found: {path}. Check the path using Glob."}

    _READ_HASHES[str(p)] = _file_hash(p)
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()

    start_idx = max(0, start_line - 1)
    end_idx = end_line if end_line is not None else len(lines)
    selected = lines[start_idx:end_idx]

    numbered = [f"{i}: {line}" for i, line in enumerate(selected, start=start_idx + 1)]
    return {"content": "\n".join(numbered), "total_lines": len(lines)}


def _check_stale(p: Path) -> str | None:
    """FR-03: File එක කලින් Read කරලද සහ වෙනස් වෙලා නැද්ද කියලා check කරනවා."""
    key = str(p)
    if p.exists():
        if key not in _READ_HASHES:
            return f"Refused: You must call Read on '{p.name}' before modifying it."
        if _file_hash(p) != _READ_HASHES[key]:
            return f"Refused: '{p.name}' changed on disk since you last read it. Call Read again first."
    return None


def write_file(path: str, content: str) -> dict:
    """අලුත් file එකක් හදනවා හෝ තියෙන එකක් සම්පූර්ණයෙන්ම overwrite කරනවා."""
    try:
        p = validate_path(path)
    except PermissionError as e:
        return {"error": str(e)}

    if err := _check_stale(p):
        return {"error": err}

    snapshot_file(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    _READ_HASHES[str(p)] = _file_hash(p)
    return {"status": "ok", "path": str(p)}


def edit_file(path: str, old_string: str, new_string: str) -> dict:
    """File එකේ හරියටම ගැළපෙන (unique) කොටසක් විතරක් replace කරනවා."""
    try:
        p = validate_path(path)
    except PermissionError as e:
        return {"error": str(e)}

    if not p.exists():
        return {"error": f"File not found: {path}"}
    if err := _check_stale(p):
        return {"error": err}

    text = p.read_text(encoding="utf-8")
    count = text.count(old_string)
    if count == 0:
        return {"error": "old_string not found in file. Call Read to check exact text."}
    if count > 1:
        return {"error": f"old_string matched {count} times (must be unique). Include more surrounding lines."}

    snapshot_file(p)
    new_text = text.replace(old_string, new_string, 1)
    p.write_text(new_text, encoding="utf-8")
    _READ_HASHES[str(p)] = _file_hash(p)
    return {"status": "ok", "path": str(p)}