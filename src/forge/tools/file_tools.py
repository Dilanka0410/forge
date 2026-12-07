import ast
import base64
import hashlib
import json
import mimetypes
import os
import threading
import uuid
from pathlib import Path
from forge.sandbox.guard import validate_path, redact_secrets
from forge.state.checkpoints import snapshot_file

_READ_LOCK = threading.Lock()
_READ_HASHES: dict[str, str] = {}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def read_file(
    path: str,
    start_line: int = 1,
    end_line: int | None = None,
    root: Path | None = None,
    read_cache: dict[str, str] | None = None,
) -> dict:
    """FR-02: Read text files (line ranges), Jupyter notebooks (.ipynb), and images."""
    try:
        p = validate_path(path, root=root)
    except PermissionError as e:
        return {"error": str(e), "error_type": "permission_denied", "next_action": "Use a path inside the workspace."}

    if not p.exists():
        return {
            "error": f"File not found: {path}.",
            "error_type": "file_not_found",
            "next_action": "Call Glob to locate the correct file path.",
        }
    if p.is_dir():
        return {
            "error": f"Path is a directory, not a file: {path}.",
            "error_type": "is_directory",
            "next_action": "Call Glob on this directory to list its files.",
        }

    cache = read_cache if read_cache is not None else _READ_HASHES
    with _READ_LOCK:
        cache[str(p)] = _file_hash(p)
    suffix = p.suffix.lower()

    # 1. Image file handling
    if suffix in IMAGE_EXTS:
        raw = p.read_bytes()
        mime, _ = mimetypes.guess_type(str(p))
        dimensions = None
        try:
            from PIL import Image
            import io
            with Image.open(io.BytesIO(raw)) as img:
                dimensions = {"width": img.width, "height": img.height, "format": img.format}
        except Exception:
            pass
        b64_preview = base64.b64encode(raw[:4096]).decode("ascii")
        b64_data = base64.b64encode(raw[:65536]).decode("ascii")
        return {
            "type": "image",
            "path": str(p),
            "mime_type": mime or f"image/{suffix.lstrip('.')}",
            "size_bytes": len(raw),
            "dimensions": dimensions,
            "base64_preview": b64_preview,
            "base64": b64_data,
        }

    # 2. Jupyter Notebook (.ipynb) cell extraction
    if suffix == ".ipynb":
        try:
            nb = json.loads(p.read_text(encoding="utf-8"))
            cells_out = []
            for idx, cell in enumerate(nb.get("cells", []), start=1):
                ctype = cell.get("cell_type", "code")
                src = "".join(cell.get("source", []))
                cells_out.append(f"--- Cell {idx} [{ctype}] ---\n{redact_secrets(src)}")
            return {"type": "notebook", "content": "\n\n".join(cells_out), "total_cells": len(cells_out)}
        except Exception as e:
            return {"error": f"Failed to parse notebook: {e}", "error_type": "parse_error"}

    # 3. Standard text/code file with line numbers
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    start_idx = max(0, start_line - 1)
    end_idx = end_line if end_line is not None else len(lines)
    selected = lines[start_idx:end_idx]

    numbered = [f"{i}: {redact_secrets(line)}" for i, line in enumerate(selected, start=start_idx + 1)]
    return {"content": "\n".join(numbered), "total_lines": len(lines)}


def _check_stale(p: Path, read_cache: dict[str, str] | None = None) -> dict | None:
    """FR-03: Read-before-write & SHA-256 content hash check."""
    cache = read_cache if read_cache is not None else _READ_HASHES
    key = str(p)
    if p.exists():
        with _READ_LOCK:
            expected_hash = cache.get(key)
        if expected_hash is None:
            return {
                "error": f"Refused: You must call Read on '{p.name}' before modifying it.",
                "error_type": "unread_file",
                "next_action": f"Call Read(path='{p}') first, then retry your edit.",
            }
        if _file_hash(p) != expected_hash:
            return {
                "error": f"Refused: '{p.name}' changed on disk since you last read it (content hash mismatch).",
                "error_type": "stale_write",
                "next_action": f"Call Read(path='{p}') again to inspect the latest contents before retrying.",
            }
    return None


def _has_depends_call(node: ast.AST | None) -> bool:
    if node is None:
        return False
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            fn = child.func
            if (isinstance(fn, ast.Name) and fn.id == "Depends") or (
                isinstance(fn, ast.Attribute) and fn.attr == "Depends"
            ):
                return True
    return False


def _is_session_annotation(ann: ast.AST | None) -> bool:
    if isinstance(ann, ast.Name):
        return ann.id == "Session"
    if isinstance(ann, ast.Attribute):
        return ann.attr == "Session"
    return False


def _check_fastapi_session_guard(tree: ast.AST, content: str) -> str | None:
    """Detect FastAPI route parameters typed as Session without Depends(...)."""
    if "@app.get" not in content and "@app.post" not in content and "@router." not in content and "@app." not in content:
        return None
    route_methods = {"get", "post", "put", "delete", "patch", "options", "head"}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        is_route = any(
            isinstance(dec, ast.Call)
            and isinstance(dec.func, ast.Attribute)
            and dec.func.attr in route_methods
            for dec in node.decorator_list
        )
        if not is_route:
            continue
        pos_args = list(node.args.args)
        pos_defaults: list[ast.AST | None] = [None] * (len(pos_args) - len(node.args.defaults)) + list(node.args.defaults)
        all_pairs = list(zip(pos_args, pos_defaults)) + list(zip(node.args.kwonlyargs, node.args.kw_defaults))
        for arg, default_node in all_pairs:
            if _is_session_annotation(arg.annotation) and not _has_depends_call(default_node):
                return (
                    "FASTAPI_WARNING: SQLAlchemy Session parameter detected without '= Depends(get_db)'. "
                    "Fix this to avoid FastAPIError at runtime."
                )
    return None


def _check_python_syntax(p: Path, content: str, raw_path: str) -> dict | None:
    """Run ast.parse() and static FastAPI sanity checks on modified .py files."""
    if p.suffix.lower() != ".py":
        return None
    try:
        tree = ast.parse(content, filename=str(p))
    except SyntaxError as e:
        lines = content.splitlines()
        line_no = e.lineno or 1
        col_no = e.offset or 1
        snippet = (e.text or (lines[line_no - 1] if 1 <= line_no <= len(lines) else "")).strip()
        warning = f"SYNTAX ERROR in {raw_path} line {line_no} col {col_no}: {snippet} ({e.msg})"
        return {
            "syntax_error": True,
            "warning": warning,
            "line": line_no,
            "offset": col_no,
            "snippet": snippet,
        }
    if fastapi_warn := _check_fastapi_session_guard(tree, content):
        return {"fastapi_warning": fastapi_warn, "warning": fastapi_warn}
    return None


def write_file(
    path: str,
    content: str,
    root: Path | None = None,
    read_cache: dict[str, str] | None = None,
) -> dict:
    try:
        p = validate_path(path, root=root)
    except PermissionError as e:
        return {"error": str(e), "error_type": "permission_denied"}

    if err := _check_stale(p, read_cache=read_cache):
        return err

    snapshot_file(p)
    _atomic_write_text(p, content)
    cache = read_cache if read_cache is not None else _READ_HASHES
    with _READ_LOCK:
        cache[str(p)] = _file_hash(p)
    res: dict = {"status": "ok", "path": str(p)}
    if diag := _check_python_syntax(p, content, path):
        res.update(diag)
    return res


def edit_file(
    path: str,
    old_string: str,
    new_string: str,
    root: Path | None = None,
    read_cache: dict[str, str] | None = None,
) -> dict:
    try:
        p = validate_path(path, root=root)
    except PermissionError as e:
        return {"error": str(e), "error_type": "permission_denied"}

    if not p.exists():
        return {"error": f"File not found: {path}", "error_type": "file_not_found", "next_action": "Call Glob to verify path."}
    if err := _check_stale(p, read_cache=read_cache):
        return err

    text = p.read_text(encoding="utf-8")
    count = text.count(old_string)
    if count == 0:
        return {
            "error": "old_string not found in file. Call Read to check exact text.",
            "error_type": "match_not_found",
            "next_action": f"Call Read(path='{p}') to inspect exact indentation and content.",
        }
    if count > 1:
        return {
            "error": f"old_string matched {count} times (must be unique). Include more surrounding lines.",
            "error_type": "non_unique_match",
            "next_action": "Provide more surrounding context lines in old_string so it matches uniquely.",
        }

    snapshot_file(p)
    new_text = text.replace(old_string, new_string, 1)
    _atomic_write_text(p, new_text)
    cache = read_cache if read_cache is not None else _READ_HASHES
    with _READ_LOCK:
        cache[str(p)] = _file_hash(p)
    res: dict = {"status": "ok", "path": str(p)}
    if diag := _check_python_syntax(p, new_text, path):
        res.update(diag)
    return res


def multi_edit_file(
    path: str,
    edits: list[dict[str, str]],
    root: Path | None = None,
    read_cache: dict[str, str] | None = None,
) -> dict:
    """FR-02: Atomic MultiEdit — validate all edits in memory, then atomically replace on disk."""
    try:
        p = validate_path(path, root=root)
    except PermissionError as e:
        return {"error": str(e), "error_type": "permission_denied"}

    if not p.exists():
        return {"error": f"File not found: {path}", "error_type": "file_not_found"}
    if err := _check_stale(p, read_cache=read_cache):
        return err
    if not edits:
        return {"error": "No edits provided.", "error_type": "validation_error"}

    working_text = p.read_text(encoding="utf-8")
    for idx, item in enumerate(edits, start=1):
        old_s = item.get("old_string", "")
        new_s = item.get("new_string", "")
        count = working_text.count(old_s)
        if count == 0:
            return {
                "error": f"Atomic MultiEdit aborted at edit #{idx}: old_string not found. Zero changes written.",
                "error_type": "match_not_found",
                "next_action": f"Call Read(path='{p}') to verify exact text before retrying MultiEdit.",
            }
        if count > 1:
            return {
                "error": f"Atomic MultiEdit aborted at edit #{idx}: old_string matched {count} times (must be unique).",
                "error_type": "non_unique_match",
                "next_action": "Include additional surrounding lines so each edit matches uniquely.",
            }
        working_text = working_text.replace(old_s, new_s, 1)

    snapshot_file(p)
    _atomic_write_text(p, working_text)
    cache = read_cache if read_cache is not None else _READ_HASHES
    with _READ_LOCK:
        cache[str(p)] = _file_hash(p)
    res: dict = {"status": "ok", "path": str(p), "edits_applied": len(edits)}
    if diag := _check_python_syntax(p, working_text, path):
        res.update(diag)
    return res
