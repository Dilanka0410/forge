import re
from pathlib import Path
from forge.sandbox.guard import validate_path, SENSITIVE_FILENAMES

IGNORE_DIRS = {".venv", ".git", "__pycache__", "node_modules", ".pytest_cache"}


def _is_ignored(path: Path) -> bool:
    if path.name.lower() in SENSITIVE_FILENAMES:
        return True
    return any(part in IGNORE_DIRS for part in path.parts)


def glob_files(pattern: str, path: str = ".") -> dict:
    """Pattern එකට ගැළපෙන files හොයනවා (උදා: '**/*.py')."""
    try:
        base = validate_path(path)
    except PermissionError as e:
        return {"error": str(e)}

    if not base.exists():
        return {"error": f"Directory not found: {path}"}

    matches = []
    for p in base.glob(pattern):
        if p.is_file() and not _is_ignored(p):
            matches.append(str(p.relative_to(base)))
            if len(matches) >= 100:
                break

    return {"files": matches, "count": len(matches)}


def grep_search(pattern: str, path: str = ".", file_glob: str = "*") -> dict:
    """Files ඇතුළේ text හෝ regex pattern එකක් search කරනවා."""
    try:
        base = validate_path(path)
    except PermissionError as e:
        return {"error": str(e)}

    if not base.exists():
        return {"error": f"Path not found: {path}"}

    try:
        regex = re.compile(pattern)
    except re.error as e:
        return {"error": f"Invalid regex pattern: {e}"}

    results = []
    files = [base] if base.is_file() else list(base.rglob(file_glob))

    for file_path in files:
        if not file_path.is_file() or _is_ignored(file_path):
            continue
        try:
            lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            for line_no, line in enumerate(lines, start=1):
                if regex.search(line):
                    rel = file_path.name if base.is_file() else str(file_path.relative_to(base))
                    results.append(f"{rel}:{line_no}: {line.strip()}")
                    if len(results) >= 50:
                        return {"matches": results, "truncated": True}
        except Exception:
            continue

    return {"matches": results, "count": len(results)}