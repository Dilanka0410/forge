import re
import shutil
import subprocess
from pathlib import Path
from forge.sandbox.guard import validate_path, is_sensitive_path, redact_secrets

IGNORE_DIRS = {".venv", ".git", "__pycache__", "node_modules", ".pytest_cache", ".forge"}


def _is_ignored(path: Path) -> bool:
    if is_sensitive_path(path):
        return True
    return any(part in IGNORE_DIRS for part in path.parts)


def glob_files(pattern: str, path: str = ".", root: Path | None = None) -> dict:
    try:
        base = validate_path(path, root=root)
    except PermissionError as e:
        return {"error": str(e), "error_type": "permission_denied"}

    if not base.exists():
        return {"error": f"Directory not found: {path}", "error_type": "file_not_found"}

    matches = []
    for p in base.glob(pattern):
        if p.is_file() and not _is_ignored(p):
            matches.append(str(p.relative_to(base)).replace("\\", "/"))
            if len(matches) >= 200:
                break

    return {"files": matches, "count": len(matches)}


def grep_search(pattern: str, path: str = ".", file_glob: str = "*", root: Path | None = None) -> dict:
    """FR-02: Ripgrep (rg) backed regex search with fast Python fallback."""
    try:
        base = validate_path(path, root=root)
    except PermissionError as e:
        return {"error": str(e), "error_type": "permission_denied"}

    if not base.exists():
        return {"error": f"Path not found: {path}", "error_type": "file_not_found"}

    rg_bin = shutil.which("rg")
    if rg_bin:
        cmd = [
            rg_bin, "--line-number", "--no-heading", "--color", "never",
            "--glob", "!.env*", "--glob", "!.git/**", "--glob", "!.venv/**",
            "--glob", "!node_modules/**", "--glob", "!.forge/**",
            "--glob", file_glob, pattern, str(base),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=10)
            if proc.returncode in (0, 1):
                lines = [redact_secrets(ln) for ln in proc.stdout.splitlines() if ln.strip()]
                return {
                    "engine": "ripgrep",
                    "matches": lines[:100],
                    "count": len(lines),
                    "truncated": len(lines) > 100,
                }
            if proc.returncode == 2 and proc.stderr:
                return {"error": f"Invalid regex or search error: {proc.stderr.strip()}", "error_type": "invalid_regex"}
        except Exception:
            pass

    # Python regex fallback
    try:
        regex = re.compile(pattern)
    except re.error as e:
        return {"error": f"Invalid regex pattern: {e}", "error_type": "invalid_regex"}

    results = []
    files = [base] if base.is_file() else list(base.rglob(file_glob))

    for file_path in files:
        if not file_path.is_file() or _is_ignored(file_path):
            continue
        try:
            lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            for line_no, line in enumerate(lines, start=1):
                if regex.search(line):
                    rel = file_path.name if base.is_file() else str(file_path.relative_to(base)).replace("\\", "/")
                    results.append(redact_secrets(f"{rel}:{line_no}: {line.strip()}"))
                    if len(results) >= 100:
                        return {"engine": "python", "matches": results, "count": len(results), "truncated": True}
        except Exception:
            continue

    return {"engine": "python", "matches": results, "count": len(results), "truncated": False}
