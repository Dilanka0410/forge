from pathlib import Path

WORKSPACE_ROOT: Path = Path.cwd().resolve()
SENSITIVE_FILENAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519"}


def validate_path(raw_path: str) -> Path:
    """Path එක workspace එක ඇතුළේ තියෙනවද සහ secret file එකක් නෙවෙයිද කියලා check කරනවා (FR-08)."""
    candidate = Path(raw_path)
    target = (WORKSPACE_ROOT / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()

    # 1. Workspace containment check (Path traversal protection)
    if target != WORKSPACE_ROOT and WORKSPACE_ROOT not in target.parents:
        raise PermissionError(
            f"Sandbox Blocked: '{raw_path}' is outside the project workspace ({WORKSPACE_ROOT})."
        )

    # 2. Sensitive secret files protection
    if target.name.lower() in SENSITIVE_FILENAMES:
        raise PermissionError(
            f"Sandbox Blocked: Direct access to secret file '{target.name}' is restricted."
        )

    return target