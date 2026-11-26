import os
from pathlib import Path

# Ensure offline-safe defaults and writable local app storage when user AppData is restricted.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")


def _ensure_writable_appdata() -> None:
    local_app = os.environ.get("LOCALAPPDATA", "")
    needs_fallback = not local_app
    if local_app:
        test_dir = Path(local_app) / "crewai" / "credentials"
        try:
            test_dir.mkdir(parents=True, exist_ok=True)
            probe = test_dir / ".forge_write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
        except Exception:
            needs_fallback = True
    if needs_fallback:
        fallback = (Path.cwd() / ".forge" / ".appdata").resolve()
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ["LOCALAPPDATA"] = str(fallback)
        os.environ["APPDATA"] = str(fallback)
        os.environ["XDG_DATA_HOME"] = str(fallback)


_ensure_writable_appdata()

__version__ = "0.1.0"
__all__ = ["__version__", "ensure_local_runtime_dirs"]


def ensure_local_runtime_dirs(base: Path | None = None) -> None:
    """Create local .forge runtime directory if needed without touching external user dirs."""
    root = base or Path.cwd()
    (root / ".forge").mkdir(parents=True, exist_ok=True)
