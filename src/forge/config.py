import os
from pathlib import Path
from dotenv import load_dotenv

PROVIDER_ENV_KEYS: dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}

PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini/gemini-2.5-flash",
    "openai": "openai/gpt-4o-mini",
    "groq": "groq/llama-3.3-70b-versatile",
    "anthropic": "anthropic/claude-3-5-sonnet-latest",
    "ollama": "ollama/llama3.2",
}

FALLBACK_PROVIDER_PRIORITY: tuple[str, ...] = ("gemini", "openai", "groq")

_REPO_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


def _user_env_path() -> Path:
    return Path.home() / ".forge" / ".env"


def load_forge_env() -> None:
    """Load environment variables from cwd/.env, repo/.env, and ~/.forge/.env without overwriting set vars."""
    for candidate in (Path.cwd() / ".env", _REPO_ENV_PATH, _user_env_path()):
        if candidate.is_file():
            load_dotenv(dotenv_path=candidate, override=False)


def resolve_writable_env_path(preferred: Path | None = None) -> Path:
    """Return a writable .env target (D:\\forge\\.env primary, ~/.forge/.env fallback)."""
    if preferred is not None:
        return preferred
    repo_dir = _REPO_ENV_PATH.parent
    if repo_dir.is_dir():
        try:
            probe = repo_dir / ".forge_env_probe"
            probe.write_text("", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return _REPO_ENV_PATH
        except OSError:
            pass
    return _user_env_path()


def set_env_var_in_file(key: str, value: str, env_path: Path | None = None) -> Path:
    """Persist KEY=VALUE into .env without overwriting unrelated keys, and update os.environ."""
    os.environ[key] = value
    target = resolve_writable_env_path(env_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    existing_lines: list[str] = []
    if target.is_file():
        existing_lines = target.read_text(encoding="utf-8").splitlines()

    updated_lines: list[str] = []
    replaced = False
    for line in existing_lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k_part = stripped.split("=", 1)[0].strip()
            if k_part == key:
                updated_lines.append(f"{key}={value}")
                replaced = True
                continue
        updated_lines.append(line)

    if not replaced:
        updated_lines.append(f"{key}={value}")

    target.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
    return target


def mask_api_key(key: str) -> str:
    """Mask an API key for safe terminal display (e.g. AIza****9xQ)."""
    raw = (key or "").strip()
    if not raw:
        return ""
    if len(raw) <= 6:
        return "*" * len(raw)
    if len(raw) <= 8:
        return f"{raw[:2]}****{raw[-2:]}"
    return f"{raw[:4]}****{raw[-3:]}"


def resolve_model_alias(name_or_alias: str) -> str:
    """Resolve provider aliases (gemini, openai, groq, anthropic, ollama) or pass through full model strings."""
    cleaned = (name_or_alias or "").strip()
    return PROVIDER_DEFAULT_MODELS.get(cleaned.lower(), cleaned)


def set_provider_api_key(
    provider: str,
    api_key: str,
    env_path: Path | None = None,
) -> tuple[str, str, Path]:
    """Validate provider, persist its API key, and return (env_var, recommended_model, saved_path)."""
    prov = (provider or "").strip().lower()
    if prov not in PROVIDER_ENV_KEYS:
        valid = ", ".join(PROVIDER_ENV_KEYS.keys())
        raise ValueError(f"Unsupported provider '{provider}'. Supported providers: {valid}.")
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise ValueError("API key cannot be empty.")

    env_var = PROVIDER_ENV_KEYS[prov]
    saved_path = set_env_var_in_file(env_var, clean_key, env_path=env_path)
    default_model = PROVIDER_DEFAULT_MODELS[prov]
    set_env_var_in_file("FORGE_MODEL", default_model, env_path=saved_path)
    return env_var, default_model, saved_path


def get_configured_providers() -> list[dict]:
    """Return status and masked key info for all supported providers."""
    out: list[dict] = []
    for prov, env_var in PROVIDER_ENV_KEYS.items():
        val = os.environ.get(env_var, "").strip()
        out.append(
            {
                "provider": prov,
                "env_var": env_var,
                "configured": bool(val),
                "masked": mask_api_key(val) if val else "",
                "default_model": PROVIDER_DEFAULT_MODELS[prov],
            }
        )
    return out


def has_any_api_key() -> bool:
    """Return True if at least one cloud provider API key is configured in os.environ."""
    return any(bool(os.environ.get(env_var, "").strip()) for env_var in PROVIDER_ENV_KEYS.values())


def get_configured_fallback_models(exclude: list[str] | None = None) -> list[str]:
    """Return fallback provider default models in priority order (GEMINI -> OPENAI -> GROQ) for configured keys."""
    excluded = set(exclude or [])
    models: list[str] = []
    for prov in FALLBACK_PROVIDER_PRIORITY:
        env_var = PROVIDER_ENV_KEYS[prov]
        if os.environ.get(env_var, "").strip():
            model = PROVIDER_DEFAULT_MODELS[prov]
            if model not in excluded:
                models.append(model)
    return models


def get_startup_models(default_models: list[str] | None = None) -> list[str]:
    """Build ordered startup model list honoring FORGE_MODEL and configured provider keys."""
    ordered: list[str] = []
    forge_model = os.environ.get("FORGE_MODEL", "").strip()
    if forge_model:
        ordered.append(resolve_model_alias(forge_model))

    for prov in FALLBACK_PROVIDER_PRIORITY:
        if os.environ.get(PROVIDER_ENV_KEYS[prov], "").strip():
            m = PROVIDER_DEFAULT_MODELS[prov]
            if m not in ordered:
                ordered.append(m)
    if os.environ.get(PROVIDER_ENV_KEYS["anthropic"], "").strip():
        m = PROVIDER_DEFAULT_MODELS["anthropic"]
        if m not in ordered:
            ordered.append(m)

    for m in (default_models or ["openai/gpt-4o-mini", "groq/llama-3.3-70b-versatile"]):
        if m not in ordered:
            ordered.append(m)
    return ordered


def set_active_model(router, name_or_alias: str, env_path: Path | None = None) -> str:
    """Switch the active model on `router` immediately and persist FORGE_MODEL to .env."""
    model = resolve_model_alias(name_or_alias)
    if not model:
        raise ValueError("Model name or alias cannot be empty.")
    existing = [m for m in getattr(router, "models", []) if m != model]
    router.models = [model] + existing
    if hasattr(router, "active_model"):
        router.active_model = model
    set_env_var_in_file("FORGE_MODEL", model, env_path=env_path)
    return model
