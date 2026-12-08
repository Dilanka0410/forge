import os
from pathlib import Path
from dotenv import load_dotenv

PROVIDER_CATALOG: dict[str, dict] = {
    "gemini": {
        "label": "Google Gemini",
        "env": "GEMINI_API_KEY",
        "models": ["gemini/gemini-2.5-flash", "gemini/gemini-2.5-pro"],
    },
    "openai": {
        "label": "OpenAI",
        "env": "OPENAI_API_KEY",
        "models": ["openai/gpt-4o-mini", "openai/gpt-4o", "openai/o3-mini"],
    },
    "groq": {
        "label": "Groq",
        "env": "GROQ_API_KEY",
        "models": ["groq/llama-3.3-70b-versatile", "groq/qwen-qwq-32b"],
    },
    "anthropic": {
        "label": "Anthropic",
        "env": "ANTHROPIC_API_KEY",
        "models": ["anthropic/claude-sonnet-4-20250514", "anthropic/claude-3-5-haiku-latest"],
    },
    "ollama": {
        "label": "Ollama (Local - No Key)",
        "env": None,
        "models": ["ollama/qwen2.5-coder:7b", "ollama/llama3.1:8b"],
    },
}

PROVIDER_ENV_KEYS: dict[str, str] = {
    k: v["env"] for k, v in PROVIDER_CATALOG.items() if v["env"] is not None
}

PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    k: v["models"][0] for k, v in PROVIDER_CATALOG.items()
}

FALLBACK_PROVIDER_PRIORITY: tuple[str, ...] = ("gemini", "openai", "groq")

_REPO_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


def _user_env_path() -> Path:
    return Path.home() / ".forge" / ".env"


def get_canonical_env_path() -> Path:
    """Return the canonical repository .env path (D:\\forge\\.env)."""
    return _REPO_ENV_PATH


def load_forge_env() -> None:
    """Load environment variables from cwd/.env, canonical repo/.env, and ~/.forge/.env."""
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


def _upsert_env_file(target: Path, key: str, value: str) -> None:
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


def set_env_var_in_file(key: str, value: str, env_path: Path | None = None) -> Path:
    """Persist KEY=VALUE into canonical .env (and ~/.forge/.env mirror) without overwriting unrelated keys."""
    os.environ[key] = value
    target = resolve_writable_env_path(env_path)
    _upsert_env_file(target, key, value)

    if env_path is None:
        mirror = _user_env_path()
        if mirror != target:
            try:
                _upsert_env_file(mirror, key, value)
            except OSError:
                pass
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


def get_provider_key(provider: str) -> str:
    """Return the configured API key for `provider` from os.environ (or empty string if unset/local)."""
    prov = (provider or "").strip().lower()
    env_var = PROVIDER_ENV_KEYS.get(prov)
    if not env_var:
        return ""
    return os.environ.get(env_var, "").strip()


def save_provider_key(provider: str, api_key: str, env_path: Path | None = None) -> Path:
    """Validate `provider` and persist its API key to .env + os.environ immediately."""
    prov = (provider or "").strip().lower()
    if prov not in PROVIDER_ENV_KEYS:
        valid = ", ".join(PROVIDER_ENV_KEYS.keys())
        raise ValueError(f"Unsupported provider '{provider}'. Supported providers: {valid}.")
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise ValueError("API key cannot be empty.")
    return set_env_var_in_file(PROVIDER_ENV_KEYS[prov], clean_key, env_path=env_path)


def save_active_model(model_id: str, router=None, env_path: Path | None = None) -> str:
    """Resolve `model_id` (alias or full ID), update `router` if provided, and persist FORGE_MODEL."""
    model = resolve_model_alias(model_id)
    if not model:
        raise ValueError("Model name or alias cannot be empty.")
    if router is not None:
        existing = [m for m in getattr(router, "models", []) if m != model]
        router.models = [model] + existing
        if hasattr(router, "active_model"):
            router.active_model = model
    set_env_var_in_file("FORGE_MODEL", model, env_path=env_path)
    return model


def set_provider_api_key(
    provider: str,
    api_key: str,
    env_path: Path | None = None,
) -> tuple[str, str, Path]:
    """Validate provider, persist its API key, and set its recommended default model."""
    prov = (provider or "").strip().lower()
    saved_path = save_provider_key(prov, api_key, env_path=env_path)
    default_model = PROVIDER_DEFAULT_MODELS[prov]
    save_active_model(default_model, env_path=saved_path)
    return PROVIDER_ENV_KEYS[prov], default_model, saved_path


def get_configured_providers() -> list[dict]:
    """Return status and masked key info for all supported providers."""
    out: list[dict] = []
    for prov, env_var in PROVIDER_ENV_KEYS.items():
        val = get_provider_key(prov)
        out.append(
            {
                "provider": prov,
                "label": PROVIDER_CATALOG[prov]["label"],
                "env_var": env_var,
                "configured": bool(val),
                "masked": mask_api_key(val) if val else "",
                "default_model": PROVIDER_DEFAULT_MODELS[prov],
            }
        )
    return out


def has_any_api_key() -> bool:
    """Return True if at least one cloud provider API key is configured in os.environ."""
    return any(bool(get_provider_key(prov)) for prov in PROVIDER_ENV_KEYS)


def get_configured_fallback_models(exclude: list[str] | None = None) -> list[str]:
    """Return fallback provider default models in priority order (GEMINI -> OPENAI -> GROQ) for configured keys."""
    excluded = set(exclude or [])
    models: list[str] = []
    for prov in FALLBACK_PROVIDER_PRIORITY:
        if get_provider_key(prov):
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
        if get_provider_key(prov):
            m = PROVIDER_DEFAULT_MODELS[prov]
            if m not in ordered:
                ordered.append(m)
    if get_provider_key("anthropic"):
        m = PROVIDER_DEFAULT_MODELS["anthropic"]
        if m not in ordered:
            ordered.append(m)

    for m in (default_models or ["openai/gpt-4o-mini", "groq/llama-3.3-70b-versatile"]):
        if m not in ordered:
            ordered.append(m)
    return ordered


def set_active_model(router, name_or_alias: str, env_path: Path | None = None) -> str:
    """Switch the active model on `router` immediately and persist FORGE_MODEL to .env."""
    return save_active_model(name_or_alias, router=router, env_path=env_path)
