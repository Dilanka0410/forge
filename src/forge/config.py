import os
from pathlib import Path
from dotenv import load_dotenv

PROVIDER_CATALOG: dict[str, dict] = {
    "gemini": {
        "label": "Google Gemini",
        "env": "GEMINI_API_KEY",
        "models": [
            "gemini/gemini-3.5-flash-lite",
            "gemini/gemini-3-flash-preview",
            "gemini/gemini-2.5-pro",
        ],
    },
    "groq": {
        "label": "Groq",
        "env": "GROQ_API_KEY",
        "models": ["groq/llama-3.3-70b-versatile", "groq/qwen-qwq-32b"],
    },
    "anthropic": {
        "label": "Anthropic Claude",
        "env": "ANTHROPIC_API_KEY",
        "models": ["anthropic/claude-sonnet-4-6", "anthropic/claude-haiku-4-5"],
    },
    "ollama": {
        "label": "Ollama (Local - No Key)",
        "env": None,
        "models": ["ollama/qwen2.5-coder:7b", "ollama/llama3.1:8b"],
    },
    "openai": {
        "label": "OpenAI",
        "env": "OPENAI_API_KEY",
        "models": ["openai/gpt-4o-mini", "openai/gpt-4o"],
    },
}

PROVIDER_ENV_KEYS: dict[str, str] = {
    k: v["env"] for k, v in PROVIDER_CATALOG.items() if v["env"] is not None
}

PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    k: v["models"][0] for k, v in PROVIDER_CATALOG.items()
}

FALLBACK_PROVIDER_PRIORITY: tuple[str, ...] = ("gemini", "groq", "anthropic", "openai")

_REPO_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


def _user_env_path() -> Path:
    return Path.home() / ".forge" / ".env"


def get_canonical_env_path() -> Path:
    """Return the canonical repository .env path (D:\\forge\\.env)."""
    return _REPO_ENV_PATH


def clean_env_value(val: str | None) -> str:
    """Strip whitespace, CR/LF, and surrounding single/double quotes from an env value."""
    if val is None:
        return ""
    cleaned = str(val).replace("\r", "").replace("\n", "").strip()
    while len(cleaned) >= 2 and (
        (cleaned[0] == '"' and cleaned[-1] == '"')
        or (cleaned[0] == "'" and cleaned[-1] == "'")
    ):
        cleaned = cleaned[1:-1].strip()
    return cleaned.strip().strip('"').strip("'").strip()


def load_forge_env() -> None:
    """Load environment variables from cwd/.env, canonical repo/.env, and ~/.forge/.env."""
    for candidate in (Path.cwd() / ".env", _REPO_ENV_PATH, _user_env_path()):
        if candidate.is_file():
            load_dotenv(dotenv_path=candidate, override=False)
    for key in (*PROVIDER_ENV_KEYS.values(), "FORGE_MODEL", "FORGE_PROVIDER", "OLLAMA_API_BASE"):
        if key in os.environ:
            cleaned = clean_env_value(os.environ.get(key))
            if cleaned:
                os.environ[key] = cleaned
            else:
                os.environ.pop(key, None)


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
    clean_val = clean_env_value(value)
    os.environ[key] = clean_val
    target = resolve_writable_env_path(env_path)
    _upsert_env_file(target, key, clean_val)

    if env_path is None:
        mirror = _user_env_path()
        if mirror != target:
            try:
                _upsert_env_file(mirror, key, clean_val)
            except OSError:
                pass
    return target


def mask_api_key(key: str) -> str:
    """Mask an API key for safe terminal display (e.g. AIza****9xQ)."""
    raw = clean_env_value(key)
    if not raw:
        return ""
    if len(raw) <= 6:
        return "*" * len(raw)
    if len(raw) <= 8:
        return f"{raw[:2]}****{raw[-2:]}"
    return f"{raw[:4]}****{raw[-3:]}"


def resolve_model_alias(name_or_alias: str) -> str:
    """Resolve provider aliases (gemini, openai, groq, anthropic, ollama) or pass through full model strings."""
    cleaned = clean_env_value(name_or_alias)
    return PROVIDER_DEFAULT_MODELS.get(cleaned.lower(), cleaned)


def get_provider_key(provider: str) -> str:
    """Return the configured API key for `provider` from os.environ (or empty string if unset/local)."""
    prov = (provider or "").strip().lower()
    env_var = PROVIDER_ENV_KEYS.get(prov)
    if not env_var:
        return ""
    return clean_env_value(os.environ.get(env_var, ""))


def _delete_env_var_from_file(target: Path, key: str) -> None:
    if not target.is_file():
        return
    lines = target.read_text(encoding="utf-8").splitlines()
    kept: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k_part = stripped.split("=", 1)[0].strip()
            if k_part == key:
                continue
        kept.append(line)
    target.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")


def delete_env_var_in_file(key: str, env_path: Path | None = None) -> Path:
    """Remove KEY from os.environ, canonical .env, and ~/.forge/.env mirror."""
    os.environ.pop(key, None)
    target = resolve_writable_env_path(env_path)
    _delete_env_var_from_file(target, key)
    if env_path is None:
        mirror = _user_env_path()
        if mirror != target:
            try:
                _delete_env_var_from_file(mirror, key)
            except OSError:
                pass
    return target


def is_cross_provider_fallback_enabled() -> bool:
    """Return True only when FORGE_ALLOW_CROSS_PROVIDER_FALLBACK=1/true/yes is explicitly set."""
    val = clean_env_value(os.environ.get("FORGE_ALLOW_CROSS_PROVIDER_FALLBACK", ""))
    return val.lower() in ("1", "true", "yes", "on")


def infer_provider_from_model(model_id: str) -> str:
    """Infer provider identifier from a LiteLLM model string or alias."""
    resolved = resolve_model_alias(model_id)
    if not resolved:
        return ""
    if "/" in resolved:
        prefix = resolved.split("/", 1)[0].strip().lower()
        return prefix
    lower = resolved.lower()
    if lower in PROVIDER_CATALOG:
        return lower
    if lower.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    if lower.startswith("gemini"):
        return "gemini"
    if lower.startswith("claude"):
        return "anthropic"
    return "custom"


def is_forge_model_ready() -> tuple[str, bool]:
    """Return (FORGE_MODEL, ready_to_resume) when model and its required provider key are configured."""
    model = clean_env_value(os.environ.get("FORGE_MODEL", ""))
    if not model:
        return "", False
    prov = infer_provider_from_model(model)
    if prov == "ollama":
        return model, True
    if prov in PROVIDER_ENV_KEYS:
        return model, bool(get_provider_key(prov))
    # Custom provider model saved via wizard
    forge_prov = clean_env_value(os.environ.get("FORGE_PROVIDER", "")).lower()
    return model, bool(forge_prov)


def save_provider_key(provider: str, api_key: str, env_path: Path | None = None) -> Path:
    """Validate `provider` and persist its API key to .env + os.environ immediately."""
    prov = (provider or "").strip().lower()
    if prov not in PROVIDER_ENV_KEYS:
        valid = ", ".join(PROVIDER_ENV_KEYS.keys())
        raise ValueError(f"Unsupported provider '{provider}'. Supported providers: {valid}.")
    clean_key = clean_env_value(api_key)
    if not clean_key:
        raise ValueError("API key cannot be empty.")
    return set_env_var_in_file(PROVIDER_ENV_KEYS[prov], clean_key, env_path=env_path)


def remove_provider_key(provider: str, env_path: Path | None = None) -> tuple[str, Path]:
    """Delete a provider's API key from os.environ and .env files."""
    raw = (provider or "").strip()
    prov = raw.lower()
    if prov in PROVIDER_ENV_KEYS:
        env_var = PROVIDER_ENV_KEYS[prov]
    elif raw.isupper() and raw.endswith("_KEY"):
        env_var = raw
    else:
        valid = ", ".join(PROVIDER_ENV_KEYS.keys())
        raise ValueError(f"Unsupported provider '{provider}'. Supported providers: {valid}.")
    saved_path = delete_env_var_in_file(env_var, env_path=env_path)
    return env_var, saved_path


def save_active_model(
    model_id: str,
    router=None,
    env_path: Path | None = None,
    provider: str | None = None,
) -> str:
    """Resolve `model_id`, lock `router` strictly to its provider (unless cross-provider fallback enabled), and persist."""
    model = resolve_model_alias(model_id)
    if not model:
        raise ValueError("Model name or alias cannot be empty.")
    prov = (provider or "").strip().lower() or infer_provider_from_model(model)
    allow_cross = is_cross_provider_fallback_enabled()

    if router is not None:
        if hasattr(router, "_disabled_models") and isinstance(router._disabled_models, set):
            router._disabled_models.discard(model)
        if allow_cross:
            existing = [m for m in getattr(router, "models", []) if m != model]
            router.models = [model] + existing
        else:
            router.models = [model]
        if hasattr(router, "active_model"):
            router.active_model = model
        if hasattr(router, "strict_provider"):
            router.strict_provider = not allow_cross

    set_env_var_in_file("FORGE_MODEL", model, env_path=env_path)
    set_env_var_in_file("FORGE_PROVIDER", prov, env_path=env_path)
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


def get_configured_fallback_models(
    exclude: list[str] | None = None,
    active_model: str | None = None,
    for_rate_limit: bool = False,
) -> list[str]:
    """Return cross-provider fallbacks only if opted-in, or same-provider models on 429 rate-limit."""
    excluded = set(exclude or [])
    if not is_cross_provider_fallback_enabled():
        if for_rate_limit and active_model:
            prov = infer_provider_from_model(active_model)
            if prov in PROVIDER_CATALOG:
                return [
                    m
                    for m in PROVIDER_CATALOG[prov]["models"]
                    if m not in excluded and m != active_model
                ]
        return []

    models: list[str] = []
    for prov in FALLBACK_PROVIDER_PRIORITY:
        if get_provider_key(prov):
            model = PROVIDER_DEFAULT_MODELS[prov]
            if model not in excluded:
                models.append(model)
    return models


def get_startup_models(default_models: list[str] | None = None) -> list[str]:
    """Build ordered startup model list honoring FORGE_MODEL and strict provider isolation."""
    allow_cross = is_cross_provider_fallback_enabled()
    forge_model = clean_env_value(os.environ.get("FORGE_MODEL", ""))

    if not allow_cross:
        if forge_model:
            return [resolve_model_alias(forge_model)]
        for prov in FALLBACK_PROVIDER_PRIORITY:
            if get_provider_key(prov):
                return [PROVIDER_DEFAULT_MODELS[prov]]
        return list(default_models or [PROVIDER_DEFAULT_MODELS["gemini"]])

    ordered: list[str] = []
    if forge_model:
        ordered.append(resolve_model_alias(forge_model))

    for prov in FALLBACK_PROVIDER_PRIORITY:
        if get_provider_key(prov):
            m = PROVIDER_DEFAULT_MODELS[prov]
            if m not in ordered:
                ordered.append(m)

    for m in (default_models or [PROVIDER_DEFAULT_MODELS["gemini"]]):
        if m not in ordered:
            ordered.append(m)
    return ordered


def set_active_model(router, name_or_alias: str, env_path: Path | None = None) -> str:
    """Switch the active model on `router` immediately and persist FORGE_MODEL to .env."""
    return save_active_model(name_or_alias, router=router, env_path=env_path)
