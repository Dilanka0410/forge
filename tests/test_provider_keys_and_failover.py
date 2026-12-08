import io
import os
from types import SimpleNamespace
import litellm
from rich.console import Console

from forge.config import (
    get_configured_providers,
    get_startup_models,
    has_any_api_key,
    mask_api_key,
    resolve_model_alias,
    set_active_model,
    set_provider_api_key,
)
from forge.interface.cli import handle_slash_command
from forge.interface.tui import StreamingTUI
from forge.orchestrator.loop import AgentLoop
from forge.orchestrator.router import ModelRouter


def test_key_saving_masking_and_model_alias_switching(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=sk-existing1234567890\nCUSTOM_VAR=keep_me\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-existing1234567890")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("FORGE_MODEL", raising=False)
    monkeypatch.setattr("forge.config.resolve_writable_env_path", lambda preferred=None: preferred or env_file)

    assert mask_api_key("AIza123456789xQ") == "AIza****9xQ"
    assert has_any_api_key() is True

    # Saving Gemini key preserves OPENAI_API_KEY & CUSTOM_VAR in .env and sets FORGE_MODEL
    env_var, rec_model, saved_path = set_provider_api_key("gemini", "AIza123456789xQ")
    assert env_var == "GEMINI_API_KEY"
    assert rec_model == "gemini/gemini-2.5-flash"
    assert saved_path == env_file
    assert os.environ["GEMINI_API_KEY"] == "AIza123456789xQ"
    env_text = env_file.read_text(encoding="utf-8")
    assert "OPENAI_API_KEY=sk-existing1234567890" in env_text
    assert "CUSTOM_VAR=keep_me" in env_text
    assert "GEMINI_API_KEY=AIza123456789xQ" in env_text
    assert "FORGE_MODEL=gemini/gemini-2.5-flash" in env_text

    # Slash commands /key and /model via handle_slash_command
    buf = io.StringIO()
    test_console = Console(file=buf, width=120, force_terminal=False)
    monkeypatch.setattr("forge.interface.cli.console", test_console)

    router = ModelRouter(models=get_startup_models())
    agent = AgentLoop(router=router, auto_verify=False)

    assert handle_slash_command("/key groq gsk_testkey123456xyz", router, agent) is True
    assert os.environ["GROQ_API_KEY"] == "gsk_testkey123456xyz"
    assert router.models[0] == "groq/llama-3.3-70b-versatile"
    assert router.active_model == "groq/llama-3.3-70b-versatile"

    assert handle_slash_command("/key status", router, agent) is True
    status_out = buf.getvalue()
    assert "AIza****9xQ" in status_out
    assert "gsk_****xyz" in status_out
    assert "groq/llama-3.3-70b-versatile" in status_out

    assert handle_slash_command("/model gemini", router, agent) is True
    assert router.models[0] == "gemini/gemini-2.5-flash"
    assert resolve_model_alias("ollama") == "ollama/qwen2.5-coder:7b"

    assert handle_slash_command("/model ollama/qwen2.5-coder", router, agent) is True
    assert router.models[0] == "ollama/qwen2.5-coder"
    assert "FORGE_MODEL=ollama/qwen2.5-coder" in env_file.read_text(encoding="utf-8")

    # /key with unsupported provider prints error cleanly
    assert handle_slash_command("/key invalidprov abc", router, agent) is True
    assert "Unsupported provider" in buf.getvalue()

    # Configured provider list helper check
    providers = {p["provider"]: p for p in get_configured_providers()}
    assert providers["gemini"]["configured"] is True
    assert providers["gemini"]["masked"] == "AIza****9xQ"
    assert set_active_model(router, "openai") == "openai/gpt-4o-mini"


def test_router_cross_provider_rate_limit_auto_failover(monkeypatch, capsys):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_fallback_key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-primary-key")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secondary_key")
    monkeypatch.setattr("forge.orchestrator.router.time.sleep", lambda _: None)

    seen_models: list[str] = []

    def fake_completion(**kwargs):
        seen_models.append(kwargs["model"])
        if kwargs["model"] == "openai/gpt-4o-mini":
            raise litellm.RateLimitError(
                message="429 TPM limit",
                llm_provider="openai",
                model="openai/gpt-4o-mini",
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Served by Gemini fallback", tool_calls=None))],
            usage=SimpleNamespace(total_tokens=42, prompt_tokens=15),
        )

    monkeypatch.setattr("litellm.completion", fake_completion)
    monkeypatch.setattr("litellm.completion_cost", lambda completion_response: 0.0005)

    # Start with ONLY openai/gpt-4o-mini configured on router; env fallback discovers gemini/gemini-2.5-flash
    router = ModelRouter(models=["openai/gpt-4o-mini"], max_retries=2)
    resp = router.chat([{"role": "user", "content": "hi"}])
    assert resp.choices[0].message.content == "Served by Gemini fallback"
    assert seen_models == ["openai/gpt-4o-mini", "openai/gpt-4o-mini", "gemini/gemini-2.5-flash"]
    assert router.active_model == "gemini/gemini-2.5-flash"

    out = capsys.readouterr().out
    assert "failing over to gemini/gemini-2.5-flash" in out


def test_tui_footer_shows_active_model_and_missing_key_tip(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert has_any_api_key() is False

    tui = StreamingTUI(console=Console(file=io.StringIO(), height=24), active_model="gemini/gemini-2.5-flash")
    tui.on_event("llm_usage", {"step": 1, "max_steps": 40, "tokens": 1240, "cost_usd": 0.00012, "model": "gemini/gemini-2.5-flash"})
    panel = tui.render_panel()
    assert "Model: gemini-2.5-flash | Tokens: 1240 | Cost: $0.00012" in str(panel.subtitle)


def test_interactive_provider_key_model_wizard_and_canonical_helpers(tmp_path, monkeypatch):
    from forge.config import (
        PROVIDER_CATALOG,
        get_canonical_env_path,
        get_provider_key,
        save_active_model,
        save_provider_key,
    )

    env_file = tmp_path / ".env"
    env_file.write_text("KEEP_ME=1\n", encoding="utf-8")
    monkeypatch.setattr("forge.config.resolve_writable_env_path", lambda preferred=None: preferred or env_file)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("FORGE_MODEL", raising=False)

    assert get_canonical_env_path().name == ".env"
    assert set(PROVIDER_CATALOG.keys()) == {"gemini", "openai", "groq", "anthropic", "ollama"}

    buf = io.StringIO()
    test_console = Console(file=buf, width=120, force_terminal=False)
    monkeypatch.setattr("forge.interface.cli.console", test_console)

    router = ModelRouter(models=get_startup_models())
    agent = AgentLoop(router=router, auto_verify=False)

    # 1. Run `/model` (no args): select 1 (Gemini) -> paste key -> select 2 (gemini-2.5-pro)
    answers = iter(["1", "AIzaWizardKey123xyz", "2"])
    monkeypatch.setattr("forge.interface.cli.Prompt.ask", lambda *a, **kw: next(answers))
    assert handle_slash_command("/model", router, agent) is True
    assert get_provider_key("gemini") == "AIzaWizardKey123xyz"
    assert os.environ["FORGE_MODEL"] == "gemini/gemini-2.5-pro"
    assert router.active_model == "gemini/gemini-2.5-pro"
    assert "✔ Active Provider: Google Gemini | Model: gemini/gemini-2.5-pro" in buf.getvalue()
    env_txt = env_file.read_text(encoding="utf-8")
    assert "KEEP_ME=1" in env_txt
    assert "GEMINI_API_KEY=AIzaWizardKey123xyz" in env_txt
    assert "FORGE_MODEL=gemini/gemini-2.5-pro" in env_txt

    # /key status shows masked key immediately
    assert handle_slash_command("/key", router, agent) is True
    assert "AIza****xyz" in buf.getvalue()

    # 2. Run `/setup`: keep existing key (""), choose custom model string (3 -> "gemini/gemini-2.5-flash-lite")
    answers2 = iter(["1", "", "3", "gemini/gemini-2.5-flash-lite"])
    monkeypatch.setattr("forge.interface.cli.Prompt.ask", lambda *a, **kw: next(answers2))
    assert handle_slash_command("/setup", router, agent) is True
    assert get_provider_key("gemini") == "AIzaWizardKey123xyz"
    assert router.active_model == "gemini/gemini-2.5-flash-lite"

    # 3. Select Ollama (5): skips API key prompt and selects ollama/qwen2.5-coder:7b
    answers3 = iter(["5", "1"])
    monkeypatch.setattr("forge.interface.cli.Prompt.ask", lambda *a, **kw: next(answers3))
    assert handle_slash_command("/setup", router, agent) is True
    assert router.active_model == "ollama/qwen2.5-coder:7b"

    # 4. Direct helper checks & EOFError non-TTY safety
    save_provider_key("openai", "sk-direct-12345678", env_path=env_file)
    assert get_provider_key("openai") == "sk-direct-12345678"
    assert save_active_model("groq", router=router, env_path=env_file) == "groq/llama-3.3-70b-versatile"

    monkeypatch.setattr("forge.interface.cli.Prompt.ask", lambda *a, **kw: (_ for _ in ()).throw(EOFError()))
    assert handle_slash_command("/setup", router, agent) is True
    assert "Setup cancelled" in buf.getvalue()

