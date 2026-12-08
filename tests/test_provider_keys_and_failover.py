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
    assert rec_model == "gemini/gemini-3.5-flash-lite"
    assert saved_path == env_file
    assert os.environ["GEMINI_API_KEY"] == "AIza123456789xQ"
    env_text = env_file.read_text(encoding="utf-8")
    assert "OPENAI_API_KEY=sk-existing1234567890" in env_text
    assert "CUSTOM_VAR=keep_me" in env_text
    assert "GEMINI_API_KEY=AIza123456789xQ" in env_text
    assert "FORGE_MODEL=gemini/gemini-3.5-flash-lite" in env_text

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
    assert router.models[0] == "gemini/gemini-3.5-flash-lite"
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
    monkeypatch.setenv("FORGE_ALLOW_CROSS_PROVIDER_FALLBACK", "1")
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

    # Start with ONLY openai/gpt-4o-mini configured on router; env fallback discovers gemini/gemini-3.5-flash-lite
    router = ModelRouter(models=["openai/gpt-4o-mini"], max_retries=2)
    resp = router.chat([{"role": "user", "content": "hi"}])
    assert resp.choices[0].message.content == "Served by Gemini fallback"
    assert seen_models == ["openai/gpt-4o-mini", "openai/gpt-4o-mini", "gemini/gemini-3.5-flash-lite"]
    assert router.active_model == "gemini/gemini-3.5-flash-lite"

    out = capsys.readouterr().out
    assert "failing over to gemini/gemini-3.5-flash-lite" in out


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

    # 1. Run `/model` (no args): select 1 (Gemini) -> paste key -> select 3 (gemini-2.5-pro)
    answers = iter(["1", "AIzaWizardKey123xyz", "3"])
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

    # 2. Run `/setup`: keep existing key (""), choose custom model string (4 -> "gemini/gemini-2.5-flash-lite")
    answers2 = iter(["1", "", "4", "gemini/gemini-2.5-flash-lite"])
    monkeypatch.setattr("forge.interface.cli.Prompt.ask", lambda *a, **kw: next(answers2))
    assert handle_slash_command("/setup", router, agent) is True
    assert get_provider_key("gemini") == "AIzaWizardKey123xyz"
    assert router.active_model == "gemini/gemini-2.5-flash-lite"

    # 3. Select Ollama (4): skips API key prompt and selects ollama/qwen2.5-coder:7b
    answers3 = iter(["4", "1"])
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


def test_env_key_quote_and_whitespace_stripping(tmp_path, monkeypatch):
    from forge.config import (
        clean_env_value,
        get_provider_key,
        load_forge_env,
        save_provider_key,
    )

    env_file = tmp_path / ".env"
    env_file.write_text(
        'GEMINI_API_KEY=" \'AIzaEnvQuoted99\' \r"\n'
        "OPENAI_API_KEY='  sk-env-quoted-123  '\n"
        "GROQ_API_KEY=  gsk_spaced_456  \n"
        'ANTHROPIC_API_KEY="sk-ant-quoted-789"\n',
        encoding="utf-8",
    )
    for k in ("GEMINI_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY", "FORGE_MODEL"):
        monkeypatch.delenv(k, raising=False)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.config._REPO_ENV_PATH", env_file)
    monkeypatch.setattr("forge.config.resolve_writable_env_path", lambda preferred=None: preferred or env_file)

    assert clean_env_value('  "AIzaTest\r\n"  ') == "AIzaTest"
    load_forge_env()
    assert get_provider_key("gemini") == "AIzaEnvQuoted99"
    assert get_provider_key("openai") == "sk-env-quoted-123"
    assert get_provider_key("groq") == "gsk_spaced_456"
    assert get_provider_key("anthropic") == "sk-ant-quoted-789"

    save_provider_key("gemini", '  "AIzaSavedClean42\r\n"  ', env_path=env_file)
    assert os.environ["GEMINI_API_KEY"] == "AIzaSavedClean42"
    assert "GEMINI_API_KEY=AIzaSavedClean42" in env_file.read_text(encoding="utf-8")


def test_router_session_dead_model_circuit_breaker_ai_studio_reasoning_and_ollama_gate(monkeypatch):
    import urllib.request

    monkeypatch.setenv("GEMINI_API_KEY", ' "AIzaStudioKey99" \n')
    monkeypatch.setenv("OPENAI_API_KEY", "sk-healthy-openai")
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    monkeypatch.setattr("forge.orchestrator.router.time.sleep", lambda _: None)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *a, **kw: (_ for _ in ()).throw(OSError("connection refused")),
    )

    seen_calls: list[dict] = []

    def fake_completion(**kwargs):
        seen_calls.append(dict(kwargs))
        model = kwargs["model"]
        if model == "gemini/dead-model":
            raise litellm.NotFoundError(
                message="404 This model models/dead-model is not found",
                llm_provider="vertex_ai",
                model=model,
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=f"ok from {model}", tool_calls=None))],
            usage=SimpleNamespace(total_tokens=12, prompt_tokens=5),
        )

    monkeypatch.setattr("litellm.completion", fake_completion)
    monkeypatch.setattr("litellm.completion_cost", lambda completion_response: 0.0001)

    # 1. Dead model NotFoundError blacklists it, skips unreachable ollama/*, and promotes gpt-4o-mini
    router = ModelRouter(
        models=["gemini/dead-model", "ollama/qwen2.5-coder:7b", "openai/gpt-4o-mini"],
        role_models={"coder": "gemini/dead-model"},
        max_retries=2,
    )
    resp1 = router.chat([{"role": "user", "content": "step 1"}], role="coder")
    assert resp1.choices[0].message.content == "ok from openai/gpt-4o-mini"
    assert "gemini/dead-model" in router._disabled_models
    assert router.models[0] == "openai/gpt-4o-mini"
    assert router.active_model == "openai/gpt-4o-mini"
    assert [c["model"] for c in seen_calls] == ["gemini/dead-model", "openai/gpt-4o-mini"]
    # gpt-4o-mini must NOT receive reasoning_effort
    assert "reasoning_effort" not in seen_calls[1]
    # gemini/* must explicitly pass stripped api_key and vertex_project=None / vertex_location=None
    assert seen_calls[0]["api_key"] == "AIzaStudioKey99"
    assert seen_calls[0]["vertex_project"] is None
    assert seen_calls[0]["vertex_location"] is None

    # 2. Step 2 / subagent call even with preferred_model="gemini/dead-model" NEVER retries dead model
    seen_calls.clear()
    resp2 = router.chat(
        [{"role": "user", "content": "step 2"}],
        preferred_model="gemini/dead-model",
        role="coder",
    )
    assert resp2.choices[0].message.content == "ok from openai/gpt-4o-mini"
    assert [c["model"] for c in seen_calls] == ["openai/gpt-4o-mini"]

    # 3. Gemini 2.5 gets reasoning_effort="low" + AI Studio auth
    seen_calls.clear()
    router2 = ModelRouter(models=["gemini/gemini-2.5-flash"])
    router2.chat([{"role": "user", "content": "hi"}])
    assert seen_calls[0]["reasoning_effort"] == "low"
    assert seen_calls[0]["api_key"] == "AIzaStudioKey99"
    assert seen_calls[0]["vertex_project"] is None
    assert seen_calls[0]["vertex_location"] is None


def test_verify_project_prefers_workspace_venv_over_uv_and_sets_pythonpath(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    from forge.orchestrator.verify import detect_verification_commands, run_self_verification

    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text("[project]\nname='venvfirst'\n", encoding="utf-8")
    (tmp_path / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "app" / "mod.py").write_text("VAL = 7\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_mod.py").write_text(
        "from app.mod import VAL\n\ndef test_val():\n    assert VAL == 7\n",
        encoding="utf-8",
    )

    # Create workspace .venv executable alongside uv.lock
    if os.name == "nt":
        venv_py = tmp_path / ".venv" / "Scripts" / "python.exe"
    else:
        venv_py = tmp_path / ".venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.write_text("", encoding="utf-8")

    monkeypatch.setattr("shutil.which", lambda cmd: "/usr/bin/uv" if cmd == "uv" else None)
    cmds = detect_verification_commands()
    expected_cmd = f'"{venv_py}" -m pytest -x -q --tb=short'
    assert any(c["stage"] == "test" and c["command"] == expected_cmd for c in cmds)

    # Mock subprocess.run to verify test command + PYTHONPATH=.
    seen_subprocs: list[dict] = []

    def fake_run(cmd, **kwargs):
        seen_subprocs.append(
            {
                "cmd": cmd,
                "env": kwargs.get("env", {}),
                "cwd": kwargs.get("cwd"),
            }
        )
        return SimpleNamespace(returncode=0, stdout="1 passed in 0.12s\n", stderr="")

    monkeypatch.setattr("forge.orchestrator.verify.subprocess.run", fake_run)
    report = run_self_verification()
    assert report["all_passed"] is True
    test_call = seen_subprocs[0]
    assert test_call["env"].get("PYTHONPATH", "").startswith(".")
    assert str(venv_py) in test_call["cmd"]
    assert str(tmp_path) in str(test_call["cwd"])
    assert Path(sys.executable).name.lower().startswith("python")


def test_startup_interactive_selector_fast_resume_custom_and_nontty(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from forge.config import get_provider_key
    from forge.interface import cli as cli_mod

    env_file = tmp_path / ".env"
    monkeypatch.setattr("forge.config.resolve_writable_env_path", lambda preferred=None: preferred or env_file)
    for k in ("GEMINI_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "FORGE_MODEL", "FORGE_PROVIDER"):
        monkeypatch.delenv(k, raising=False)

    buf = io.StringIO()
    test_console = Console(file=buf, width=140, force_terminal=False)
    monkeypatch.setattr(cli_mod, "console", test_console)
    monkeypatch.setattr(cli_mod.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(cli_mod.sys, "stdout", SimpleNamespace(isatty=lambda: False))

    # 1. Fresh TTY startup: automatically runs 6-option selector before `You >` without typing /model
    created_routers: list[ModelRouter] = []
    orig_agent_init = cli_mod.AgentLoop.__init__

    def spy_agent_init(self, router, *args, **kwargs):
        created_routers.append(router)
        return orig_agent_init(self, router, *args, **kwargs)

    monkeypatch.setattr(cli_mod.AgentLoop, "__init__", spy_agent_init)
    answers = iter(["1", ' "AIzaStartKey77" ', "2"])
    monkeypatch.setattr(cli_mod.Prompt, "ask", lambda *a, **kw: next(answers))
    monkeypatch.setattr(test_console, "input", lambda *a, **kw: "exit")

    cli_mod.main(
        prompt=None,
        headless=False,
        output_format="text",
        resume=False,
        mcp_server=False,
        jsonrpc=False,
        dashboard=False,
        port=8765,
        replay=None,
    )

    out_txt = buf.getvalue()
    assert "6. Custom Model (Any LiteLLM ID)" in out_txt
    assert get_provider_key("gemini") == "AIzaStartKey77"
    assert os.environ["FORGE_MODEL"] == "gemini/gemini-3-flash-preview"
    assert os.environ["FORGE_PROVIDER"] == "gemini"
    assert created_routers[-1].models == ["gemini/gemini-3-flash-preview"]
    env_saved = env_file.read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=AIzaStartKey77" in env_saved
    assert "FORGE_MODEL=gemini/gemini-3-flash-preview" in env_saved
    assert "FORGE_PROVIDER=gemini" in env_saved

    # 2. Fast-resume when FORGE_MODEL + matching key already exist: pressing Enter resumes immediately
    buf2 = io.StringIO()
    test_console2 = Console(file=buf2, width=140, force_terminal=False)
    monkeypatch.setattr(cli_mod, "console", test_console2)
    resume_answers = iter([""])
    monkeypatch.setattr(cli_mod.Prompt, "ask", lambda *a, **kw: next(resume_answers))
    monkeypatch.setattr(test_console2, "input", lambda *a, **kw: "exit")

    cli_mod.main(
        prompt=None,
        headless=False,
        output_format="text",
        resume=False,
        mcp_server=False,
        jsonrpc=False,
        dashboard=False,
        port=8765,
        replay=None,
    )
    out2 = buf2.getvalue()
    assert "Current model: gemini/gemini-3-flash-preview — Press Enter to start immediately, or pick a number (1-6) to switch:" in out2
    assert created_routers[-1].active_model == "gemini/gemini-3-flash-preview"

    # 3. Option 6 (Custom Model) saves model + FORGE_PROVIDER + optional env key
    custom_answers = iter(["6", "openrouter/deepseek/deepseek-r1", "OPENROUTER_API_KEY", "or-secret-999"])
    monkeypatch.setattr(cli_mod.Prompt, "ask", lambda *a, **kw: next(custom_answers))
    r_custom = ModelRouter(models=get_startup_models())
    selected = cli_mod.run_model_setup_wizard(r_custom, active_console=test_console2, env_path=env_file, allow_resume=False)
    assert selected == "openrouter/deepseek/deepseek-r1"
    assert os.environ["OPENROUTER_API_KEY"] == "or-secret-999"
    assert os.environ["FORGE_PROVIDER"] == "openrouter"
    assert r_custom.models == ["openrouter/deepseek/deepseek-r1"]

    # 4. Non-TTY headless run skips prompt completely and uses FORGE_MODEL directly
    buf3 = io.StringIO()
    monkeypatch.setattr(cli_mod, "console", Console(file=buf3, width=120, force_terminal=False))
    monkeypatch.setattr(cli_mod.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setenv("FORGE_MODEL", "gemini/gemini-3-flash-preview")
    monkeypatch.setattr(cli_mod.Prompt, "ask", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Prompt should not run in non-TTY")))
    monkeypatch.setattr(cli_mod.AgentLoop, "run_turn", lambda self, p: f"used:{self.router.models}")
    runner = CliRunner()
    res = runner.invoke(cli_mod.app, ["-p", "Hello"])
    assert res.exit_code == 0
    assert "gemini/gemini-3-flash-preview" in buf3.getvalue()
    assert "openai/gpt-4o-mini" not in buf3.getvalue()


def test_strict_provider_isolation_disables_openai_fallback_and_key_remove(tmp_path, monkeypatch):
    import pytest
    from forge.config import get_provider_key

    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_API_KEY=sk-unwanted-openai\nGEMINI_API_KEY=AIzaInvalidKey\nGROQ_API_KEY=gsk-clear-me\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("forge.config.resolve_writable_env_path", lambda preferred=None: preferred or env_file)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-unwanted-openai")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaInvalidKey")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-clear-me")
    monkeypatch.setenv("FORGE_MODEL", "gemini/gemini-2.5-flash")
    monkeypatch.setenv("FORGE_PROVIDER", "gemini")
    monkeypatch.delenv("FORGE_ALLOW_CROSS_PROVIDER_FALLBACK", raising=False)

    # 1. Startup models locked strictly to FORGE_MODEL (no OpenAI appended)
    startup_models = get_startup_models(["openai/gpt-4o-mini", "groq/llama-3.3-70b-versatile"])
    assert startup_models == ["gemini/gemini-2.5-flash"]

    # 2. Failure on active Gemini model raises clear Gemini error and NEVER falls back to OpenAI
    seen_models: list[str] = []

    def fake_completion(**kwargs):
        seen_models.append(kwargs["model"])
        raise litellm.AuthenticationError(
            message="API key not valid for Gemini",
            llm_provider="gemini",
            model=kwargs["model"],
        )

    monkeypatch.setattr("litellm.completion", fake_completion)
    router = ModelRouter(models=startup_models, strict_provider=True, max_retries=2)
    with pytest.raises(RuntimeError) as exc_info:
        router.chat([{"role": "user", "content": "hi"}])

    assert seen_models == ["gemini/gemini-2.5-flash"]
    assert "openai/gpt-4o-mini" not in seen_models
    err_msg = str(exc_info.value)
    assert "Provider 'gemini' failed" in err_msg
    assert "Cross-provider fallback is disabled" in err_msg

    # 3. `/key remove openai` and `/key clear groq` delete keys from os.environ and .env
    buf = io.StringIO()
    test_console = Console(file=buf, width=120, force_terminal=False)
    monkeypatch.setattr("forge.interface.cli.console", test_console)
    agent = AgentLoop(router=router, auto_verify=False)

    assert handle_slash_command("/key remove openai", router, agent) is True
    assert get_provider_key("openai") == ""
    assert "OPENAI_API_KEY" not in os.environ
    assert "OPENAI_API_KEY" not in env_file.read_text(encoding="utf-8")

    assert handle_slash_command("/key clear groq", router, agent) is True
    assert "GROQ_API_KEY" not in os.environ
    assert "GROQ_API_KEY" not in env_file.read_text(encoding="utf-8")


def test_prompt_masked_secret_live_asterisks_backspace_and_nontty_safety(monkeypatch):
    import sys
    import pytest
    from forge.interface import cli as cli_mod

    # 1. Interactive TTY character-by-character masking + backspace + special prefix ignore + Enter
    fake_out = io.StringIO()
    monkeypatch.setattr(cli_mod.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(cli_mod.sys, "stdout", fake_out)

    # Sequence: "A", "I", "x", "\x08" (backspace 'x'), "\xe0", "H" (arrow prefix ignored), "z", "a", "\r"
    if os.name == "nt":
        import msvcrt

        keystrokes = iter(["A", "I", "x", "\x08", "\xe0", "H", "z", "a", "\r"])
        monkeypatch.setattr(msvcrt, "getwch", lambda: next(keystrokes))
    else:
        import termios
        import tty

        keystrokes = iter(["A", "I", "x", "\x7f", "z", "a", "\n"])
        monkeypatch.setattr(cli_mod.sys.stdin, "fileno", lambda: 0)
        monkeypatch.setattr(cli_mod.sys.stdin, "read", lambda n=1: next(keystrokes))
        monkeypatch.setattr(termios, "tcgetattr", lambda fd: [])
        monkeypatch.setattr(termios, "tcsetattr", lambda fd, when, attrs: None)
        monkeypatch.setattr(tty, "setraw", lambda fd: None)

    secret = cli_mod.prompt_masked_secret("Enter your Google Gemini API key: ")
    assert secret == "AIza"
    out_str = fake_out.getvalue()
    assert out_str.startswith("Enter your Google Gemini API key: ")
    assert "***\b \b**\n" in out_str

    # 2. Ctrl+C (\x03) raises KeyboardInterrupt cleanly
    if os.name == "nt":
        import msvcrt

        ctrl_seq = iter(["\x03"])
        monkeypatch.setattr(msvcrt, "getwch", lambda: next(ctrl_seq))
        with pytest.raises(KeyboardInterrupt):
            cli_mod.prompt_masked_secret("Key: ")

    # 3. Non-TTY falls back cleanly to builtins.input
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr("builtins.input", lambda label="": "sk-fallback-input")
    assert cli_mod.prompt_masked_secret("Enter key: ") == "sk-fallback-input"


def test_gemini_35_default_accepts_aiza_and_aq_keys_leading_slash_and_clean_error(tmp_path, monkeypatch):
    from forge.config import PROVIDER_CATALOG, get_provider_key
    from forge.interface import cli as cli_mod
    from forge.policy.permissions import PermissionMode
    from forge.tools.registry import permission_engine

    # (a) gemini/gemini-3.5-flash-lite is Option 1 and default Gemini model
    assert PROVIDER_CATALOG["gemini"]["models"] == [
        "gemini/gemini-3.5-flash-lite",
        "gemini/gemini-3-flash-preview",
        "gemini/gemini-2.5-pro",
    ]
    assert resolve_model_alias("gemini") == "gemini/gemini-3.5-flash-lite"

    # (b) Both AQ.... and AIza... keys are accepted cleanly without warning or re-prompt
    env_file = tmp_path / ".env"
    monkeypatch.setattr("forge.config.resolve_writable_env_path", lambda preferred=None: preferred or env_file)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("FORGE_MODEL", raising=False)

    buf = io.StringIO()
    test_console = Console(file=buf, width=140, force_terminal=False)
    monkeypatch.setattr(cli_mod, "console", test_console)

    # First enter an AQ. key -> accepted straight into model menu (select option 1)
    answers_aq = iter(["1", "  AQ.AbC123StudioToken  ", "1"])
    monkeypatch.setattr(cli_mod.Prompt, "ask", lambda *a, **kw: next(answers_aq))

    router = ModelRouter(models=get_startup_models())
    selected_aq = cli_mod.run_model_setup_wizard(router, active_console=test_console, env_path=env_file, allow_resume=False)
    out_aq = buf.getvalue()
    assert selected_aq == "gemini/gemini-3.5-flash-lite"
    assert get_provider_key("gemini") == "AQ.AbC123StudioToken"
    assert "Warning:" not in out_aq
    assert router.models == ["gemini/gemini-3.5-flash-lite"]

    # Also verify AIza... key replacement is accepted cleanly into model menu
    answers_aiza = iter(["1", "AIzaValidStudioKey123", "1"])
    monkeypatch.setattr(cli_mod.Prompt, "ask", lambda *a, **kw: next(answers_aiza))
    selected_aiza = cli_mod.run_model_setup_wizard(router, active_console=test_console, env_path=env_file, allow_resume=False)
    assert selected_aiza == "gemini/gemini-3.5-flash-lite"
    assert get_provider_key("gemini") == "AIzaValidStudioKey123"

    # (c) Leading whitespace on slash commands (`" /mode accept-edits"`) works directly and in REPL
    orig_mode = permission_engine.mode
    try:
        permission_engine.set_mode(PermissionMode.ASK)
        agent = AgentLoop(router=router, auto_verify=False)
        assert handle_slash_command(" /mode accept-edits", router, agent) is True
        assert permission_engine.mode == PermissionMode.ACCEPT_EDITS

        # (d) REPL strips `" /mode autonomous"` and catches RuntimeError from _exec_turn cleanly back to `You >`
        buf2 = io.StringIO()
        test_console2 = Console(file=buf2, width=140, force_terminal=False)
        monkeypatch.setattr(cli_mod, "console", test_console2)
        monkeypatch.setattr(cli_mod.sys, "stdin", SimpleNamespace(isatty=lambda: False))
        monkeypatch.setattr(cli_mod.sys, "stdout", SimpleNamespace(isatty=lambda: False))

        repl_inputs = iter(["  /mode autonomous", "trigger runtime error", "exit"])
        monkeypatch.setattr(test_console2, "input", lambda *a, **kw: next(repl_inputs))
        monkeypatch.setattr(
            cli_mod.AgentLoop,
            "run_turn",
            lambda self, p: (_ for _ in ()).throw(RuntimeError("401 Invalid Gemini key")),
        )

        cli_mod.main(
            prompt=None,
            headless=False,
            output_format="text",
            resume=False,
            mcp_server=False,
            jsonrpc=False,
            dashboard=False,
            port=8765,
            replay=None,
        )
        repl_out = buf2.getvalue()
        assert permission_engine.mode == PermissionMode.AUTONOMOUS
        assert "Error: 401 Invalid Gemini key" in repl_out
        assert "Traceback" not in repl_out
    finally:
        permission_engine.set_mode(orig_mode)


def test_gemini_retry_delay_parsing_same_provider_429_fallback_and_clean_summary(monkeypatch):
    from forge.orchestrator.router import _parse_retry_after_seconds, _summarize_error

    google_429_body = (
        'litellm.MidStreamFallbackError: litellm.RateLimitError: vertex_ai_betaException - b\'{\\n'
        '  "error": {\\n'
        '    "code": 429,\\n'
        '    "message": "You exceeded your current quota. Please retry in 37.406928343s.",\\n'
        '    "status": "RESOURCE_EXHAUSTED",\\n'
        '    "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37s"}]\\n'
        '  }\\n}\''
    )
    exc_429 = litellm.RateLimitError(message=google_429_body, llm_provider="gemini", model="gemini/gemini-3.5-flash-lite")

    parsed = _parse_retry_after_seconds(exc_429)
    assert parsed == 37.91
    summary = _summarize_error(exc_429)
    assert "You exceeded your current quota" in summary
    assert len(summary) <= 200
    assert "\n" not in summary

    # Same-provider 429 fallback moves from gemini-3.5-flash-lite -> gemini-3-flash-preview (never OpenAI)
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestKey123")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-never-use-me")
    monkeypatch.delenv("FORGE_ALLOW_CROSS_PROVIDER_FALLBACK", raising=False)
    sleeps: list[float] = []
    monkeypatch.setattr("forge.orchestrator.router.time.sleep", lambda s: sleeps.append(s))

    seen_models: list[str] = []

    def fake_completion(**kwargs):
        seen_models.append(kwargs["model"])
        if kwargs["model"] == "gemini/gemini-3.5-flash-lite":
            raise exc_429
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Recovered on Gemini 3 Flash", tool_calls=None))],
            usage=SimpleNamespace(total_tokens=20, prompt_tokens=10),
        )

    monkeypatch.setattr("litellm.completion", fake_completion)
    monkeypatch.setattr("litellm.completion_cost", lambda completion_response: 0.0001)

    router = ModelRouter(models=["gemini/gemini-3.5-flash-lite"], strict_provider=True)
    resp = router.chat([{"role": "user", "content": "hi"}])
    assert resp.choices[0].message.content == "Recovered on Gemini 3 Flash"
    assert sleeps == [37.91]
    assert seen_models == [
        "gemini/gemini-3.5-flash-lite",
        "gemini/gemini-3.5-flash-lite",
        "gemini/gemini-3-flash-preview",
    ]
    assert "openai/gpt-4o-mini" not in seen_models


def test_esc_cancel_does_not_disable_model_preserves_partial_and_resets_tui(tmp_path, monkeypatch, capsys):
    import threading
    import pytest
    from forge.orchestrator.router import UserCancelledError, classify_error

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.sandbox.guard.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.state.session.SESSION_FILE", tmp_path / ".forge" / "last_session.json")
    monkeypatch.setattr("forge.state.checkpoints.TURN_ARCHIVE_FILE", tmp_path / ".forge" / "turns.json")
    monkeypatch.setattr("forge.orchestrator.loop.TELEMETRY_FILE", tmp_path / ".forge" / "telemetry.jsonl")
    monkeypatch.setattr("forge.state.telemetry.TRANSCRIPT_FILE", tmp_path / ".forge" / "transcript.jsonl")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaCancelTestKey")
    monkeypatch.delenv("FORGE_ALLOW_CROSS_PROVIDER_FALLBACK", raising=False)

    # 1. Cancel mid-stream: stream closes cleanly, model stays enabled, NO failover / "All providers failed"
    cancel_ev = threading.Event()
    stream_closed = {"closed": False}

    class ClosableStream:
        def __init__(self, chunks):
            self._it = iter(chunks)

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._it)

        def close(self):
            stream_closed["closed"] = True

    def fake_completion(**kwargs):
        if kwargs["model"] == "gemini/gemini-3.5-flash-lite" and not cancel_ev.is_set():
            # On turn 1 (stream mode): emit 1 token then simulate Esc trigger before 2nd chunk
            class TriggeringStream(ClosableStream):
                def __init__(self):
                    super().__init__([
                        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Partial ", tool_calls=None))], usage=None),
                        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="more", tool_calls=None))], usage=None),
                    ])
                    self._count = 0

                def __next__(self):
                    self._count += 1
                    if self._count == 2:
                        cancel_ev.set()
                    return super().__next__()

            if kwargs.get("stream") and getattr(fake_completion, "call_no", 0) == 0:
                fake_completion.call_no = 1
                return TriggeringStream()
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Resumed OK on Gemini", tool_calls=None))],
            usage=SimpleNamespace(total_tokens=15, prompt_tokens=5),
        )

    fake_completion.call_no = 0
    monkeypatch.setattr("litellm.completion", fake_completion)
    monkeypatch.setattr("litellm.completion_cost", lambda completion_response: 0.0001)
    monkeypatch.setattr("forge.orchestrator.router.time.sleep", lambda _: None)

    router = ModelRouter(models=["gemini/gemini-3.5-flash-lite", "openai/gpt-4o-mini"], strict_provider=True)
    with pytest.raises(UserCancelledError) as cancel_info:
        router.chat([{"role": "user", "content": "hi"}], cancel_event=cancel_ev)

    assert stream_closed["closed"] is True
    assert cancel_info.value.partial_content == "Partial "
    assert "gemini/gemini-3.5-flash-lite" not in router._disabled_models
    assert router.models[0] == "gemini/gemini-3.5-flash-lite"
    out = capsys.readouterr().out
    assert "disabled for session" not in out
    assert "All providers failed" not in out

    # Next request on the SAME router & SAME model succeeds immediately
    cancel_ev.clear()
    resp2 = router.chat([{"role": "user", "content": "next"}])
    assert resp2.choices[0].message.content == "Resumed OK on Gemini"
    assert router.active_model == "gemini/gemini-3.5-flash-lite"

    # 2. AgentLoop preserves partial output on UserCancelledError and emits turn_interrupted
    partial_loop = AgentLoop(router=router, auto_verify=False)
    monkeypatch.setattr(
        router,
        "chat",
        lambda msgs, tools=None, **kw: (_ for _ in ()).throw(
            UserCancelledError("Cancelled via Esc during LLM stream.", partial_content="Working on route")
        ),
    )
    events: list[str] = []
    partial_loop.on_event = lambda et, pl: events.append(et)
    reply = partial_loop.run_turn("Build API")
    assert reply.startswith("Interrupted.")
    assert "turn_interrupted" in events
    assert "turn_complete" not in events
    assert any(
        m.get("role") == "assistant" and "Working on route" in str(m.get("content", "")) and "[Interrupted by user]" in str(m.get("content", ""))
        for m in partial_loop.messages
    )

    # 3. Real auth error vs rate_limit error classification & hints
    auth_exc = litellm.AuthenticationError(message="401 Invalid key", llm_provider="gemini", model="gemini/gemini-3.5-flash-lite")
    rate_exc = litellm.RateLimitError(message="429 too many requests", llm_provider="gemini", model="gemini/gemini-3.5-flash-lite")
    assert classify_error(auth_exc) == "auth_error"
    assert classify_error(rate_exc) == "rate_limit"
    assert classify_error(TimeoutError("timed out")) == "transient"

    auth_router = ModelRouter(models=["gemini/gemini-3.5-flash-lite"], strict_provider=True, max_retries=3)
    monkeypatch.setattr("litellm.completion", lambda **kw: (_ for _ in ()).throw(auth_exc))
    with pytest.raises(RuntimeError) as auth_err:
        auth_router.chat([{"role": "user", "content": "hi"}])
    assert "gemini/gemini-3.5-flash-lite" in auth_router._disabled_models
    assert "/key gemini" in str(auth_err.value)
    assert "FORGE_ALLOW_CROSS_PROVIDER_FALLBACK=1" in str(auth_err.value)

    # Rate limit must NOT disable model and must NOT suggest `/key` credentials fix
    rate_router = ModelRouter(models=["gemini/gemini-3.5-flash-lite"], strict_provider=True, max_retries=3)
    monkeypatch.setattr("litellm.completion", lambda **kw: (_ for _ in ()).throw(rate_exc))
    with pytest.raises(RuntimeError) as rate_err:
        rate_router.chat([{"role": "user", "content": "hi"}])
    assert "gemini/gemini-3.5-flash-lite" not in rate_router._disabled_models
    assert "/key" not in str(rate_err.value)

    # 4. StreamingTUI stops Live cleanly in finally and resets phase from Verifying on error/cancel
    buf = io.StringIO()
    con = Console(file=buf, width=120, height=24, force_terminal=False)
    tui = StreamingTUI(console=con)
    live_exits = {"n": 0}

    class SpyLive:
        def __init__(self, renderable, *a, **kw):
            assert kw.get("vertical_overflow") == "ellipsis"
            assert kw.get("redirect_stdout") is True
            assert kw.get("redirect_stderr") is True

        def __enter__(self):
            return self

        def __exit__(self, *a):
            live_exits["n"] += 1
            return False

        def update(self, r):
            pass

    monkeypatch.setattr("forge.interface.tui.Live", SpyLive)

    def fail_during_verifying():
        tui.on_event("tool_call", {"tool": "VerifyProject", "arguments": "{}"})
        assert tui._phase == "Verifying"
        tui.on_event("turn_interrupted", {"steps": 1, "max_steps": 40})
        return "Interrupted."

    res = tui.run_with_live(fail_during_verifying)
    assert res == "Interrupted."
    assert live_exits["n"] == 1
    assert tui._live is None
    assert tui._phase == "Coding"
    assert "FORGE Task Completed" not in buf.getvalue()







