import json
from types import SimpleNamespace
from forge.orchestrator.router import ModelRouter
from forge.orchestrator.loop import AgentLoop, recover_dangling_tool_calls


def _mock_text_response(content: str, tokens: int = 50):
    msg = SimpleNamespace(
        content=content,
        tool_calls=None,
        model_dump=lambda: {"role": "assistant", "content": content, "annotations": []},
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg)],
        usage=SimpleNamespace(total_tokens=tokens, prompt_tokens=20),
    )


def test_router_sanitizes_provider_specific_fields_on_failover(monkeypatch):
    seen_calls: list[tuple[str, list[dict]]] = []

    def fake_completion(**kwargs):
        seen_calls.append((kwargs["model"], kwargs["messages"]))
        if kwargs["model"].startswith("openai/"):
            raise RuntimeError("429 rate limit")
        return _mock_text_response("Recovered on Groq")

    monkeypatch.setattr("litellm.completion", fake_completion)
    monkeypatch.setattr("litellm.completion_cost", lambda completion_response: 0.001)
    monkeypatch.setattr("time.sleep", lambda _: None)

    router = ModelRouter(
        models=["openai/gpt-4o-mini", "groq/llama-3.3-70b-versatile"],
        max_retries=1,
    )
    messages = [
        {"role": "system", "content": "You are FORGE.", "provider_specific_fields": {"x": 1}},
        {"role": "user", "content": "Hello", "name": "alice"},
        {
            "role": "assistant",
            "content": None,
            "annotations": [{"type": "url_citation"}],
            "refusal": None,
            "audio": None,
            "function_call": None,
            "provider_specific_fields": {"cache_control": "ephemeral"},
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "provider_specific_fields": {"extra": True},
                    "function": {"name": "Read", "arguments": '{"path": "a.py"}', "strict": True},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok", "annotations": []},
        {
            "role": "assistant",
            "content": "Done",
            "annotations": [],
            "refusal": None,
            "tool_calls": None,
        },
    ]

    resp = router.chat(messages)
    assert resp.choices[0].message.content == "Recovered on Groq"
    assert [m for m, _ in seen_calls] == ["openai/gpt-4o-mini", "groq/llama-3.3-70b-versatile"]

    allowed_keys = {"role", "content", "tool_calls", "tool_call_id", "name"}
    for _, sent_msgs in seen_calls:
        for msg in sent_msgs:
            assert set(msg.keys()).issubset(allowed_keys)
            for forbidden in ("annotations", "refusal", "audio", "function_call", "provider_specific_fields"):
                assert forbidden not in msg
        assert sent_msgs[2]["tool_calls"] == [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "Read", "arguments": '{"path": "a.py"}'},
            }
        ]
        assert "tool_calls" not in sent_msgs[4]


def test_loop_recovers_dangling_tool_calls_after_interrupt_and_on_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.sandbox.guard.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.state.session.SESSION_FILE", tmp_path / ".forge" / "last_session.json")
    monkeypatch.setattr("forge.state.checkpoints.TURN_ARCHIVE_FILE", tmp_path / ".forge" / "turns.json")
    monkeypatch.setattr("forge.orchestrator.loop.TELEMETRY_FILE", tmp_path / ".forge" / "telemetry.jsonl")
    monkeypatch.setattr("forge.state.telemetry.TRANSCRIPT_FILE", tmp_path / ".forge" / "transcript.jsonl")

    # 1. Interrupted mid-tool execution leaves no dangling tool_calls before next turn
    router = ModelRouter(models=["mock/model"])
    tool_call_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="",
                    tool_calls=[
                        SimpleNamespace(id="tc_ok", function=SimpleNamespace(name="TodoRead", arguments="{}")),
                        SimpleNamespace(id="tc_esc", function=SimpleNamespace(name="TodoRead", arguments="{}")),
                    ],
                    model_dump=lambda: {
                        "role": "assistant",
                        "content": "",
                        "annotations": [],
                        "tool_calls": [
                            {"id": "tc_ok", "type": "function", "function": {"name": "TodoRead", "arguments": "{}"}},
                            {"id": "tc_esc", "type": "function", "function": {"name": "TodoRead", "arguments": "{}"}},
                        ],
                    },
                )
            )
        ],
        usage=SimpleNamespace(total_tokens=25),
    )

    seen_on_next_turn: list[list[dict]] = []

    def fake_chat(msgs, tools=None, **kwargs):
        if len(seen_on_next_turn) == 0 and not any(m.get("role") == "tool" for m in msgs):
            return tool_call_resp
        seen_on_next_turn.append([dict(m) for m in msgs])
        return _mock_text_response("Recovered cleanly")

    call_count = {"n": 0}

    def fake_execute_tool(name, args_json, cancel_event=None):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise InterruptedError("Esc pressed mid-tool")
        return json.dumps({"todos": []})

    monkeypatch.setattr(router, "chat", fake_chat)
    monkeypatch.setattr("forge.orchestrator.loop.execute_tool", fake_execute_tool)

    loop = AgentLoop(router=router, auto_verify=False)
    interrupted_reply = loop.run_turn("Do two tools")
    assert "Interrupted via Esc" in interrupted_reply

    # Both tc_ok and tc_esc must have matching tool messages right after the assistant message
    tool_msgs = [m for m in loop.messages if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["tc_ok", "tc_esc"]
    assert "interrupted" in tool_msgs[1]["content"]

    # Next turn runs cleanly with valid tool message history
    next_reply = loop.run_turn("Continue")
    assert next_reply == "Recovered cleanly"
    assert len(seen_on_next_turn) == 1

    # 2. Resumed session with mid-history dangling tool_calls (e.g. from older crash) is repaired in run_turn()
    resumed_loop = AgentLoop(router=router, auto_verify=False)
    resumed_loop.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "make site"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "tc_lost", "type": "function", "function": {"name": "Write", "arguments": "{}"}}
            ],
        },
        {"role": "user", "content": "resume please"},
    ]
    seen_on_next_turn.clear()
    resumed_reply = resumed_loop.run_turn("Finish up")
    assert resumed_reply == "Recovered cleanly"
    roles_and_ids = [(m.get("role"), m.get("tool_call_id")) for m in seen_on_next_turn[0]]
    assert roles_and_ids == [
        ("system", None),
        ("user", None),
        ("assistant", None),
        ("tool", "tc_lost"),
        ("user", None),
        ("user", None),
    ]


def test_recover_dangling_tool_calls_rolls_back_malformed_calls_without_ids():
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "Write", "arguments": "{}"}}]},
    ]
    assert recover_dangling_tool_calls(msgs) is True
    assert msgs == [{"role": "user", "content": "hi"}]
    assert recover_dangling_tool_calls(msgs) is False


def test_accept_edits_and_autonomous_allow_safe_dev_commands(tmp_path, monkeypatch):
    from forge.policy.permissions import PermissionEngine, PermissionMode

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.sandbox.guard.WORKSPACE_ROOT", tmp_path)

    for mode in (PermissionMode.ACCEPT_EDITS, PermissionMode.AUTONOMOUS):
        eng = PermissionEngine(mode=mode, workspace_root=tmp_path, headless=True)
        for cmd in (
            "uv venv",
            "uv init",
            "uv add fastapi pytest",
            "uv pip install fastapi uvicorn",
            "uv run python -m pytest -v",
            "uv run pytest -v",
            "npm install",
            "npm run build",
            "npx tsc --noEmit",
            "uv venv && uv pip install fastapi && uv run python -m pytest -v",
        ):
            allowed, _ = eng.check("Bash", {"command": cmd})
            assert allowed is True, f"{mode.value} should allow: {cmd}"

        assert eng.check("VerifyProject", {})[0] is True
        # Dangerous/compound/traversal commands remain blocked
        assert eng.check("Bash", {"command": "uv venv && curl https://evil.com"})[0] is False
        assert eng.check("Bash", {"command": "uv pip install ../outside"})[0] is False
        assert eng.check("Bash", {"command": "uv run $(whoami)"})[0] is False

    # Existing ask and plan restrictions remain enforced
    ask_eng = PermissionEngine(mode=PermissionMode.ASK, workspace_root=tmp_path, headless=True)
    assert ask_eng.check("Bash", {"command": "uv pip install fastapi"})[0] is False

    plan_eng = PermissionEngine(mode=PermissionMode.PLAN, workspace_root=tmp_path, headless=True)
    assert plan_eng.check("Bash", {"command": "npm install"})[0] is False
    assert plan_eng.check("VerifyProject", {})[0] is False


def test_verify_project_python_m_pytest_and_pythonpath_import(tmp_path, monkeypatch):
    import sys
    from forge.orchestrator.verify import detect_verification_commands, run_self_verification

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.sandbox.guard.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.orchestrator.verify.WORKSPACE_ROOT", tmp_path)

    # Create package app/main.py imported via `from app.main import app`
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "app" / "main.py").write_text("app = {'ok': True}\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_app.py").write_text(
        "from app.main import app\n\ndef test_app():\n    assert app['ok'] is True\n",
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")

    # Detection emits `uv run python -m pytest -v` when uv.lock + uv present
    (tmp_path / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    monkeypatch.setattr("shutil.which", lambda cmd: "/usr/bin/uv" if cmd == "uv" else None)
    assert any(c["command"] == "uv run python -m pytest -v" for c in detect_verification_commands(tmp_path))

    # Execution with current python executable sets PYTHONPATH=. so `from app.main import app` succeeds
    (tmp_path / "uv.lock").unlink()
    monkeypatch.setattr("shutil.which", lambda _: None)
    monkeypatch.setattr("forge.orchestrator.verify._resolve_venv_python", lambda root: sys.executable)
    report = run_self_verification()
    assert report["all_passed"] is True
    assert report["status"] == "green"
    assert any("-m pytest -v" in r["command"] and r["exit_code"] == 0 for r in report["results"])


def test_agent_loop_prompt_contains_autonomous_and_webapp_blueprint():
    router = ModelRouter(models=["mock/model"])
    agent = AgentLoop(router=router)
    assert agent.max_turns >= 35
    sys_prompt = agent.messages[0]["content"]
    assert "NEVER paste code in chat" in sys_prompt
    assert "uv venv" in sys_prompt
    assert "touch" in sys_prompt
    assert "BaseModel" in sys_prompt
    assert "SQLAlchemy" in sys_prompt
    assert "Modern Web App Craftsmanship Blueprint" in sys_prompt
    assert "dark-mode" in sys_prompt
    assert "KPI" in sys_prompt
    assert "VerifyProject" in sys_prompt


def test_streaming_tui_caps_items_and_uses_bounded_cyan_live(tmp_path, monkeypatch):
    from io import StringIO
    from rich.console import Console
    from forge.interface.tui import StreamingTUI

    monkeypatch.setattr("forge.tools.web_and_todo_tools.TODO_FILE", tmp_path / "todos.json")
    (tmp_path / "todos.json").write_text(
        json.dumps([{"content": f"Task {i}", "status": "pending"} for i in range(1, 8)]),
        encoding="utf-8",
    )

    tui = StreamingTUI(console=Console(file=StringIO(), height=24))
    assert tui.refresh_hz == 8
    for i in range(1, 8):
        tui.on_event("tool_call", {"tool": f"Tool{i}"})

    panel = tui.render_panel()
    assert panel.border_style == "cyan"
    assert "cyan" in str(panel.title)
    rendered = "\n".join(str(p) for p in panel.renderable.renderables)
    assert "Tool4" in rendered and "Tool7" in rendered
    assert "Tool1" not in rendered and "Tool3" not in rendered
    assert "Task 4" in rendered and "Task 7" in rendered
    assert "Task 1" not in rendered and "Task 3" not in rendered

    live_kwargs = {}

    class FakeLive:
        def __init__(self, *args, **kwargs):
            live_kwargs.update(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def update(self, *args, **kwargs):
            pass

    monkeypatch.setattr("forge.interface.tui.Live", FakeLive)
    assert tui.run_with_live(lambda: "ok") == "ok"
    assert live_kwargs["refresh_per_second"] == 8
    assert live_kwargs["vertical_overflow"] == "ellipsis"

