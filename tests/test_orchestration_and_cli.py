import json
import subprocess
from types import SimpleNamespace
import pytest
from typer.testing import CliRunner

from forge.interface.cli import app
from forge.orchestrator.router import ModelRouter, BudgetExceededError
from forge.orchestrator.loop import AgentLoop
from forge.orchestrator.subagents import load_agent_configs
from forge.orchestrator.verify import detect_verification_commands, run_self_verification
from forge.sandbox.worktrees import run_parallel_worktree_tasks
from forge.tools.mcp_bridge import get_mcp_tool_schemas, call_mcp_tool


def _make_mock_response(content: str = "", tool_calls: list | None = None, tokens: int = 120):
    msg = SimpleNamespace(
        content=content,
        tool_calls=tool_calls,
        model_dump=lambda: {"role": "assistant", "content": content},
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg)],
        usage=SimpleNamespace(total_tokens=tokens),
    )


def test_router_failover_and_budget_cap(monkeypatch):
    calls = []

    def fake_completion(**kwargs):
        calls.append(kwargs["model"])
        if kwargs["model"] == "provider-1/failing-model":
            raise RuntimeError("429 Too Many Requests")
        return _make_mock_response("Recovered via fallback", tokens=200)

    monkeypatch.setattr("litellm.completion", fake_completion)
    monkeypatch.setattr("litellm.completion_cost", lambda completion_response: 0.05)
    monkeypatch.setattr("time.sleep", lambda _: None)

    router = ModelRouter(models=["provider-1/failing-model", "provider-2/healthy-model"], budget_cap_usd=0.08, max_retries=1)
    resp = router.chat([{"role": "user", "content": "hi"}])
    assert resp.choices[0].message.content == "Recovered via fallback"
    assert calls == ["provider-1/failing-model", "provider-2/healthy-model"]

    # Next call should hit hard budget cap ($0.05 + $0.05 > $0.08)
    router.chat([{"role": "user", "content": "second"}])
    with pytest.raises(BudgetExceededError):
        router.chat([{"role": "user", "content": "third"}])


def test_crewai_flow_agent_loop_parallel_tools(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.sandbox.guard.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.state.session.SESSION_FILE", tmp_path / ".forge" / "last_session.json")
    monkeypatch.setattr("forge.state.checkpoints.TURN_ARCHIVE_FILE", tmp_path / ".forge" / "turns.json")
    monkeypatch.setattr("forge.orchestrator.loop.TELEMETRY_FILE", tmp_path / ".forge" / "telemetry.jsonl")

    (tmp_path / "alpha.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "beta.py").write_text("y = 2\n", encoding="utf-8")

    # Recorded offline LLM cassette: Turn 1 issues 2 parallel Read calls; Turn 2 summarizes
    cassette = [
        _make_mock_response(
            tool_calls=[
                SimpleNamespace(id="tc_1", function=SimpleNamespace(name="Read", arguments='{"path": "alpha.py"}')),
                SimpleNamespace(id="tc_2", function=SimpleNamespace(name="Read", arguments='{"path": "beta.py"}')),
            ]
        ),
        _make_mock_response("Both alpha.py and beta.py were read in parallel."),
    ]

    router = ModelRouter(models=["mock/model"])
    monkeypatch.setattr(router, "chat", lambda messages, tools=None, preferred_model=None: cassette.pop(0))

    loop = AgentLoop(router=router)
    reply = loop.run_turn("Read alpha.py and beta.py")
    assert "parallel" in reply
    assert (tmp_path / ".forge" / "telemetry.jsonl").is_file()


def test_six_markdown_subagents_loaded(tmp_path, monkeypatch):
    monkeypatch.setattr("forge.orchestrator.subagents.AGENTS_DIR", tmp_path / "agents")
    configs = load_agent_configs()
    expected = {"explorer", "architect", "implementer", "tester", "reviewer", "security_auditor"}
    assert expected.issubset(set(configs.keys()))


def test_parallel_git_worktree_merge_and_conflict(tmp_path, monkeypatch):
    monkeypatch.setattr("forge.sandbox.worktrees.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.sandbox.worktrees.WORKTREE_BASE", tmp_path / ".forge" / "worktrees")

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@forge.local"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Forge Test"], cwd=tmp_path, check=True)
    (tmp_path / "shared.txt").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    # 1. Non-conflicting parallel edits auto-merge cleanly
    def clean_worker(task_description: str, workdir):
        fname = "mod_a.txt" if "A" in task_description else "mod_b.txt"
        (workdir / fname).write_text(task_description, encoding="utf-8")
        return f"Created {fname}"

    clean_res = run_parallel_worktree_tasks(
        [{"id": "t1", "task_description": "Task A"}, {"id": "t2", "task_description": "Task B"}],
        worker_fn=clean_worker,
    )
    assert clean_res["status"] == "merged_cleanly"
    assert (tmp_path / "mod_a.txt").exists() and (tmp_path / "mod_b.txt").exists()

    # 2. Conflicting parallel edits to same line escalate cleanly to user
    def conflict_worker(task_description: str, workdir):
        (workdir / "shared.txt").write_text(f"conflict from {task_description}\n", encoding="utf-8")
        return "Edited shared.txt"

    conflict_res = run_parallel_worktree_tasks(
        [{"id": "c1", "task_description": "Branch 1"}, {"id": "c2", "task_description": "Branch 2"}],
        worker_fn=conflict_worker,
    )
    assert conflict_res["status"] == "conflict_escalation_required"
    assert len(conflict_res["conflicts"]) == 1


def test_mcp_schema_and_namespacing(tmp_path, monkeypatch):
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "github": {
                        "transport": "stdio",
                        "command": "echo",
                        "tools": [{"name": "list_issues", "description": "List repo issues"}],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("forge.tools.mcp_bridge.MCP_CONFIG_FILE", cfg_path)
    schemas = get_mcp_tool_schemas()
    assert schemas[0]["function"]["name"] == "mcp__github__list_issues"
    bad_call = call_mcp_tool("invalid_name", {})
    assert "Invalid MCP tool name" in bad_call["error"]


def test_self_verification_and_headless_stream_json_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.orchestrator.verify.WORKSPACE_ROOT", tmp_path)
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert 1 + 1 == 2\n", encoding="utf-8")

    cmds = detect_verification_commands(tmp_path)
    assert any(c["stage"] == "test" for c in cmds)
    ver = run_self_verification()
    assert ver["all_passed"] is True

    # Test Headless CLI with --output-format stream-json
    runner = CliRunner()
    monkeypatch.setattr(
        "forge.interface.cli.AgentLoop.run_turn",
        lambda self, prompt: "All tests verified green.",
    )
    res = runner.invoke(app, ["-p", "Verify repo", "--output-format", "stream-json"])
    assert res.exit_code == 0
    lines = [json.loads(line) for line in res.stdout.strip().splitlines()]
    assert lines[0]["type"] == "start"
    assert lines[-1]["type"] == "result"
    assert lines[-1]["status"] == "success"


def test_agent_defaults_verify_uv_venv_and_fix_tests_command(tmp_path, monkeypatch):
    from forge.interface.cli import load_custom_slash_command
    from forge.tools.shell_tool import ShellSession, _normalize_windows_command

    # 1. AgentLoop default max_turns=40, explicit override, and Claude-grade system prompt rules
    router = ModelRouter(models=["mock/model"])
    default_agent = AgentLoop(router=router)
    assert default_agent.max_turns == 40
    sys_prompt = default_agent.messages[0]["content"]
    assert "uv init" in sys_prompt
    assert "MultiEdit" in sys_prompt
    assert "uv run" in sys_prompt
    assert "Tester" in sys_prompt
    assert "workspace root" in sys_prompt

    custom_agent = AgentLoop(router=router, max_turns=7)
    assert custom_agent.max_turns == 7

    # 2. VerifyProject detection across Python (uv.lock, .venv, bare pytest), Node, Go, Rust
    proj_uv = tmp_path / "proj_uv"
    proj_uv.mkdir()
    (proj_uv / "pyproject.toml").write_text("[project]\nname='uvproj'\n", encoding="utf-8")
    (proj_uv / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    monkeypatch.setattr("shutil.which", lambda cmd: "/usr/bin/uv" if cmd == "uv" else None)
    uv_cmds = detect_verification_commands(proj_uv)
    assert any(c["stage"] == "test" and c["command"] == "uv run python -m pytest -x -q --tb=short" for c in uv_cmds)

    proj_venv = tmp_path / "proj_venv"
    (proj_venv / ".venv" / "Scripts").mkdir(parents=True)
    (proj_venv / "pyproject.toml").write_text("[project]\nname='venvproj'\n", encoding="utf-8")
    venv_py = proj_venv / ".venv" / "Scripts" / "python.exe"
    venv_py.write_text("", encoding="utf-8")
    monkeypatch.setattr("shutil.which", lambda cmd: None)
    venv_cmds = detect_verification_commands(proj_venv)
    assert any(c["stage"] == "test" and f'"{venv_py}" -m pytest -x -q --tb=short' == c["command"] for c in venv_cmds)

    proj_py = tmp_path / "proj_py"
    (proj_py / "tests").mkdir(parents=True)
    monkeypatch.setattr("shutil.which", lambda cmd: "/usr/bin/pytest" if cmd == "pytest" else None)
    py_cmds = detect_verification_commands(proj_py)
    assert any(c["stage"] == "test" and c["command"] == "python -m pytest -x -q --tb=short" for c in py_cmds)

    # 3. ShellSession Windows paths, persistent venv activation, and non-interactive stdin
    sess = ShellSession(root=proj_venv)
    (proj_venv / ".venv" / "Scripts" / "activate").write_text("", encoding="utf-8")
    act_res = sess.run("source .venv/bin/activate")
    assert act_res["exit_code"] == 0
    assert sess.env["VIRTUAL_ENV"] == str((proj_venv / ".venv").resolve())
    path_val = sess.env.get("PATH") or sess.env.get("Path", "")
    assert str((proj_venv / ".venv" / "Scripts").resolve()) in path_val
    assert sess.run("cd /d .venv")["exit_code"] == 0
    assert "Scripts" in _normalize_windows_command(".venv/Scripts/python.exe -V", proj_venv)

    clean_sess = ShellSession(root=proj_py)
    stdin_res = clean_sess.run('python -c "import sys; print(repr(sys.stdin.read()))"')
    assert stdin_res["exit_code"] == 0
    assert "''" in stdin_res["stdout"]

    # 4. .forge/commands/fix-tests.md renders with $ARGUMENTS
    rendered = load_custom_slash_command("/fix-tests tests/test_forge_core.py")
    assert rendered is not None
    assert "tests/test_forge_core.py" in rendered
    assert "MultiEdit" in rendered
    assert "uv run pytest -v" in rendered
