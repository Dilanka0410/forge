import json
import subprocess
from types import SimpleNamespace
from typer.testing import CliRunner

from forge.interface.cli import app, handle_slash_command, load_custom_slash_command
from forge.orchestrator.router import ModelRouter, BudgetExceededError
from forge.orchestrator.loop import AgentLoop, EscInterruptMonitor
from forge.orchestrator.subagents import (
    crew_read,
    crew_glob,
    crew_grep,
    crew_write,
    crew_edit,
    crew_bash,
    run_subagent,
    run_parallel_subagents,
)
from forge.orchestrator.verify import detect_verification_commands, git_safe_commit
from forge.policy.permissions import PermissionEngine, PermissionMode
from forge.policy.plan_mode import submit_plan
from forge.tools.web_and_todo_tools import web_fetch
from forge.tools.search_tools import grep_search
from forge.tools.mcp_bridge import call_mcp_tool, start_forge_mcp_server
from forge.tools.registry import execute_tool
from forge.context.indexer import IncrementalCodeIndex
from forge.state.checkpoints import snapshot_file, rewind_last


def test_cli_slash_commands_and_modes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.context.loader.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.orchestrator.verify.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.state.checkpoints.CHECKPOINT_FILE", tmp_path / ".forge" / "cp.json")
    monkeypatch.setattr("forge.state.checkpoints.TURN_ARCHIVE_FILE", tmp_path / ".forge" / "turns.json")
    monkeypatch.setattr("forge.state.session.SESSION_FILE", tmp_path / ".forge" / "session.json")
    monkeypatch.delenv("FORGE_ALLOW_HOST_BYPASS", raising=False)
    monkeypatch.setattr("forge.policy.permissions.is_inside_container", lambda: False)

    router = ModelRouter(models=["mock/m"])
    monkeypatch.setattr(
        router,
        "chat",
        lambda msgs, tools=None, preferred_model=None: SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Compacted summary", tool_calls=None))],
            usage=SimpleNamespace(total_tokens=10),
        ),
    )
    agent = AgentLoop(router=router)
    agent.messages.extend([{"role": "user", "content": f"msg {i}"} for i in range(8)])

    assert handle_slash_command("/cost", router, agent) is True
    assert handle_slash_command("/compact", router, agent) is True
    assert handle_slash_command("/remember Use strict types", router, agent) is True
    assert handle_slash_command("/remember", router, agent) is True
    assert handle_slash_command("/verify", router, agent) is True
    assert handle_slash_command("/mcp", router, agent) is True
    assert handle_slash_command("/mode plan", router, agent) is True
    assert handle_slash_command("/mode bypass", router, agent) is True
    assert handle_slash_command("/mode invalid", router, agent) is True
    assert handle_slash_command("/mode ask", router, agent) is True
    assert handle_slash_command("/rewind", router, agent) is True
    assert handle_slash_command("/unknown", router, agent) is False

    cmd_dir = tmp_path / ".forge" / "commands"
    cmd_dir.mkdir(parents=True)
    (cmd_dir / "fix.md").write_text("Fix bug in $ARGUMENTS carefully.", encoding="utf-8")
    assert load_custom_slash_command("/fix auth.py") == "Fix bug in auth.py carefully."
    assert load_custom_slash_command("/missing arg") is None


def test_cli_runner_interactive_and_error_exit_codes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.state.session.SESSION_FILE", tmp_path / ".forge" / "last_session.json")
    runner = CliRunner()

    # 1. Missing prompt in headless mode -> exit code 2
    assert runner.invoke(app, ["-p"]).exit_code == 2

    # 2. BudgetExceededError in headless mode -> exit code 3
    monkeypatch.setattr(
        "forge.interface.cli.AgentLoop.run_turn",
        lambda self, p: (_ for _ in ()).throw(BudgetExceededError("Cap hit")),
    )
    assert runner.invoke(app, ["-p", "do work", "--output-format", "stream-json"]).exit_code == 3

    # 3. PermissionError -> exit code 4; Generic Exception -> exit code 1
    monkeypatch.setattr(
        "forge.interface.cli.AgentLoop.run_turn",
        lambda self, p: (_ for _ in ()).throw(PermissionError("Denied")),
    )
    assert runner.invoke(app, ["-p", "do work", "--output-format", "stream-json"]).exit_code == 4

    monkeypatch.setattr(
        "forge.interface.cli.AgentLoop.run_turn",
        lambda self, p: (_ for _ in ()).throw(RuntimeError("Boom")),
    )
    assert runner.invoke(app, ["-p", "do work", "--output-format", "stream-json"]).exit_code == 1

    # 4. --mcp-server flag
    called_mcp = []
    monkeypatch.setattr("forge.interface.cli.start_forge_mcp_server", lambda: called_mcp.append(True))
    assert runner.invoke(app, ["--mcp-server"]).exit_code == 0
    assert called_mcp == [True]

    # 5. Interactive REPL session with --resume & custom slash command
    (tmp_path / ".forge" / "commands").mkdir(parents=True)
    (tmp_path / ".forge" / "commands" / "ping.md").write_text("Ping $ARGUMENTS", encoding="utf-8")
    (tmp_path / ".forge" / "last_session.json").write_text(
        json.dumps({"messages": [{"role": "system", "content": "s"}], "total_cost_usd": 0.01, "total_tokens": 50}),
        encoding="utf-8",
    )
    monkeypatch.setattr("forge.interface.cli.AgentLoop.run_turn", lambda self, p: f"Reply:{p}")
    res_repl = runner.invoke(app, ["--resume"], input="/ping server1\n/cost\nexit\n")
    assert res_repl.exit_code == 0
    assert "Reply:Ping server1" in res_repl.stdout


def test_plan_mode_edit_and_reject_and_interactive_permissions(tmp_path, monkeypatch):
    monkeypatch.setattr("forge.policy.plan_mode.PLAN_FILE", tmp_path / "plan.md")
    monkeypatch.setattr("forge.tools.web_and_todo_tools.TODO_FILE", tmp_path / "todos.json")
    engine = PermissionEngine(mode=PermissionMode.PLAN)

    monkeypatch.setattr("builtins.input", lambda *args: "r")
    assert submit_plan("Test", ["Step 1"], permission_engine=engine)["status"] == "rejected"

    inputs = iter(["e", "Custom Step 1; Custom Step 2"])
    monkeypatch.setattr("builtins.input", lambda *args: next(inputs))
    ed = submit_plan("Test", ["Step 1"], permission_engine=engine)
    assert ed["status"] == "approved"
    assert ed["approved_steps"] == ["Custom Step 1", "Custom Step 2"]

    ask_engine = PermissionEngine(mode=PermissionMode.ASK)
    monkeypatch.setattr("builtins.input", lambda *args: "y")
    assert ask_engine.check("Write", {"path": "x.py"})[0] is True

    monkeypatch.setattr("builtins.input", lambda *args: "a")
    assert ask_engine.check("Edit", {"path": "x.py"})[0] is True
    assert "Edit" in ask_engine.always_allowed_tools

    monkeypatch.setattr("builtins.input", lambda *args: "n")
    assert ask_engine.check("Bash", {"command": "python -V"})[0] is False


def test_subagents_crew_tools_and_parallel_execution(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.sandbox.guard.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.tools.shell_tool.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.tools.shell_tool._CURRENT_CWD", tmp_path)
    monkeypatch.setattr("forge.orchestrator.subagents.AGENTS_DIR", tmp_path / ".forge" / "agents")

    assert json.loads(crew_write.func("demo.py", "val = 1\n"))["status"] == "ok"
    assert "val = 1" in json.loads(crew_read.func("demo.py"))["content"]
    assert json.loads(crew_edit.func("demo.py", "val = 1", "val = 2"))["status"] == "ok"
    assert json.loads(crew_glob.func("*.py"))["count"] == 1
    assert json.loads(crew_grep.func("val"))["count"] >= 1
    assert json.loads(crew_bash.func("echo ok"))["exit_code"] == 0

    monkeypatch.setattr("forge.orchestrator.subagents.Crew.kickoff", lambda self: "Mocked CrewAI report")
    res = run_parallel_subagents(
        [
            {"role_type": "explorer", "task_description": "Find files"},
            {"role_type": "security_auditor", "task_description": "Audit files"},
        ]
    )
    assert res["count"] == 2
    assert res["reports"][0]["report"] == "Mocked CrewAI report"

    # Error handling branch when Crew kickoff fails
    monkeypatch.setattr(
        "forge.orchestrator.subagents.Crew.kickoff",
        lambda self: (_ for _ in ()).throw(RuntimeError("Provider down")),
    )
    err_res = run_subagent("reviewer", "Check code", workdir=tmp_path)
    assert "Subagent 'reviewer' failed" in err_res["error"]


def test_web_fetch_python_grep_and_ts_indexer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.sandbox.guard.WORKSPACE_ROOT", tmp_path)

    class FakeResp:
        url = "https://docs.python.org/3/"
        status_code = 200
        text = "<html><script>bad()</script><body><h1>Python Docs</h1> key=sk-1234567890abcdefghijklmno</body></html>"

        def raise_for_status(self):
            pass

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, url, headers=None):
            return FakeResp()

    monkeypatch.setattr("httpx.Client", FakeClient)
    fetched = web_fetch("https://docs.python.org/3/")
    assert "Python Docs" in fetched["content"]
    assert "sk-123456" not in fetched["content"]

    monkeypatch.setattr("shutil.which", lambda _: None)
    (tmp_path / "app.ts").write_text("export function loginUser(id: string) { return id; }\n", encoding="utf-8")
    g_res = grep_search("loginUser")
    assert g_res["engine"] == "python"
    assert g_res["count"] == 1
    assert "Invalid regex" in grep_search("[unclosed")["error"]

    idx = IncrementalCodeIndex(root=tmp_path)
    q = idx.query_symbol("loginUser")
    assert len(q["definitions"]) == 1
    (tmp_path / "app.ts").unlink()
    assert idx.update_incremental() >= 1


def test_verify_multi_language_git_commit_and_mcp_server(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.sandbox.guard.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.orchestrator.verify.WORKSPACE_ROOT", tmp_path)

    (tmp_path / "package.json").write_text(
        json.dumps({"scripts": {"lint": "eslint .", "typecheck": "tsc", "build": "vite build", "test": "vitest"}}),
        encoding="utf-8",
    )
    (tmp_path / "go.mod").write_text("module example.com/demo\n", encoding="utf-8")
    cmds = detect_verification_commands(tmp_path)
    stages = {c["stage"] for c in cmds}
    assert {"lint", "typecheck", "build", "test"}.issubset(stages)

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "dev@forge.local"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Forge Dev"], cwd=tmp_path, check=True)
    (tmp_path / "file.txt").write_text("hello\n", encoding="utf-8")
    commit_res = git_safe_commit("feat: initial commit", branch_name="feat/init")
    assert commit_res["status"] == "committed"

    registered_tools = {}

    class FakeFastMCP:
        def __init__(self, name):
            self.name = name

        def tool(self):
            def decorator(fn):
                registered_tools[fn.__name__] = fn
                return fn
            return decorator

        def run(self, transport="stdio"):
            self.ran = transport

    monkeypatch.setattr("mcp.server.fastmcp.FastMCP", FakeFastMCP)
    start_forge_mcp_server()
    assert "forge_read" in registered_tools
    assert "hello" in registered_tools["forge_read"]("file.txt")
    assert "file.txt" in registered_tools["forge_glob"]("*.txt")
    assert "hello" in registered_tools["forge_grep"]("hello")
    assert "definitions" in registered_tools["forge_code_search"]("foo")


def test_registry_mcp_call_and_fallback_rewind(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("builtins.input", lambda *args: "y")
    monkeypatch.setattr("forge.state.checkpoints.CHECKPOINT_FILE", tmp_path / ".forge" / "cp.json")
    monkeypatch.setattr("forge.state.checkpoints.TURN_ARCHIVE_FILE", tmp_path / ".forge" / "turns.json")

    assert "Unknown tool" in execute_tool("NonExistentTool", "{}")
    assert "Invalid JSON" in execute_tool("Read", "{bad_json")

    # MCP missing server branch
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text('{"mcpServers": {}}', encoding="utf-8")
    monkeypatch.setattr("forge.tools.mcp_bridge.MCP_CONFIG_FILE", cfg_path)
    assert "not configured" in call_mcp_tool("mcp__unknown__tool", {})["error"]

    # File-only fallback rewind (when no turn snapshots exist)
    demo = tmp_path / "solo.txt"
    snapshot_file(demo)
    demo.write_text("created", encoding="utf-8")
    msg, restored_msgs = rewind_last()
    assert "Deleted newly created file" in msg
    assert restored_msgs is None
    assert not demo.exists()

    esc = EscInterruptMonitor()
    esc.interrupted.set()
    monkeypatch.setattr("forge.orchestrator.loop.EscInterruptMonitor", lambda: esc)
    router = ModelRouter(models=["mock/m"])
    loop = AgentLoop(router=router, max_turns=1)
    assert "Interrupted" in loop.run_turn("test")
