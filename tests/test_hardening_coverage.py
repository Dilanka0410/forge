import json
import subprocess
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
import pytest

from forge.context.indexer import generate_repo_map
from forge.orchestrator.loop import AgentLoop, _is_tool_result_failure, _normalize_tool_call_key
from forge.orchestrator.router import ModelRouter
from forge.policy.hooks import run_hooks
from forge.sandbox.worktrees import _auto_resolve_non_semantic_conflicts, run_parallel_worktree_tasks
from forge.tools.mcp_bridge import (
    call_mcp_tool,
    get_mcp_tool_schemas,
    load_mcp_config,
    start_forge_mcp_server,
)


def test_circuit_breaker_and_zero_turn_repo_map(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.sandbox.guard.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.orchestrator.verify.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.state.session.SESSION_FILE", tmp_path / ".forge" / "last_session.json")
    monkeypatch.setattr("forge.state.checkpoints.TURN_ARCHIVE_FILE", tmp_path / ".forge" / "turns.json")
    monkeypatch.setattr("forge.state.telemetry.TELEMETRY_FILE", tmp_path / ".forge" / "telemetry.jsonl")
    monkeypatch.setattr("forge.state.telemetry.OTEL_SPANS_FILE", tmp_path / ".forge" / "otel_spans.jsonl")
    monkeypatch.setattr("forge.state.telemetry.TRANSCRIPT_FILE", tmp_path / ".forge" / "transcript.jsonl")

    # 1. Repo map generation + truncation cap
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    (tmp_path / "app.py").write_text(
        "class AuthService:\n    def verify(self):\n        return True\n",
        encoding="utf-8",
    )
    for i in range(40):
        (tmp_path / f"mod_{i}.py").write_text(
            f"def func_{i}_alpha():\n    return {i}\ndef func_{i}_beta():\n    return {i}\n",
            encoding="utf-8",
        )
    repo_map = generate_repo_map(tmp_path, max_chars=400)
    assert "Root manifests: pyproject.toml" in repo_map
    assert len(repo_map) <= 400

    # Helper checks
    assert _normalize_tool_call_key("Read", '{"b": 2, "a": 1}') == _normalize_tool_call_key("Read", '{"a":1,"b":2}')
    assert _is_tool_result_failure('{"exit_code": 1}') is True
    assert _is_tool_result_failure('{"all_passed": false}') is True
    assert _is_tool_result_failure('{"exit_code": 0, "stdout": "ok"}') is False

    # 2. Circuit breaker blocks 3rd identical failing call without calling execute_tool
    exec_calls = []

    def fake_execute_tool(name, args_json, cancel_event=None):
        exec_calls.append((name, args_json))
        return json.dumps({"error": "File not found: missing.py", "error_type": "file_not_found"})

    monkeypatch.setattr("forge.orchestrator.loop.execute_tool", fake_execute_tool)

    seen_initial_user_msgs = []
    cassette = [
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="",
                tool_calls=[SimpleNamespace(id="1", function=SimpleNamespace(name="Read", arguments='{"path": "missing.py"}'))],
                model_dump=lambda: {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "Read", "arguments": '{"path": "missing.py"}'}}]},
            ))],
            usage=SimpleNamespace(total_tokens=10),
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="",
                tool_calls=[SimpleNamespace(id="2", function=SimpleNamespace(name="Read", arguments='{"path":"missing.py"}'))],
                model_dump=lambda: {"role": "assistant", "content": "", "tool_calls": [{"id": "2", "type": "function", "function": {"name": "Read", "arguments": '{"path":"missing.py"}'}}]},
            ))],
            usage=SimpleNamespace(total_tokens=10),
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="",
                tool_calls=[SimpleNamespace(id="3", function=SimpleNamespace(name="Read", arguments='{"path": "missing.py"}'))],
                model_dump=lambda: {"role": "assistant", "content": "", "tool_calls": [{"id": "3", "type": "function", "function": {"name": "Read", "arguments": '{"path": "missing.py"}'}}]},
            ))],
            usage=SimpleNamespace(total_tokens=10),
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Switched strategy after circuit breaker.", tool_calls=None, model_dump=lambda: {"role": "assistant", "content": "Switched strategy after circuit breaker."}))],
            usage=SimpleNamespace(total_tokens=10),
        ),
    ]

    router = ModelRouter(models=["mock/m"])

    def fake_chat(msgs, tools=None, **kw):
        if not seen_initial_user_msgs:
            seen_initial_user_msgs.append(msgs[1]["content"])
        return cassette.pop(0)

    monkeypatch.setattr(router, "chat", fake_chat)
    loop = AgentLoop(router=router, max_turns=6, auto_verify=False)
    reply = loop.run_turn("Inspect missing.py")
    assert "Switched strategy" in reply
    assert "## Repository Map" in seen_initial_user_msgs[0]
    assert len(exec_calls) == 2
    tool_msgs = [m["content"] for m in loop.messages if m.get("role") == "tool"]
    assert any("circuit_breaker" in c and "uv add" in c for c in tool_msgs)


def test_mcp_bridge_transports_errors_and_server_tools(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.sandbox.guard.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.orchestrator.verify.WORKSPACE_ROOT", tmp_path)
    cfg_path = tmp_path / ".forge" / "mcp.json"
    monkeypatch.setattr("forge.tools.mcp_bridge.MCP_CONFIG_FILE", cfg_path)

    # Missing & malformed config
    assert load_mcp_config() == {}
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text("{bad json", encoding="utf-8")
    assert load_mcp_config() == {}

    cfg_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "local_stdio": {"transport": "stdio", "command": "echo", "tools": ["ping"]},
                    "remote_http": {"transport": "http", "url": "https://example.com/mcp", "tools": [{"name": "fetch"}]},
                    "broken_srv": {"transport": "stdio", "command": "bad_cmd"},
                }
            }
        ),
        encoding="utf-8",
    )
    schemas = get_mcp_tool_schemas()
    names = {s["function"]["name"] for s in schemas}
    assert {"mcp__local_stdio__ping", "mcp__remote_http__fetch"} == names

    # Mock MCP SDK clients cleanly for offline transport coverage
    class FakeSession:
        def __init__(self, r, w):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def initialize(self):
            pass

        async def call_tool(self, name, arguments):
            return SimpleNamespace(content=[SimpleNamespace(text=f"ok:{name}:sk-1234567890abcdefghijklmno")])

    @asynccontextmanager
    async def fake_stdio(params):
        yield ("r", "w")

    @asynccontextmanager
    async def fake_http(url, headers=None):
        yield ("r", "w", None)

    monkeypatch.setattr("mcp.ClientSession", FakeSession)
    monkeypatch.setattr("mcp.client.stdio.stdio_client", fake_stdio)
    monkeypatch.setattr("mcp.client.streamable_http.streamablehttp_client", fake_http)

    res_stdio = call_mcp_tool("mcp__local_stdio__ping", {"x": 1})
    assert res_stdio["untrusted"] is True
    assert "[REDACTED_SECRET]" in res_stdio["content"][0]

    res_http = call_mcp_tool("mcp__remote_http__fetch", {})
    assert res_http["server"] == "remote_http"
    assert "ok:fetch" in res_http["content"][0]

    @asynccontextmanager
    async def failing_stdio(params):
        raise RuntimeError("transport down")
        yield ("r", "w")

    monkeypatch.setattr("mcp.client.stdio.stdio_client", failing_stdio)
    err_res = call_mcp_tool("mcp__broken_srv__op", {})
    assert err_res["error_type"] == "mcp_error"

    # Cover remaining FastMCP server tools (forge_write, forge_edit, forge_verify)
    registered = {}

    class FakeFastMCP:
        def __init__(self, name):
            self.name = name

        def tool(self):
            def dec(fn):
                registered[fn.__name__] = fn
                return fn
            return dec

        def run(self, transport="stdio"):
            self.transport = transport

    monkeypatch.setattr("mcp.server.fastmcp.FastMCP", FakeFastMCP)
    start_forge_mcp_server()
    assert json.loads(registered["forge_write"]("demo.txt", "abc"))["status"] == "ok"
    assert json.loads(registered["forge_edit"]("demo.txt", "abc", "xyz"))["status"] == "ok"
    assert "status" in json.loads(registered["forge_verify"]())


def test_hooks_settings_matchers_exit2_and_errors(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".forge").mkdir(parents=True)

    # Invalid event returns True immediately
    assert run_hooks("NotARealEvent", {}) == (True, "")

    # Malformed hooks.json is ignored; settings.json hooks section is loaded
    (tmp_path / ".forge" / "hooks.json").write_text("{badjson", encoding="utf-8")
    (tmp_path / ".forge" / "settings.json").write_text(
        json.dumps(
            {
                "hooks": {
                    "PreToolUse": [
                        {"tool": "OtherTool", "command": "echo skip"},
                        {"tool": "Write", "command": ""},
                        {
                            "tool": "Write",
                            "command": f'"{sys.executable}" -c "import sys; sys.stdout.write(\'blocked stdout\'); sys.exit(2)"',
                        },
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    ok, msg = run_hooks("PreToolUse", {"tool_name": "Write", "arguments": {"path": "a.py"}})
    assert ok is False
    assert "blocked stdout" in msg

    # Exit code 2 with empty stdout/stderr uses default fallback message
    (tmp_path / ".forge" / "settings.json").write_text(
        json.dumps({"hooks": {"PreToolUse": [{"tool": "*", "command": f'"{sys.executable}" -c "import sys; sys.exit(2)"'}]}}),
        encoding="utf-8",
    )
    ok2, msg2 = run_hooks("PreToolUse", {"tool_name": "Write", "arguments": {}})
    assert ok2 is False
    assert "Blocked by PreToolUse hook" in msg2

    # Timeout & generic execution error branches
    monkeypatch.setattr(
        "forge.policy.hooks.subprocess.run",
        lambda *a, **kw: (_ for _ in ()).throw(subprocess.TimeoutExpired("cmd", 15)),
    )
    ok_to, msg_to = run_hooks("PreToolUse", {"tool_name": "Write"})
    assert ok_to is False and "timed out" in msg_to

    monkeypatch.setattr(
        "forge.policy.hooks.subprocess.run",
        lambda *a, **kw: (_ for _ in ()).throw(OSError("spawn failed")),
    )
    ok_err, msg_err = run_hooks("PreToolUse", {"tool_name": "Write"})
    assert ok_err is False and "Hook execution error" in msg_err


def test_worktrees_error_and_conflict_resolution_branches(tmp_path, monkeypatch):
    monkeypatch.setattr("forge.sandbox.worktrees.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.sandbox.worktrees.WORKTREE_BASE", tmp_path / ".forge" / "worktrees")

    # 1. Missing .git returns error cleanly
    no_git = run_parallel_worktree_tasks([{"id": "1", "task_description": "noop"}], worker_fn=lambda **kw: "ok")
    assert "Git repository not initialized" in no_git["error"]

    # 2. Init real git repo and cover _auto_resolve_non_semantic_conflicts branches
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@forge.local"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=tmp_path, check=True)
    (tmp_path / "base.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    # No conflicted files -> (False, [])
    assert _auto_resolve_non_semantic_conflicts(tmp_path) == (False, [])

    # One-sided additive conflict + missing file + malformed + syntax error via monkeypatched _git
    (tmp_path / "additive.py").write_text(
        "<<<<<<< HEAD\n=======\na = 2\n>>>>>>> br\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "forge.sandbox.worktrees._git",
        lambda args, cwd=None: SimpleNamespace(
            returncode=0,
            stdout="additive.py\n" if args[:2] == ["diff", "--name-only"] else "",
            stderr="",
        ),
    )
    ok_add, unres_add = _auto_resolve_non_semantic_conflicts(tmp_path)
    assert ok_add is True and unres_add == []
    assert (tmp_path / "additive.py").read_text(encoding="utf-8") == "a = 2\n"

    # SyntaxError in resolved .py and missing file should be marked unresolved
    (tmp_path / "bad_syntax.py").write_text(
        "<<<<<<< HEAD\ndef broken(:\n=======\n>>>>>>> br\n",
        encoding="utf-8",
    )
    (tmp_path / "malformed.py").write_text("<<<<<<< HEAD\nno marker\n", encoding="utf-8")
    monkeypatch.setattr(
        "forge.sandbox.worktrees._git",
        lambda args, cwd=None: SimpleNamespace(
            returncode=0,
            stdout="ghost.py\nbad_syntax.py\nmalformed.py\n" if args[:2] == ["diff", "--name-only"] else "",
            stderr="",
        ),
    )
    ok_bad, unres_bad = _auto_resolve_non_semantic_conflicts(tmp_path)
    assert ok_bad is False
    assert unres_bad == ["ghost.py", "bad_syntax.py", "malformed.py"]


def test_registry_loader_search_and_loop_edge_branches(tmp_path, monkeypatch):
    import threading
    from forge.context.loader import (
        _fast_provider_token_count,
        compact_messages,
        expand_at_mentions,
        load_forge_context,
    )
    from forge.policy.permissions import PermissionMode
    from forge.tools.registry import execute_tool, permission_engine, validate_tool_args
    from forge.tools.search_tools import glob_files, grep_search

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.sandbox.guard.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.context.loader.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.tools.shell_tool.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.tools.shell_tool._CURRENT_CWD", tmp_path)
    monkeypatch.setattr("forge.orchestrator.verify.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.state.session.SESSION_FILE", tmp_path / ".forge" / "last_session.json")
    monkeypatch.setattr("forge.state.checkpoints.TURN_ARCHIVE_FILE", tmp_path / ".forge" / "turns.json")
    monkeypatch.setattr("forge.state.telemetry.TELEMETRY_FILE", tmp_path / ".forge" / "telemetry.jsonl")
    monkeypatch.setattr("forge.state.telemetry.OTEL_SPANS_FILE", tmp_path / ".forge" / "otel_spans.jsonl")
    monkeypatch.setattr("forge.state.telemetry.TRANSCRIPT_FILE", tmp_path / ".forge" / "transcript.jsonl")

    # 1. Registry edge branches: cancelled, non-dict JSON, permission denied, hook blocked, MCP call, Bash dispatch, exception
    ev = threading.Event()
    ev.set()
    assert json.loads(execute_tool("Read", "{}", cancel_event=ev))["error_type"] == "interrupted"
    assert json.loads(execute_tool("Read", "[1, 2]"))["error_type"] == "validation_error"

    permission_engine.set_mode(PermissionMode.PLAN)
    assert json.loads(execute_tool("Write", '{"path": "x.py", "content": "1"}'))["error_type"] == "permission_denied"
    permission_engine.set_mode(PermissionMode.ACCEPT_EDITS)

    monkeypatch.setattr(permission_engine, "headless", False)
    monkeypatch.setattr("builtins.input", lambda *a: "y")
    assert "Echoed" in execute_tool("Bash", '{"command": "echo Echoed"}')
    assert json.loads(execute_tool("mcp__missing__tool", "{}"))["error_type"] == "not_found"

    monkeypatch.setattr("forge.tools.registry.get_mcp_tool_schemas", lambda: [{"function": {"name": "mcp__srv__op", "parameters": {"type": "object", "required": ["x"]}}}])
    assert "Schema validation error" in (validate_tool_args("mcp__srv__op", {}) or "")

    (tmp_path / ".forge").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".forge" / "hooks.json").write_text(
        json.dumps({"PreToolUse": [{"tool": "Recall", "command": f'"{sys.executable}" -c "import sys; sys.exit(2)"'}]}),
        encoding="utf-8",
    )
    assert json.loads(execute_tool("Recall", "{}"))["error_type"] == "hook_blocked"
    (tmp_path / ".forge" / "hooks.json").unlink()

    # 2. Loader edge branches: _fast_provider_token_count, >8000 truncation, compact short list, ignored subdir FORGE.md
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "FORGE.md").write_text("ignored git rule", encoding="utf-8")
    assert "ignored git rule" not in load_forge_context(tmp_path)
    (tmp_path / "big.txt").write_text("A" * 9000, encoding="utf-8")
    assert "...[truncated]..." in expand_at_mentions("Check @big.txt", tmp_path)
    toks = _fast_provider_token_count(
        [{"role": "assistant", "content": "hello world", "tool_calls": [{"id": "1"}]}]
    )
    assert toks > 10
    short_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    assert compact_messages(short_msgs, ModelRouter(models=["mock/m"])) == short_msgs

    # 3. Search tools truncation (>200 glob files, >100 python grep lines, rg invalid regex)
    many = tmp_path / "many"
    many.mkdir()
    for idx in range(105):
        (many / f"f_{idx}.txt").write_text("needle_line\n", encoding="utf-8")
    monkeypatch.setattr("shutil.which", lambda _: None)
    assert grep_search("needle_line", path="many")["truncated"] is True
    assert glob_files("*.txt", path="many")["count"] == 105
    monkeypatch.setattr("shutil.which", lambda cmd: "rg" if cmd == "rg" else None)
    monkeypatch.setattr(
        "forge.tools.search_tools.subprocess.run",
        lambda *a, **kw: SimpleNamespace(returncode=2, stdout="", stderr="bad regex"),
    )
    assert grep_search("(", path="many")["error_type"] == "invalid_regex"

    # 4. Auto-verify retry branch in AgentLoop + stream_json
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    cassette = [
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="",
                tool_calls=[SimpleNamespace(id="1", function=SimpleNamespace(name="Read", arguments='{"path": "app.py"}'))],
                model_dump=lambda: {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "Read", "arguments": '{"path": "app.py"}'}}]},
            ))],
            usage=SimpleNamespace(total_tokens=10),
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="",
                tool_calls=[SimpleNamespace(id="2", function=SimpleNamespace(name="Edit", arguments='{"path": "app.py", "old_string": "x = 1", "new_string": "x = 2"}'))],
                model_dump=lambda: {"role": "assistant", "content": "", "tool_calls": [{"id": "2", "type": "function", "function": {"name": "Edit", "arguments": '{"path": "app.py", "old_string": "x = 1", "new_string": "x = 2"}'}}]},
            ))],
            usage=SimpleNamespace(total_tokens=10),
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="First attempt", tool_calls=None, model_dump=lambda: {"role": "assistant", "content": "First attempt"}))],
            usage=SimpleNamespace(total_tokens=10),
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Fixed after auto-verify retry.", tool_calls=None, model_dump=lambda: {"role": "assistant", "content": "Fixed after auto-verify retry."}))],
            usage=SimpleNamespace(total_tokens=10),
        ),
    ]
    ver_calls = [0]

    def fake_verify():
        ver_calls[0] += 1
        return {"status": "failed" if ver_calls[0] == 1 else "green", "all_passed": ver_calls[0] > 1, "results": [{"command": "pytest", "exit_code": 0 if ver_calls[0] > 1 else 1, "output": "ok"}], "diff_stat": "1 file"}

    monkeypatch.setattr("forge.orchestrator.loop.run_self_verification", fake_verify)
    router = ModelRouter(models=["mock/m"])
    monkeypatch.setattr(router, "chat", lambda msgs, tools=None, **kw: cassette.pop(0))
    loop = AgentLoop(router=router, max_turns=6, auto_verify=True, stream_json=True)
    out_reply = loop.run_turn("Update app.py")
    assert "Fixed after auto-verify retry." in out_reply
    loop.cancel_active_turn()

    # 5. File checkpoint fallback restore for an existing file
    from forge.state.checkpoints import rewind_last, snapshot_file

    monkeypatch.setattr("forge.state.checkpoints.CHECKPOINT_FILE", tmp_path / ".forge" / "cp_only.json")
    monkeypatch.setattr("forge.state.checkpoints.TURN_ARCHIVE_FILE", tmp_path / ".forge" / "no_turns.json")
    target_cp = tmp_path / "restore_me.txt"
    target_cp.write_text("before\n", encoding="utf-8")
    snapshot_file(target_cp)
    target_cp.write_text("after\n", encoding="utf-8")
    msg_cp, _ = rewind_last()
    assert "Restored 'restore_me.txt'" in msg_cp
    assert target_cp.read_text(encoding="utf-8") == "before\n"

    permission_engine.set_mode(PermissionMode.ASK)
