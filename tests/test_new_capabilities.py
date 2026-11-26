import io
import json
import subprocess
import threading
import time
from types import SimpleNamespace
import pytest
from starlette.testclient import TestClient

from forge.context.indexer import IncrementalCodeIndex
from forge.context.loader import PromptCacheTracker, _find_safe_split_index, load_forge_context
from forge.context.skills import format_skills_index_prompt, list_skill_frontmatters, load_skill
from forge.interface.dashboard import create_dashboard_app
from forge.interface.jsonrpc import JsonRpcServer
from forge.interface.tui import StreamingTUI
from forge.orchestrator.loop import AgentLoop
from forge.orchestrator.router import ModelRouter
from forge.orchestrator.subagents import _build_workdir_tool_registry
from forge.policy.permissions import PermissionMode
from forge.sandbox.worktrees import run_parallel_worktree_tasks
from forge.state.checkpoints import record_turn_checkpoint, rewind_last
from forge.state.session import load_last_session, save_session
from forge.state.telemetry import append_transcript, replay_transcript, trace_span
from forge.tools.registry import execute_tool
from forge.tools.shell_tool import run_shell


def test_lazy_skills_frontmatter_and_on_demand_load(tmp_path, monkeypatch):
    skill_dir = tmp_path / ".forge" / "skills" / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: Short frontmatter summary\n---\nSECRET_FULL_BODY_STEP_1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("forge.context.skills.WORKSPACE_ROOT", tmp_path)

    fms = list_skill_frontmatters(tmp_path)
    assert any(s["name"] == "demo-skill" for s in fms)

    prompt_idx = format_skills_index_prompt(tmp_path)
    assert "demo-skill" in prompt_idx
    assert "SECRET_FULL_BODY_STEP_1" not in prompt_idx

    loaded = load_skill("demo-skill", tmp_path)
    assert "SECRET_FULL_BODY_STEP_1" in loaded["instructions"]
    assert "error" in load_skill("nonexistent-skill", tmp_path)


def test_nested_forge_md_hierarchy(tmp_path):
    (tmp_path / "FORGE.md").write_text("root rule", encoding="utf-8")
    sub = tmp_path / "services" / "auth"
    sub.mkdir(parents=True)
    (sub / "FORGE.md").write_text("auth sub rule", encoding="utf-8")

    ctx = load_forge_context(tmp_path)
    assert "root rule" in ctx
    assert "auth sub rule" in ctx


def test_prompt_cache_hit_rate_and_safe_compaction_split():
    tracker = PromptCacheTracker()
    sys_msg = {"role": "system", "content": "Static system prompt " * 200}
    msgs = [sys_msg, {"role": "user", "content": "Turn 1"}]
    for i in range(5):
        tracker.record_request(msgs + [{"role": "user", "content": f"Step {i}"}])
    assert tracker.cache_hit_rate >= 0.60

    # Ensure _find_safe_split_index never orphans tool responses from assistant tool_calls
    convo = [
        sys_msg,
        {"role": "user", "content": "goal"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
        {"role": "tool", "tool_call_id": "1", "content": "res1"},
        {"role": "tool", "tool_call_id": "2", "content": "res2"},
        {"role": "assistant", "content": "done"},
    ]
    split = _find_safe_split_index(convo, desired_tail=2)
    assert convo[split]["role"] != "tool"


def test_100k_loc_code_index_performance_and_embeddings(tmp_path):
    # Generate 100k LOC across 200 Python files (500 lines each)
    src_dir = tmp_path / "big_repo"
    src_dir.mkdir()
    padding = "\n".join(f"x_{i} = {i}" for i in range(495))
    for idx in range(200):
        (src_dir / f"mod_{idx}.py").write_text(
            f"class Service{idx}:\n    def handle_request_{idx}(self):\n        return {idx}\n{padding}\n",
            encoding="utf-8",
        )
    (src_dir / "target.py").write_text(
        "class JwtAuthManager:\n    def verify_jwt_token(self):\n        return True\n",
        encoding="utf-8",
    )

    indexer = IncrementalCodeIndex(root=tmp_path)
    # Initial cold build
    indexer.update_incremental()
    # Warm incremental query MUST be < 300ms on 100k LOC
    res = indexer.query_symbol("JwtAuthManager")
    assert res["query_time_ms"] < 300.0
    assert any("JwtAuthManager" in d for d in res["definitions"])
    assert len(res["semantic_matches"]) >= 1

    # Modify 1 file and verify fast incremental update (< 300ms)
    (src_dir / "target.py").write_text(
        "class JwtAuthManager:\n    def verify_jwt_token_v2(self):\n        return True\n",
        encoding="utf-8",
    )
    res2 = indexer.query_symbol("verify_jwt_token_v2")
    assert res2["query_time_ms"] < 300.0
    assert any("verify_jwt_token_v2" in d for d in res2["definitions"])


def test_schema_validation_and_dispatch_overhead_under_50ms(tmp_path, monkeypatch):
    monkeypatch.setattr("forge.sandbox.guard.WORKSPACE_ROOT", tmp_path)
    bad = json.loads(execute_tool("Read", '{"start_line": "not-an-int"}'))
    assert bad["error_type"] == "schema_validation_error"

    (tmp_path / "hello.txt").write_text("hi\n", encoding="utf-8")
    latencies = []
    for _ in range(20):
        out = json.loads(execute_tool("Read", '{"path": "hello.txt"}'))
        latencies.append(out["_dispatch_overhead_ms"])
    latencies.sort()
    p95 = latencies[int(len(latencies) * 0.95) - 1]
    assert p95 <= 50.0


def test_shell_cooperative_esc_cancellation(tmp_path, monkeypatch):
    monkeypatch.setattr("forge.tools.shell_tool.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.tools.shell_tool._CURRENT_CWD", tmp_path)
    cancel = threading.Event()
    timer = threading.Timer(0.15, cancel.set)
    timer.start()
    res = run_shell('python -c "import time; time.sleep(5)"', timeout=10, cancel_event=cancel)
    timer.cancel()
    assert res["error_type"] == "interrupted"


def test_worktree_additive_conflict_auto_resolve_and_workdir_tools(tmp_path, monkeypatch):
    monkeypatch.setattr("forge.sandbox.worktrees.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.sandbox.worktrees.WORKTREE_BASE", tmp_path / ".forge" / "worktrees")

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@forge.local"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Forge Test"], cwd=tmp_path, check=True)
    (tmp_path / "app.py").write_text("def a():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    # Test isolated workdir tool registry
    tools = _build_workdir_tool_registry(tmp_path)
    assert "def a" in json.loads(tools["Read"].func("app.py"))["content"]

    # Test resolver callback resolving a conflict cleanly
    def worker(task_description: str, workdir):
        (workdir / "app.py").write_text(f"def a():\n    return '{task_description}'\n", encoding="utf-8")
        return "ok"

    res = run_parallel_worktree_tasks(
        [{"id": "w1", "task_description": "one"}, {"id": "w2", "task_description": "two"}],
        worker_fn=worker,
        conflict_resolver=lambda rel, raw: "def a():\n    return 'merged'\n",
    )
    assert res["status"] == "merged_cleanly"
    assert "merged" in (tmp_path / "app.py").read_text(encoding="utf-8")


def test_jsonrpc_tui_dashboard_and_otel_replay(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.state.session.SESSION_FILE", tmp_path / ".forge" / "last_session.json")
    monkeypatch.setattr("forge.state.telemetry.TELEMETRY_FILE", tmp_path / ".forge" / "telemetry.jsonl")
    monkeypatch.setattr("forge.state.telemetry.OTEL_SPANS_FILE", tmp_path / ".forge" / "otel_spans.jsonl")
    monkeypatch.setattr("forge.state.telemetry.TRANSCRIPT_FILE", tmp_path / ".forge" / "transcript.jsonl")
    monkeypatch.setattr("forge.interface.dashboard.TELEMETRY_FILE", tmp_path / ".forge" / "telemetry.jsonl")
    monkeypatch.setattr("forge.interface.dashboard.OTEL_SPANS_FILE", tmp_path / ".forge" / "otel_spans.jsonl")
    monkeypatch.setattr("forge.state.checkpoints.CHECKPOINT_FILE", tmp_path / ".forge" / "cp.json")
    monkeypatch.setattr("forge.state.checkpoints.TURN_ARCHIVE_FILE", tmp_path / ".forge" / "turns.json")
    monkeypatch.setattr("forge.tools.web_and_todo_tools.TODO_FILE", tmp_path / ".forge" / "todos.json")

    # OTel span + replayable transcript
    with trace_span("forge.test_turn", {"turn": 1}):
        append_transcript("user_prompt", {"prompt": "hello"})
    assert (tmp_path / ".forge" / "otel_spans.jsonl").is_file()
    assert len(replay_transcript(tmp_path / ".forge" / "transcript.jsonl")) == 1

    # Session resume & target_turn rewind truncation
    save_session([{"role": "user", "content": "hi"}], 0.02, 100, turn_count=2, permission_mode="accept-edits")
    loaded = load_last_session()
    assert loaded["turn_count"] == 2
    assert loaded["permission_mode"] == "accept-edits"

    record_turn_checkpoint(1, [{"role": "user", "content": "t1"}])
    record_turn_checkpoint(2, [{"role": "user", "content": "t2"}])
    msg, restored = rewind_last(target_turn=1)
    assert "Rewound to Turn 1" in msg
    assert restored == [{"role": "user", "content": "t1"}]

    # Streaming TUI >= 30 fps
    tui = StreamingTUI(refresh_hz=30)
    tui.on_event("assistant_delta", {"delta": "Hello "})
    tui.on_event("tool_call", {"tool": "Read"})
    tui.on_event("tool_result", {"tool": "Read"})
    panel = tui.render_panel(cost_usd=0.01, tokens=50)
    assert "FORGE Live Session" in str(panel.title)

    # Dashboard Starlette endpoints
    client = TestClient(create_dashboard_app())
    assert client.get("/").status_code == 200
    state_json = client.get("/api/state").json()
    assert state_json["turn_count"] == 2

    # JSON-RPC 2.0 server
    router = ModelRouter(models=["mock/m"])
    fake_agent = SimpleNamespace(
        turn_count=1,
        messages=[],
        on_event=None,
        run_turn=lambda p: f"done:{p}",
        cancel_active_turn=lambda: None,
    )
    rpc = JsonRpcServer(router=router, agent=fake_agent)
    in_buf = io.StringIO(
        "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "forge/runTurn", "params": {"prompt": "hi"}}),
                json.dumps({"jsonrpc": "2.0", "id": 3, "method": "forge/getStatus"}),
                json.dumps({"jsonrpc": "2.0", "id": 4, "method": "forge/codeSearch", "params": {"symbol": "x"}}),
                json.dumps({"jsonrpc": "2.0", "id": 5, "method": "unknown/method"}),
                json.dumps({"jsonrpc": "2.0", "id": 6, "method": "shutdown"}),
            ]
        )
    )
    out_buf = io.StringIO()
    rpc.serve(stdin=in_buf, stdout=out_buf)
    responses = [json.loads(ln) for ln in out_buf.getvalue().strip().splitlines()]
    assert responses[0]["result"]["serverInfo"]["name"] == "forge"
    assert responses[1]["result"]["output"] == "done:hi"
    assert responses[4]["error"]["code"] == -32601
    assert responses[5]["result"]["shutdown"] is True


def test_coverage_expansion_tui_jsonrpc_dashboard_shell_verify_worktrees(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.sandbox.guard.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.tools.shell_tool.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.tools.shell_tool._CURRENT_CWD", tmp_path)
    monkeypatch.setattr("forge.orchestrator.verify.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.state.session.SESSION_FILE", tmp_path / ".forge" / "last_session.json")
    monkeypatch.setattr("forge.state.telemetry.TELEMETRY_FILE", tmp_path / ".forge" / "telemetry.jsonl")
    monkeypatch.setattr("forge.state.telemetry.OTEL_SPANS_FILE", tmp_path / ".forge" / "otel_spans.jsonl")
    monkeypatch.setattr("forge.state.telemetry.TRANSCRIPT_FILE", tmp_path / ".forge" / "transcript.jsonl")
    monkeypatch.setattr("forge.interface.dashboard.TELEMETRY_FILE", tmp_path / ".forge" / "telemetry.jsonl")
    monkeypatch.setattr("forge.interface.dashboard.OTEL_SPANS_FILE", tmp_path / ".forge" / "otel_spans.jsonl")
    monkeypatch.setattr("forge.state.checkpoints.CHECKPOINT_FILE", tmp_path / ".forge" / "cp.json")
    monkeypatch.setattr("forge.state.checkpoints.TURN_ARCHIVE_FILE", tmp_path / ".forge" / "turns.json")
    monkeypatch.setattr("forge.tools.web_and_todo_tools.TODO_FILE", tmp_path / ".forge" / "todos.json")
    monkeypatch.setattr("forge.sandbox.worktrees.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.sandbox.worktrees.WORKTREE_BASE", tmp_path / ".forge" / "worktrees")

    # 1. TUI run_with_live & all event branches
    tui = StreamingTUI(refresh_hz=30)
    out = tui.run_with_live(lambda: (
        tui.on_event("assistant_delta", {"delta": "hi"}),
        tui.on_event("tool_call", {"tool": "Read"}),
        tui.on_event("tool_result", {"tool": "Read"}),
        tui.on_event("compaction", {}),
        tui.on_event("verification", {"status": "green"}),
        "ok",
    )[-1])
    assert out == "ok"

    # 2. Dashboard JSONL reader with valid + malformed lines
    (tmp_path / ".forge").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".forge" / "telemetry.jsonl").write_text('{"span": "llm_turn"}\n{badjson\n', encoding="utf-8")
    client = TestClient(create_dashboard_app())
    assert len(client.get("/api/state").json()["events"]) == 1

    # 3. JsonRpcServer additional methods & error handling
    router = ModelRouter(models=["mock/m"])
    agent = AgentLoop(router=router, max_turns=2, auto_verify=True)
    rpc = JsonRpcServer(router=router, agent=agent)
    assert rpc.handle_request("{badjson")["error"]["code"] == -32700
    assert rpc.handle_request(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "forge/cancel"}))["result"]["cancelled"] is True
    assert "mode" in rpc.handle_request(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "forge/setMode", "params": {"mode": "plan"}}))["result"]
    assert "message" in rpc.handle_request(json.dumps({"jsonrpc": "2.0", "id": 3, "method": "forge/rewind"}))["result"]
    assert "status" in rpc.handle_request(json.dumps({"jsonrpc": "2.0", "id": 4, "method": "forge/verify"}))["result"]
    assert "error" in rpc.handle_request(json.dumps({"jsonrpc": "2.0", "id": 5, "method": "forge/runTurn", "params": {}}))

    # 4. AgentLoop: UserPromptSubmit hook block, auto-verify retry loop, max_turns, mid-turn compaction
    (tmp_path / ".forge" / "hooks.json").write_text(
        json.dumps({"UserPromptSubmit": [{"tool": "*", "command": 'python -c "import sys; sys.stderr.write(\'no\'); sys.exit(2)"'}]}),
        encoding="utf-8",
    )
    assert "Blocked by UserPromptSubmit" in agent.run_turn("blocked")
    (tmp_path / ".forge" / "hooks.json").unlink()

    # Auto-verify retry loop when edit happens without VerifyProject
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (tmp_path / "test_ok.py").write_text("def test_pass():\n    assert True\n", encoding="utf-8")
    (tmp_path / "src_mod.py").write_text("x = 1\n", encoding="utf-8")
    cassette = [
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="",
                tool_calls=[SimpleNamespace(id="1", function=SimpleNamespace(name="Read", arguments='{"path": "src_mod.py"}'))],
                model_dump=lambda: {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "Read", "arguments": '{"path": "src_mod.py"}'}}]},
            ))],
            usage=SimpleNamespace(total_tokens=20),
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="",
                tool_calls=[SimpleNamespace(id="2", function=SimpleNamespace(name="Edit", arguments='{"path": "src_mod.py", "old_string": "x = 1", "new_string": "x = 2"}'))],
                model_dump=lambda: {"role": "assistant", "content": "", "tool_calls": [{"id": "2", "type": "function", "function": {"name": "Edit", "arguments": '{"path": "src_mod.py", "old_string": "x = 1", "new_string": "x = 2"}'}}]},
            ))],
            usage=SimpleNamespace(total_tokens=20),
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Updated x=2.", tool_calls=None, model_dump=lambda: {"role": "assistant", "content": "Updated x=2."}))],
            usage=SimpleNamespace(total_tokens=20),
        ),
    ]
    from forge.tools.registry import permission_engine
    permission_engine.set_mode(PermissionMode.ACCEPT_EDITS)
    monkeypatch.setattr(router, "chat", lambda msgs, tools=None, preferred_model=None, role=None, on_token=None, cancel_event=None: cassette.pop(0))
    loop2 = AgentLoop(router=router, max_turns=5, auto_verify=True)
    res_turn = loop2.run_turn("Update src_mod.py")
    assert "Verification Evidence" in res_turn

    # 5. Shell error branches: cd outside, cd missing, timeout
    assert "Sandbox Blocked" in run_shell("cd ..")["error"]
    assert "not found" in run_shell("cd nonexistent_dir")["error"]
    assert "timed out" in run_shell('python -c "import time; time.sleep(3)"', timeout=1)["error"]

    # 6. Auto-resolve identical & additive worktree conflicts
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@forge.local"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=tmp_path, check=True)
    (tmp_path / "base.py").write_text("a = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    wt_res = run_parallel_worktree_tasks(
        [{"id": "a", "task_description": "same"}, {"id": "b", "task_description": "same"}],
        worker_fn=lambda task_description, workdir: (workdir / "base.py").write_text("a = 2\n", encoding="utf-8"),
    )
    assert wt_res["status"] == "merged_cleanly"

    # 7. Verify Cargo.toml detection & git_draft_pr without gh
    (tmp_path / "Cargo.toml").write_text("[package]\nname='demo'\n", encoding="utf-8")
    from forge.orchestrator.verify import detect_verification_commands, git_draft_pr
    assert any(c["command"] == "cargo test" for c in detect_verification_commands(tmp_path))
    monkeypatch.setattr("shutil.which", lambda _: None)
    assert git_draft_pr("Title", "Body")["status"] == "gh_not_installed"
    permission_engine.set_mode(PermissionMode.ASK)


def test_router_roles_streaming_and_context_compaction(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.sandbox.guard.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.context.loader.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.context.loader.OUTPUT_ARCHIVE_DIR", tmp_path / ".forge" / "outputs")
    monkeypatch.setattr("forge.tools.shell_tool.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.tools.shell_tool._CURRENT_CWD", tmp_path)

    (tmp_path / ".forge").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".forge" / "settings.json").write_text(
        json.dumps({"models": {"roles": {"architect": "openai/gpt-4o"}}, "context": {"compactThreshold": 0.75}}),
        encoding="utf-8",
    )
    from forge.context.loader import compact_messages, get_compact_threshold_ratio, read_archived_output, should_auto_compact
    assert get_compact_threshold_ratio(tmp_path) == 0.75
    assert "error" in read_archived_output("out_missing")

    router = ModelRouter(models=["openai/gpt-4o-mini", "groq/llama-3.3-70b-versatile"], max_retries=2)
    assert router.get_model_for_role("architect") == "openai/gpt-4o"

    # Cancellation before LLM call
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        router.chat([{"role": "user", "content": "hi"}], cancel_event=cancel)

    # Streaming on_token + fallback cost calculation when usage/cost unavailable
    tokens_seen = []
    monkeypatch.setattr(
        "litellm.completion",
        lambda **kwargs: SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Streamed OK", tool_calls=None))],
            usage=SimpleNamespace(total_tokens=0, prompt_tokens=10, prompt_tokens_details=SimpleNamespace(cached_tokens=8)),
        ),
    )
    monkeypatch.setattr("litellm.completion_cost", lambda completion_response: (_ for _ in ()).throw(KeyError("no price")))
    resp = router.chat([{"role": "user", "content": "hi"}], role="architect", on_token=tokens_seen.append)
    assert resp.choices[0].message.content == "Streamed OK"
    assert tokens_seen == ["Streamed OK"]
    assert router.total_cost_usd > 0.0

    # Full compact_messages & should_auto_compact
    long_msgs = [{"role": "system", "content": "sys"}] + [{"role": "user", "content": f"step {i} " * 20} for i in range(10)]
    assert should_auto_compact(long_msgs, window_size=50, threshold_ratio=0.5) is True
    compacted = compact_messages(long_msgs, router)
    assert any("Compacted Context Summary" in str(m.get("content", "")) for m in compacted)

    # ShellSession & search error paths
    from forge.tools.shell_tool import ShellSession, bash_output, kill_shell
    from forge.tools.search_tools import glob_files, grep_search
    sess = ShellSession(root=tmp_path)
    assert sess.run("export DEMO_VAR=hello")["exit_code"] == 0
    bg = sess.run('python -c "print(123)"', background=True)
    for _ in range(30):
        st = sess.bash_output(bg["job_id"])
        if st["status"] == "exited":
            break
        time.sleep(0.1)
    assert st["status"] == "exited"
    bg2 = sess.run('python -c "import time; time.sleep(5)"', background=True)
    assert sess.kill_shell(bg2["job_id"])["status"] == "terminated"
    assert "error" in sess.kill_shell("job_missing")
    assert "error" in bash_output("job_missing")
    assert "error" in kill_shell("job_missing")
    assert "error" in glob_files("*.py", path="missing_dir")
    assert "error" in glob_files("*.py", path="../outside")
    assert "error" in grep_search("abc", path="missing_dir")
    assert "error" in grep_search("abc", path="../outside")

    # Additional CLI, file_tools, and ShellAST coverage
    from typer.testing import CliRunner
    from forge.interface.cli import app, handle_slash_command
    from forge.tools.file_tools import read_file, edit_file, multi_edit_file
    from forge.policy.permissions import evaluate_shell_ast
    (tmp_path / "dir_a").mkdir()
    assert read_file("dir_a")["error_type"] == "is_directory"
    assert read_file("no_such.py")["error_type"] == "file_not_found"
    (tmp_path / "dup.py").write_text("x = 1\nx = 1\n", encoding="utf-8")
    read_file("dup.py")
    assert edit_file("dup.py", "x = 1", "x = 2")["error_type"] == "non_unique_match"
    assert multi_edit_file("dup.py", [{"old_string": "x = 1", "new_string": "x = 2"}])["error_type"] == "non_unique_match"
    assert evaluate_shell_ast("echo a |& cat <(echo hi) 2> out.txt")[0] in ("SAFE", "MODERATE")
    runner = CliRunner()
    (tmp_path / ".forge" / "transcript.jsonl").write_text('{"event":"test"}\n', encoding="utf-8")
    assert runner.invoke(app, ["--replay", str(tmp_path / ".forge" / "transcript.jsonl")]).exit_code == 0
    ag = AgentLoop(router=router)
    assert handle_slash_command("/plan", router, ag) is True
    assert handle_slash_command("/skill", router, ag) is True
    assert handle_slash_command("/mode ask", router, ag) is True


def test_loop_limits_and_auto_verify_failure_recovery(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.sandbox.guard.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.orchestrator.verify.WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr("forge.state.session.SESSION_FILE", tmp_path / ".forge" / "last_session.json")
    monkeypatch.setattr("forge.state.checkpoints.TURN_ARCHIVE_FILE", tmp_path / ".forge" / "turns.json")
    monkeypatch.setattr("forge.state.telemetry.TELEMETRY_FILE", tmp_path / ".forge" / "telemetry.jsonl")
    monkeypatch.setattr("forge.state.telemetry.OTEL_SPANS_FILE", tmp_path / ".forge" / "otel_spans.jsonl")
    monkeypatch.setattr("forge.state.telemetry.TRANSCRIPT_FILE", tmp_path / ".forge" / "transcript.jsonl")

    router = ModelRouter(models=["mock/m"])
    # Max turns limit
    monkeypatch.setattr(
        router,
        "chat",
        lambda msgs, tools=None, **kw: SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="",
                tool_calls=[SimpleNamespace(id="1", function=SimpleNamespace(name="TodoRead", arguments="{}"))],
                model_dump=lambda: {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "TodoRead", "arguments": "{}"}}]},
            ))],
            usage=SimpleNamespace(total_tokens=10),
        ),
    )
    loop = AgentLoop(router=router, max_turns=1, auto_verify=False)
    assert "Max turns limit reached" in loop.run_turn("loop forever")

    # Token limit per turn
    loop_tok = AgentLoop(router=router, max_turns=5, max_tokens_per_turn=5)
    assert "Token limit reached" in loop_tok.run_turn("too many tokens")

    # InterruptedError raised inside router.chat
    monkeypatch.setattr(router, "chat", lambda msgs, tools=None, **kw: (_ for _ in ()).throw(InterruptedError("esc")))
    loop_esc = AgentLoop(router=router, max_turns=2)
    assert "Interrupted via Esc" in loop_esc.run_turn("interrupt me")

