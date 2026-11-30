import json
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient
from typer.testing import CliRunner

from forge.interface.cli import app as cli_app
from forge.interface.dashboard import create_dashboard_app, start_dashboard
from forge.orchestrator.router import BudgetExceededError
from forge.policy.permissions import PermissionMode
from forge.state.checkpoints import record_turn_checkpoint, snapshot_file
from forge.tools.registry import permission_engine


@pytest.fixture
def isolated_dashboard(tmp_path, monkeypatch):
    ws = tmp_path.resolve()
    monkeypatch.chdir(ws)
    monkeypatch.setattr("forge.sandbox.guard.WORKSPACE_ROOT", ws)
    monkeypatch.setattr("forge.tools.shell_tool.WORKSPACE_ROOT", ws)
    monkeypatch.setattr("forge.tools.shell_tool._CURRENT_CWD", ws)
    monkeypatch.setattr("forge.context.loader.WORKSPACE_ROOT", ws)
    monkeypatch.setattr("forge.context.loader.OUTPUT_ARCHIVE_DIR", ws / ".forge" / "outputs")
    monkeypatch.setattr("forge.orchestrator.verify.WORKSPACE_ROOT", ws)
    monkeypatch.setattr("forge.orchestrator.subagents.AGENTS_DIR", ws / ".forge" / "agents")
    monkeypatch.setattr("forge.sandbox.worktrees.WORKSPACE_ROOT", ws)
    monkeypatch.setattr("forge.sandbox.worktrees.WORKTREE_BASE", ws / ".forge" / "worktrees")
    monkeypatch.setattr("forge.state.session.SESSION_FILE", ws / ".forge" / "last_session.json")
    monkeypatch.setattr("forge.state.telemetry.TELEMETRY_FILE", ws / ".forge" / "telemetry.jsonl")
    monkeypatch.setattr("forge.state.telemetry.OTEL_SPANS_FILE", ws / ".forge" / "otel_spans.jsonl")
    monkeypatch.setattr("forge.state.telemetry.TRANSCRIPT_FILE", ws / ".forge" / "transcript.jsonl")
    monkeypatch.setattr("forge.interface.dashboard.TELEMETRY_FILE", ws / ".forge" / "telemetry.jsonl")
    monkeypatch.setattr("forge.interface.dashboard.OTEL_SPANS_FILE", ws / ".forge" / "otel_spans.jsonl")
    monkeypatch.setattr("forge.state.checkpoints.CHECKPOINT_FILE", ws / ".forge" / "checkpoints.json")
    monkeypatch.setattr("forge.state.checkpoints.TURN_ARCHIVE_FILE", ws / ".forge" / "turn_snapshots.json")
    monkeypatch.setattr("forge.tools.web_and_todo_tools.TODO_FILE", ws / ".forge" / "todos.json")
    monkeypatch.setattr("forge.policy.plan_mode.PLAN_FILE", ws / ".forge" / "current_plan.md")
    monkeypatch.delenv("FORGE_ALLOW_HOST_BYPASS", raising=False)
    monkeypatch.setattr("forge.sandbox.guard.is_inside_container", lambda: False)
    monkeypatch.setattr("forge.policy.permissions.is_inside_container", lambda: False)
    permission_engine.set_mode(PermissionMode.ASK)
    yield ws
    permission_engine.set_mode(PermissionMode.ASK)


def _wait_for_idle(client: TestClient, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data = client.get("/api/status").json()
        if not data["running"]:
            return data
        time.sleep(0.03)
    raise AssertionError("Dashboard runtime did not finish within timeout")


def test_dashboard_html_ui_and_offline_assets(isolated_dashboard):
    client = TestClient(create_dashboard_app())
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert "FORGE Web Control Center" in html
    assert "Interactive Agent Task Console" in html
    assert "Plan Approval &amp; Live To-Do Board" in html
    assert "6-Subagent &amp; Parallel Worktree Monitor" in html
    assert "Security Audit &amp; Turn Checkpoints" in html
    assert "Interrupt (Esc)" in html
    # Zero external CDN dependencies
    assert "https://cdn" not in html
    assert "unpkg.com" not in html
    assert "cdnjs.cloudflare.com" not in html

    status = client.get("/api/status").json()
    assert status["running"] is False
    assert status["permission_mode"] == "ask"
    assert "router" in status
    assert "symbol_index" in status
    assert "plan" in status


def test_dashboard_run_task_flow_and_tool_events(isolated_dashboard, monkeypatch):
    (isolated_dashboard / "demo.py").write_text("VALUE = 42\n", encoding="utf-8")
    (isolated_dashboard / ".forge").mkdir(parents=True, exist_ok=True)
    (isolated_dashboard / ".forge" / "symbol_index.json").write_text(
        json.dumps({"files": {"demo.py": {"defs": [{"name": "VALUE", "kind": "var", "line": 1}]}}}),
        encoding="utf-8",
    )

    cassette = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        tool_calls=[
                            SimpleNamespace(
                                id="tc_1",
                                function=SimpleNamespace(name="Read", arguments='{"path": "demo.py"}'),
                            )
                        ],
                        model_dump=lambda: {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "tc_1",
                                    "type": "function",
                                    "function": {"name": "Read", "arguments": '{"path": "demo.py"}'},
                                }
                            ],
                        },
                    )
                )
            ],
            usage=SimpleNamespace(total_tokens=45),
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Read demo.py successfully: VALUE = 42.",
                        tool_calls=None,
                        model_dump=lambda: {"role": "assistant", "content": "Read demo.py successfully: VALUE = 42."},
                    )
                )
            ],
            usage=SimpleNamespace(total_tokens=60),
        ),
    ]

    def fake_chat(self, messages, tools=None, preferred_model=None, role=None, on_token=None, cancel_event=None):
        resp = cassette.pop(0)
        txt = resp.choices[0].message.content
        if on_token and txt:
            on_token(txt)
        self.total_tokens += resp.usage.total_tokens
        self.total_cost_usd += 0.001
        return resp

    monkeypatch.setattr("forge.interface.dashboard.ModelRouter.chat", fake_chat)

    client = TestClient(create_dashboard_app())

    # Validation checks
    assert client.post("/api/run", json={"prompt": ""}).status_code == 400
    assert client.post("/api/run", json={"prompt": "hi", "workspace": str(isolated_dashboard / "missing")}).status_code == 400

    res = client.post(
        "/api/run",
        json={"prompt": "Inspect demo.py", "workspace": str(isolated_dashboard), "permission_mode": "accept-edits"},
    )
    assert res.status_code == 202
    data = res.json()
    assert data["status"] == "started"
    assert data["permission_mode"] == "accept-edits"

    final_status = _wait_for_idle(client)
    assert final_status["flow_stage"] == "finish"
    stages = [s["stage"] for s in final_status["flow_stages_seen"]]
    assert "begin_turn" in stages
    assert "route_next" in stages
    assert "execute_step" in stages
    assert "loop_or_exit" in stages
    assert "finish" in stages
    assert "VALUE = 42" in final_status["final_output"]
    assert any(a["type"] == "tool_call" and a["tool"] == "Read" for a in final_status["activity"])
    assert final_status["symbol_index"]["indexed"] is True
    assert final_status["symbol_index"]["symbols_count"] == 1


def test_dashboard_interrupt_and_error_branches(isolated_dashboard, monkeypatch):
    entered = threading.Event()
    release = threading.Event()

    def slow_chat(self, messages, tools=None, preferred_model=None, role=None, on_token=None, cancel_event=None):
        entered.set()
        while not (cancel_event and cancel_event.is_set()) and not release.is_set():
            time.sleep(0.02)
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Esc pressed")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=None))],
            usage=SimpleNamespace(total_tokens=10),
        )

    monkeypatch.setattr("forge.interface.dashboard.ModelRouter.chat", slow_chat)
    client = TestClient(create_dashboard_app())

    r = client.post("/api/run", json={"prompt": "Long running task"})
    assert r.status_code == 202
    assert entered.wait(timeout=3.0)

    # Second concurrent run should return 409
    assert client.post("/api/run", json={"prompt": "Another task"}).status_code == 409

    intr = client.post("/api/interrupt", json={})
    assert intr.status_code == 200
    assert intr.json()["interrupted"] is True
    assert intr.json()["was_running"] is True

    status = _wait_for_idle(client)
    assert "Interrupted via Esc" in status["final_output"]

    # BudgetExceededError branch
    def budget_chat(self, *args, **kwargs):
        raise BudgetExceededError("Cap reached")

    monkeypatch.setattr("forge.interface.dashboard.ModelRouter.chat", budget_chat)
    assert client.post("/api/run", json={"prompt": "Exceed budget"}).status_code == 202
    err_status = _wait_for_idle(client)
    assert "Cap reached" in (err_status["last_error"] or "")

    # Mode switching + bypass security block
    assert client.post("/api/mode", json={"mode": "plan"}).json()["mode"] == "plan"
    assert client.post("/api/mode", json={"mode": "invalid-mode"}).status_code == 400
    bypass_res = client.post("/api/mode", json={"mode": "bypass"})
    assert bypass_res.status_code == 403
    assert any(e["category"] == "bypass_refused" for e in client.get("/api/telemetry").json()["security_events"])


def test_dashboard_plan_actions_and_todos(isolated_dashboard):
    (isolated_dashboard / ".forge").mkdir(parents=True, exist_ok=True)
    (isolated_dashboard / ".forge" / "current_plan.md").write_text(
        "# Plan: Upgrade Auth\n\n1. Inspect router\n2. Add tests\n",
        encoding="utf-8",
    )
    permission_engine.set_mode(PermissionMode.PLAN)
    client = TestClient(create_dashboard_app())

    status = client.get("/api/status").json()
    assert status["plan"]["exists"] is True
    assert status["plan"]["status"] == "pending"
    assert status["plan"]["steps"] == ["Inspect router", "Add tests"]

    # Invalid & empty edit
    assert client.post("/api/plan/action", json={"action": "unknown"}).status_code == 400
    assert client.post("/api/plan/action", json={"action": "edit", "steps": []}).status_code == 400

    # Edit without auto-approve
    ed_pending = client.post(
        "/api/plan/action",
        json={"action": "edit", "steps": "Step A; Step B", "approve": False},
    )
    assert ed_pending.status_code == 200
    assert ed_pending.json()["status"] == "pending"

    # Reject
    rej = client.post("/api/plan/action", json={"action": "reject"})
    assert rej.status_code == 200
    assert rej.json()["status"] == "rejected"

    # Approve -> creates todos and unlocks accept-edits
    app_res = client.post("/api/plan/action", json={"action": "approve"})
    assert app_res.status_code == 200
    body = app_res.json()
    assert body["status"] == "approved"
    assert body["mode"] == "accept-edits"
    assert len(body["todos"]) == 2

    st2 = client.get("/api/status").json()
    assert len(st2["todos"]) == 2
    assert st2["todos"][0]["content"] == "Step A"


def test_dashboard_telemetry_security_rewind_and_subagents(isolated_dashboard):
    forge_dir = isolated_dashboard / ".forge"
    forge_dir.mkdir(parents=True, exist_ok=True)
    (forge_dir / "telemetry.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"timestamp": "2026-11-27T00:00:00Z", "span": "llm_turn", "step": 1, "latency_ms": 12.3}),
                json.dumps({"timestamp": "2026-11-27T00:00:01Z", "span": "subagent", "role": "explorer"}),
                "{corrupt-json-line",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (forge_dir / "otel_spans.jsonl").write_text(
        json.dumps({"name": "forge.agent_turn", "duration_ms": 42.0, "attributes": {"turn": 1}}) + "\n",
        encoding="utf-8",
    )
    (forge_dir / "transcript.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"timestamp": "2026-11-27T00:00:02Z", "event": "tool_call", "result_preview": "Sandbox Blocked: Direct access to secret/protected file '.env' is restricted."}),
                json.dumps({"timestamp": "2026-11-27T00:00:03Z", "event": "tool_call", "result_preview": "Denied by policy rule: Bash(rm:*)"}),
                json.dumps({"timestamp": "2026-11-27T00:00:04Z", "event": "tool_call", "result_preview": "Egress Blocked: Direct IP address '169.254.169.254' is forbidden."}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Git repo for worktree detection
    subprocess.run(["git", "init"], cwd=isolated_dashboard, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@forge.local"], cwd=isolated_dashboard, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=isolated_dashboard, check=True)
    target = isolated_dashboard / "app.py"
    target.write_text("v = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=isolated_dashboard, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=isolated_dashboard, check=True, capture_output=True)

    # Checkpoints & Rewind
    record_turn_checkpoint(1, [{"role": "user", "content": "Initial prompt"}])
    snapshot_file(target)
    target.write_text("v = 2\n", encoding="utf-8")

    client = TestClient(create_dashboard_app())

    tel = client.get("/api/telemetry").json()
    assert tel["summary"]["events_count"] == 2
    assert tel["summary"]["otel_spans_count"] == 1
    cats = {s["category"] for s in tel["security_events"]}
    assert {"secret_block", "shell_ast_block", "ssrf_egress_block"}.issubset(cats)

    sub = client.get("/api/subagents").json()
    names = {a["name"] for a in sub["subagents"]}
    assert {"explorer", "architect", "implementer", "tester", "reviewer", "security_auditor"}.issubset(names)
    assert sub["git_available"] is True
    assert len(sub["worktrees"]) >= 1

    assert client.post("/api/rewind", json={"turn": "bad"}).status_code == 400
    rw = client.post("/api/rewind", json={"turn": 1})
    assert rw.status_code == 200
    assert "Rewound to Turn 1" in rw.json()["message"]
    assert target.read_text(encoding="utf-8") == "v = 1\n"


def test_cli_dashboard_and_port_flags(monkeypatch):
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr("forge.interface.cli.start_dashboard", lambda host="127.0.0.1", port=8765: calls.append((host, port)))

    runner = CliRunner()
    res1 = runner.invoke(cli_app, ["--dashboard"])
    assert res1.exit_code == 0
    assert "127.0.0.1:8765" in res1.stdout

    res2 = runner.invoke(cli_app, ["--dashboard", "--port", "9001"])
    assert res2.exit_code == 0
    assert "127.0.0.1:9001" in res2.stdout

    res3 = runner.invoke(cli_app, ["--dashboard", "--dashboard-port", "9002"])
    assert res3.exit_code == 0
    assert "127.0.0.1:9002" in res3.stdout

    assert calls == [("127.0.0.1", 8765), ("127.0.0.1", 9001), ("127.0.0.1", 9002)]

    # Verify start_dashboard delegates to uvicorn.run without starting a blocking server
    uv_calls = []
    monkeypatch.setattr("uvicorn.run", lambda app, host, port, log_level: uv_calls.append((host, port, log_level)))
    start_dashboard(host="127.0.0.1", port=8899)
    assert uv_calls == [("127.0.0.1", 8899, "warning")]
