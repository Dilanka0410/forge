import json
import pytest
from forge.tools.file_tools import read_file, write_file, edit_file, multi_edit_file
from forge.tools.search_tools import glob_files, grep_search
from forge.tools.shell_tool import run_shell, bash_output, kill_shell
from forge.tools.web_and_todo_tools import todo_write, todo_read
from forge.context.indexer import IncrementalCodeIndex
from forge.context.loader import (
    load_forge_context,
    append_remember_rule,
    expand_at_mentions,
    truncate_tool_output,
    read_archived_output,
    count_exact_tokens,
)
from forge.policy.hooks import run_hooks
from forge.policy.plan_mode import submit_plan
from forge.policy.permissions import PermissionEngine, PermissionMode
from forge.state.checkpoints import record_turn_checkpoint, rewind_last
from forge.state.session import save_session, load_last_session
from forge.memory.store import remember_fact, recall_facts


@pytest.fixture
def ws(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.chdir(root)
    monkeypatch.setattr("forge.sandbox.guard.WORKSPACE_ROOT", root)
    monkeypatch.setattr("forge.tools.shell_tool.WORKSPACE_ROOT", root)
    monkeypatch.setattr("forge.tools.shell_tool._CURRENT_CWD", root)
    monkeypatch.setattr("forge.context.loader.WORKSPACE_ROOT", root)
    monkeypatch.setattr("forge.context.loader.OUTPUT_ARCHIVE_DIR", root / ".forge" / "outputs")
    monkeypatch.setattr("forge.state.checkpoints.CHECKPOINT_FILE", root / ".forge" / "checkpoints.json")
    monkeypatch.setattr("forge.state.checkpoints.TURN_ARCHIVE_FILE", root / ".forge" / "turn_snapshots.json")
    monkeypatch.setattr("forge.state.session.SESSION_FILE", root / ".forge" / "last_session.json")
    monkeypatch.setattr("forge.memory.store.MEMORY_FILE", root / ".forge" / "memory.json")
    monkeypatch.setattr("forge.tools.web_and_todo_tools.TODO_FILE", root / ".forge" / "todos.json")
    monkeypatch.setattr("forge.policy.plan_mode.PLAN_FILE", root / ".forge" / "current_plan.md")
    return root


def test_file_tools_stale_protection_and_multiedit(ws):
    # Write new file
    assert write_file("calc.py", "a = 1\nb = 2\nc = 3\n")["status"] == "ok"

    # Modify on disk externally to trigger stale-write hash refusal
    (ws / "calc.py").write_text("a = 10\nb = 2\nc = 3\n", encoding="utf-8")
    stale_res = edit_file("calc.py", "b = 2", "b = 20")
    assert "Refused" in stale_res["error"]

    # Re-read and apply atomic MultiEdit
    read_file("calc.py")
    # Invalid second edit should abort atomically without partial writes
    aborted = multi_edit_file(
        "calc.py",
        [
            {"old_string": "a = 10", "new_string": "a = 100"},
            {"old_string": "NON_EXISTENT", "new_string": "x = 1"},
        ],
    )
    assert "aborted" in aborted["error"]
    assert "a = 10" in (ws / "calc.py").read_text(encoding="utf-8")

    # Valid atomic MultiEdit succeeds
    ok = multi_edit_file(
        "calc.py",
        [
            {"old_string": "a = 10", "new_string": "a = 100"},
            {"old_string": "c = 3", "new_string": "c = 300"},
        ],
    )
    assert ok["status"] == "ok"
    assert ok["edits_applied"] == 2
    assert (ws / "calc.py").read_text(encoding="utf-8") == "a = 100\nb = 2\nc = 300\n"


def test_notebook_and_image_read(ws):
    nb_data = {
        "cells": [
            {"cell_type": "markdown", "source": ["# Title"]},
            {"cell_type": "code", "source": ["print(42)"]},
        ]
    }
    (ws / "demo.ipynb").write_text(json.dumps(nb_data), encoding="utf-8")
    nb_res = read_file("demo.ipynb")
    assert nb_res["type"] == "notebook"
    assert "print(42)" in nb_res["content"]

    (ws / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\nFAKEIMAGE")
    img_res = read_file("logo.png")
    assert img_res["type"] == "image"
    assert img_res["size_bytes"] > 0


def test_glob_grep_and_sub_300ms_code_index(ws):
    write_file("pkg/service.py", "class AuthService:\n    def verify_jwt(self, token):\n        return True\n")
    write_file("pkg/api.py", "from pkg.service import AuthService\nsvc = AuthService()\nsvc.verify_jwt('abc')\n")

    assert glob_files("**/*.py")["count"] == 2
    grep_res = grep_search("verify_jwt")
    assert grep_res["count"] >= 2

    idx = IncrementalCodeIndex(root=ws)
    q = idx.query_symbol("AuthService")
    assert q["query_time_ms"] < 300.0
    assert any("pkg/service.py:1" in d for d in q["definitions"])
    assert any("pkg/api.py" in u for u in q["usages"])


def test_persistent_shell_cwd_env_and_background_jobs(ws):
    (ws / "sub").mkdir()
    assert run_shell("cd sub")["exit_code"] == 0
    assert run_shell("export MY_TEST_FLAG=active_99")["exit_code"] == 0

    check_env = run_shell('python -c "import os; print(os.environ.get(\'MY_TEST_FLAG\'))"')
    assert "active_99" in check_env["stdout"]

    bg = run_shell('python -c "import time; time.sleep(0.5); print(\'bg_done\')"', background=True)
    assert bg["status"] == "running"
    status = bash_output(bg["job_id"])
    assert status["job_id"] == bg["job_id"]
    kill_res = kill_shell(bg["job_id"])
    assert kill_res["status"] in ("terminated", "Unknown background job: " + bg["job_id"])


def test_plan_mode_and_live_todos(ws, monkeypatch):
    engine = PermissionEngine(mode=PermissionMode.PLAN)
    monkeypatch.setattr("builtins.input", lambda *args: "a")

    res = submit_plan("JWT Migration", ["Add PyJWT", "Update auth middleware"], permission_engine=engine)
    assert res["status"] == "approved"
    assert engine.mode == PermissionMode.ACCEPT_EDITS

    todos = todo_read()["todos"]
    assert len(todos) == 2
    todo_write([{"id": "1", "content": "Add PyJWT", "status": "completed"}])
    assert todo_read()["todos"][0]["status"] == "completed"


def test_hooks_exit_code_2_blocks_and_passes_stderr(ws):
    (ws / ".forge").mkdir(parents=True, exist_ok=True)
    hooks_cfg = {
        "PreToolUse": [
            {
                "tool": "Write",
                "command": 'python -c "import sys; sys.stderr.write(\'Blocked by style policy\'); sys.exit(2)"',
            }
        ]
    }
    (ws / ".forge" / "hooks.json").write_text(json.dumps(hooks_cfg), encoding="utf-8")

    ok, feedback = run_hooks("PreToolUse", {"tool_name": "Write", "arguments": {"path": "bad.py"}})
    assert ok is False
    assert "Blocked by style policy" in feedback


def test_context_truncation_memory_and_turn_rewind(ws):
    append_remember_rule("Always type-annotate public functions.")
    ctx = load_forge_context(ws)
    assert "Always type-annotate public functions." in ctx

    write_file("notes.txt", "hello @FORGE.md")
    expanded = expand_at_mentions("Check @FORGE.md", ws)
    assert "Attached File: FORGE.md" in expanded
    assert count_exact_tokens([{"role": "user", "content": expanded}]) > 5

    # Output truncation & retrieval
    huge = "LINE\n" * 3000
    truncated = truncate_tool_output(huge, max_chars=200)
    assert "ReadOutput" in truncated
    out_id = truncated.split("output_id='")[1].split("'")[0]
    restored_out = read_archived_output(out_id)
    assert restored_out["total_chars"] == len(huge)

    # Turn-level conversation + file rewind
    msgs_turn1 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "turn 1"}]
    record_turn_checkpoint(1, msgs_turn1)
    write_file("feature.py", "v1 = True\n")

    msg, prev_msgs = rewind_last(target_turn=1)
    assert "Rewound to Turn 1" in msg
    assert prev_msgs == msgs_turn1
    assert not (ws / "feature.py").exists()

    # Persistent memory & crash-safe session
    remember_fact("api_version", "v2")
    assert recall_facts("api")["memories"] == {"api_version": "v2"}

    save_session(msgs_turn1, 0.012, 450)
    loaded = load_last_session()
    assert loaded["total_tokens"] == 450

def test_mutation_killers_permissions_and_verify(ws, monkeypatch):
    import subprocess
    from forge.orchestrator.verify import run_self_verification, git_safe_commit

    monkeypatch.setattr("forge.orchestrator.verify.WORKSPACE_ROOT", ws)
    monkeypatch.setattr("shutil.which", lambda _: None)

    # 1. Kill file_tools.py edit_file mutants (missing & duplicate old_string)
    write_file("dup.py", "x = 1\nx = 1\n")
    read_file("dup.py")
    assert "not found" in edit_file("dup.py", "z = 99", "z = 100")["error"]
    assert "unique" in edit_file("dup.py", "x = 1", "x = 2")["error"]

    # 2. Kill permissions.py mode & prompt mutants
    plan_eng = PermissionEngine(mode=PermissionMode.PLAN)
    assert plan_eng.check("Write", {"path": "a.py"})[0] is False
    assert plan_eng.check("Read", {"path": "a.py"})[0] is True

    edit_eng = PermissionEngine(mode=PermissionMode.ACCEPT_EDITS)
    assert edit_eng.check("Edit", {"path": "a.py"})[0] is True

    ask_eng = PermissionEngine(mode=PermissionMode.ASK)
    monkeypatch.setattr("builtins.input", lambda *args: "y")
    assert ask_eng.check("Write", {"path": "a.py"})[0] is True
    monkeypatch.setattr("builtins.input", lambda *args: "n")
    assert ask_eng.check("Write", {"path": "b.py"})[0] is False

    # 3. Kill verify.py returncode mutants (passing vs failing test + git commit vs empty commit)
    (ws / "pyproject.toml").write_text("[project]\nname='mtest'\n", encoding="utf-8")
    (ws / "test_ok.py").write_text("def test_pass():\n    assert 1 == 1\n", encoding="utf-8")
    pass_rep = run_self_verification()
    assert pass_rep["all_passed"] is True
    assert pass_rep["status"] == "green"

    (ws / "test_ok.py").write_text("def test_fail():\n    assert 1 == 2\n", encoding="utf-8")
    fail_rep = run_self_verification()
    assert fail_rep["all_passed"] is False
    assert fail_rep["status"] == "failed"

    subprocess.run(["git", "init"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@forge.local"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=ws, check=True)
    c1 = git_safe_commit("feat: add test")
    assert c1["status"] == "committed"
    c2 = git_safe_commit("feat: empty")
    assert c2["status"] != "committed"
