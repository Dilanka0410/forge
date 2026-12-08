"""Targeted unit tests killing edge-case mutants across security, policy, tools, checkpoints, and verify."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from forge.orchestrator import verify
from forge.policy.permissions import _is_safe_dev_argv, _is_workspace_scoped_arg
from forge.sandbox.guard import is_inside_container
from forge.state import checkpoints
from forge.tools.file_tools import _check_python_syntax, write_file


def test_is_inside_container_dockerenv_marker(monkeypatch):
    monkeypatch.delenv("FORGE_ALLOW_HOST_BYPASS", raising=False)
    orig_exists = Path.exists

    def fake_exists(self: Path) -> bool:
        if str(self).replace("\\", "/") == "/.dockerenv":
            return True
        return orig_exists(self)

    monkeypatch.setattr(Path, "exists", fake_exists)
    assert is_inside_container() is True


def test_workspace_scoped_arg_and_safe_dev_argv_edges(tmp_path):
    root = tmp_path.resolve()
    assert _is_workspace_scoped_arg("../outside.py", root) is False
    assert _is_workspace_scoped_arg("~/secret.txt", root) is False
    assert _is_workspace_scoped_arg(".env.production", root) is False
    assert _is_workspace_scoped_arg("src/app.py", root) is True

    assert _is_safe_dev_argv([], root) is False
    assert _is_safe_dev_argv(["curl", "https://example.com"], root) is False
    assert _is_safe_dev_argv(["uv", "run", "pytest", "-q"], root) is True


def test_file_tools_syntax_and_fastapi_session_guards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.sandbox.guard.WORKSPACE_ROOT", tmp_path)

    # Non-.py files bypass Python syntax checks cleanly
    assert _check_python_syntax(tmp_path / "notes.txt", "def broken(:", "notes.txt") is None

    # Valid FastAPI route: non-Session annotation and Session with Depends(get_db) -> no warning
    good = (
        "from fastapi import Depends, FastAPI\n"
        "app = FastAPI()\n"
        "@app.get('/items')\n"
        "def list_items(limit: int, db: Session = Depends(get_db)):\n"
        "    return limit\n"
    )
    res_good = write_file("app_good.py", good, root=tmp_path)
    assert res_good["status"] == "ok"
    assert "warning" not in res_good

    # Invalid FastAPI route: Session annotated with non-Depends default -> FASTAPI_WARNING
    bad = (
        "from fastapi import FastAPI\n"
        "app = FastAPI()\n"
        "@app.get('/bad')\n"
        "def bad_route(db: Session = make_db()):\n"
        "    return db\n"
    )
    res_bad = write_file("app_bad.py", bad, root=tmp_path)
    assert "FASTAPI_WARNING" in res_bad.get("warning", "")


def test_checkpoint_save_json_retries_transient_permission_error(tmp_path, monkeypatch):
    target = tmp_path / "checkpoints.json"
    attempts = {"count": 0}
    import os

    orig_replace = os.replace

    def flaky_replace(src, dst):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise PermissionError("transient lock")
        return orig_replace(src, dst)

    monkeypatch.setattr(checkpoints.os, "replace", flaky_replace)
    checkpoints._save_json(target, [{"path": "a.py", "existed": True, "content": "x"}])
    assert attempts["count"] == 2
    assert target.is_file()

    # Permanent PermissionError raises after 5 attempts
    monkeypatch.setattr(checkpoints.os, "replace", lambda s, d: (_ for _ in ()).throw(PermissionError("locked")))
    with pytest.raises(PermissionError):
        checkpoints._save_json(target, [{"path": "b.py"}])


def test_verify_workspace_extraction_and_git_status_edges(tmp_path, monkeypatch):
    ws1 = (tmp_path / "ws1").resolve()
    ws2 = (tmp_path / "ws2").resolve()
    ws1.mkdir()
    ws2.mkdir()

    monkeypatch.setattr(verify, "WORKSPACE_ROOT", ws1)
    assert verify._effective_workspace_root() == ws1

    monkeypatch.setattr(verify, "WORKSPACE_ROOT", verify._INITIAL_WORKSPACE_ROOT)
    monkeypatch.setattr(verify._guard_mod, "WORKSPACE_ROOT", ws2)
    assert verify._effective_workspace_root() == ws2

    assert verify._extract_verification_output("short text", max_chars=50) == "short text"
    long_out = ("noise\n" * 40) + "=== FAILURES ===\nAssertionError: boom"
    extracted = verify._extract_verification_output(long_out, max_chars=80)
    assert "FAILURES" in extracted and len(extracted) <= 80

    monkeypatch.setattr(verify, "WORKSPACE_ROOT", ws1)
    monkeypatch.setattr(verify.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="ok", stderr=""))
    assert verify.git_safe_commit("feat: test")["status"] == "committed"

    monkeypatch.setattr(verify.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="clean"))
    assert verify.git_safe_commit("feat: test")["status"] == "nothing_to_commit_or_error"

    monkeypatch.setattr(verify.shutil, "which", lambda cmd: "gh" if cmd == "gh" else None)
    monkeypatch.setattr(verify.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="https://github.com/org/repo/pull/1", stderr=""))
    assert verify.git_draft_pr("Title", "Body")["status"] == "draft_pr_created"

    monkeypatch.setattr(verify.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="err"))
    assert verify.git_draft_pr("Title", "Body")["status"] == "pr_failed"
