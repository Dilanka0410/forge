import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from forge.sandbox import guard as _guard_mod
from forge.sandbox.guard import WORKSPACE_ROOT, build_non_interactive_env, redact_secrets

_INITIAL_WORKSPACE_ROOT = WORKSPACE_ROOT


def _effective_workspace_root() -> Path:
    """Resolve current workspace root honoring monkeypatched WORKSPACE_ROOT or runtime chdir."""
    if WORKSPACE_ROOT != _INITIAL_WORKSPACE_ROOT:
        return WORKSPACE_ROOT
    if _guard_mod.WORKSPACE_ROOT != _INITIAL_WORKSPACE_ROOT:
        return _guard_mod.WORKSPACE_ROOT
    return Path.cwd().resolve()


def _resolve_venv_python(root: Path) -> Path | None:
    """Return the project .venv Python executable if present."""
    for candidate in (
        root / ".venv" / "Scripts" / "python.exe",
        root / ".venv" / "bin" / "python",
    ):
        if candidate.is_file():
            return candidate
    return None


def detect_verification_commands(root: Path | None = None) -> list[dict[str, str]]:
    """FR-13: Auto-detect project build, lint, type-check, and test commands."""
    target_root = root if root is not None else _effective_workspace_root()
    commands: list[dict[str, str]] = []
    py = f'"{sys.executable}"'
    has_uv_lock = (target_root / "uv.lock").exists()
    has_venv = (target_root / ".venv").is_dir()
    is_python_project = (
        (target_root / "pyproject.toml").exists()
        or (target_root / "pytest.ini").exists()
        or (target_root / "tests").is_dir()
        or has_uv_lock
        or has_venv
    )

    if is_python_project:
        if shutil.which("ruff"):
            commands.append({"stage": "lint", "command": "ruff check ."})
        if shutil.which("mypy"):
            commands.append({"stage": "typecheck", "command": "mypy src"})
        venv_py = _resolve_venv_python(target_root)
        if venv_py is not None:
            test_cmd = f'"{venv_py}" -m pytest -x -q --tb=short'
        elif has_uv_lock and shutil.which("uv"):
            test_cmd = "uv run python -m pytest -x -q --tb=short"
        elif has_uv_lock or has_venv:
            test_cmd = f"{py} -m pytest -x -q --tb=short"
        elif shutil.which("pytest"):
            test_cmd = "python -m pytest -x -q --tb=short"
        else:
            test_cmd = f"{py} -m pytest -x -q --tb=short"
        commands.append({"stage": "test", "command": test_cmd})

    if (target_root / "package.json").exists():
        try:
            pkg = json.loads((target_root / "package.json").read_text(encoding="utf-8"))
            scripts = pkg.get("scripts", {})
            if "lint" in scripts:
                commands.append({"stage": "lint", "command": "npm run lint"})
            if "typecheck" in scripts:
                commands.append({"stage": "typecheck", "command": "npm run typecheck"})
            if "build" in scripts:
                commands.append({"stage": "build", "command": "npm run build"})
            if "test" in scripts:
                commands.append({"stage": "test", "command": "npm test"})
        except Exception:
            pass

    if (target_root / "go.mod").exists():
        commands.append({"stage": "build", "command": "go build ./..."})
        commands.append({"stage": "test", "command": "go test ./..."})

    if (target_root / "Cargo.toml").exists():
        commands.append({"stage": "build", "command": "cargo check"})
        commands.append({"stage": "test", "command": "cargo test"})

    return commands


def _extract_verification_output(raw_out: str, max_chars: int = 3500) -> str:
    """Preserve full pytest ERRORS/FAILURES tracebacks and summary line when output exceeds max_chars."""
    if len(raw_out) <= max_chars:
        return raw_out
    match = re.search(r"=+\s*(ERRORS|FAILURES)\s*=+", raw_out)
    if match:
        tb_section = raw_out[match.start():]
        if len(tb_section) <= max_chars:
            return tb_section
        head_len = max(500, max_chars - 600)
        return tb_section[:head_len] + "\n...\n" + tb_section[-550:]
    return raw_out[-max_chars:]


def _format_verification_output(raw_out: str, passed: bool, max_chars: int = 3500) -> str:
    """Return concise pytest summary when passing, or FAILURES/ERRORS + summary up to 3500 chars when failing."""
    if passed:
        summary_matches = re.findall(r"=+\s*([0-9]+\s+passed[^\n=]*?)\s*=+", raw_out)
        if summary_matches:
            return summary_matches[-1].strip()
        plain_matches = re.findall(r"(\d+\s+passed(?:\s+in\s+[\d.]+s)?)", raw_out)
        if plain_matches:
            return plain_matches[-1].strip()
        return raw_out[-400:].strip()
    return _extract_verification_output(raw_out, max_chars=max_chars)


def run_self_verification() -> dict:
    """FR-13: Execute build/lint/typecheck/test commands and collect git diff evidence."""
    target_root = _effective_workspace_root()
    cmds = detect_verification_commands(target_root)
    if not cmds:
        return {"status": "no_checks_detected", "all_passed": True, "results": [], "diff_stat": ""}

    results = []
    all_passed = True

    env = build_non_interactive_env()
    existing_pp = env.get("PYTHONPATH", "").strip()
    env["PYTHONPATH"] = f".{os.pathsep}{existing_pp}" if existing_pp else "."

    for item in cmds:
        try:
            proc = subprocess.run(
                item["command"],
                shell=True,
                cwd=str(target_root),
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
            passed = proc.returncode == 0
            exit_code = proc.returncode
            raw_out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        except Exception as e:
            passed = False
            exit_code = 1
            raw_out = str(e)

        if not passed:
            all_passed = False

        results.append(
            {
                "stage": item["stage"],
                "command": item["command"],
                "exit_code": exit_code,
                "passed": passed,
                "output": redact_secrets(_format_verification_output(raw_out, passed=passed)),
            }
        )

    diff_proc = subprocess.run(
        ["git", "diff", "--stat"],
        cwd=str(target_root),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    diff_stat = diff_proc.stdout.strip() if diff_proc.returncode == 0 else ""

    return {
        "status": "green" if all_passed else "failed",
        "all_passed": all_passed,
        "results": results,
        "diff_stat": diff_stat,
    }


def git_safe_commit(commit_message: str, branch_name: str | None = None) -> dict:
    """FR-14: Create branch and commit changes safely (force-push is strictly forbidden)."""
    lower_msg = commit_message.lower()
    lower_branch = (branch_name or "").lower()
    if "--force" in lower_msg or "--force" in lower_branch or lower_branch == "-f" or " -f" in lower_branch:
        return {"error": "Policy Blocked: Force operations are forbidden."}

    if branch_name:
        subprocess.run(["git", "checkout", "-B", branch_name], cwd=str(WORKSPACE_ROOT), capture_output=True, text=True)

    subprocess.run(["git", "add", "-A"], cwd=str(WORKSPACE_ROOT), capture_output=True, text=True)
    proc = subprocess.run(
        ["git", "commit", "-m", commit_message],
        cwd=str(WORKSPACE_ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return {"status": "nothing_to_commit_or_error", "details": (proc.stdout + "\n" + proc.stderr).strip()}

    return {"status": "committed", "branch": branch_name or "current", "output": proc.stdout.strip()}


def git_draft_pr(title: str, body: str, base: str = "main") -> dict:
    """FR-14: Draft a Pull Request via GitHub CLI without ever force-pushing."""
    for text in (title, body, base):
        if "--force" in text or " -f" in text:
            return {"error": "Policy Blocked: Force flags are forbidden in PR operations."}

    gh_bin = shutil.which("gh")
    if not gh_bin:
        return {"status": "gh_not_installed", "draft_title": title, "draft_body": body, "base": base}

    proc = subprocess.run(
        [gh_bin, "pr", "create", "--draft", "--base", base, "--title", title, "--body", body],
        cwd=str(WORKSPACE_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        return {"status": "pr_failed", "details": redact_secrets((proc.stdout + "\n" + proc.stderr).strip())}
    return {"status": "draft_pr_created", "url": proc.stdout.strip()}
