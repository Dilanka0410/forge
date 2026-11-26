import os
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path
from forge.sandbox.guard import WORKSPACE_ROOT, redact_secrets

_CURRENT_CWD: Path = WORKSPACE_ROOT
_CURRENT_ENV: dict[str, str] = os.environ.copy()
_BG_JOBS: dict[str, subprocess.Popen] = {}


class ShellSession:
    """Isolated persistent shell session keeping cwd, env, background jobs, and cancellation support."""

    def __init__(self, root: Path | None = None):
        self.root = (root or WORKSPACE_ROOT).resolve()
        self.cwd = self.root
        self.env = os.environ.copy()
        self.bg_jobs: dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()

    def run(
        self,
        command: str,
        timeout: int = 30,
        background: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> dict:
        cmd = command.strip()

        # 1. Persistent 'cd' handling (simple or standalone)
        if cmd.startswith("cd ") and "&&" not in cmd and ";" not in cmd and "\n" not in cmd:
            target = cmd[3:].strip().strip('"').strip("'")
            new_dir = (self.cwd / target).resolve()
            if new_dir != self.root and self.root not in new_dir.parents:
                return {"error": f"Sandbox Blocked: Cannot cd outside workspace ({self.root}).", "error_type": "permission_denied"}
            if new_dir.is_dir():
                self.cwd = new_dir
                return {"stdout": f"Changed directory to {self.cwd}", "stderr": "", "exit_code": 0}
            return {"error": f"Directory not found: {target}", "error_type": "file_not_found"}

        # 2. Persistent environment variable setting (export KEY=VAL or $env:KEY="VAL" or set KEY=VAL)
        env_match = re.match(r"^(?:export\s+|\$env:|set\s+)([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", cmd)
        if env_match and "&&" not in cmd and ";" not in cmd and "\n" not in cmd:
            k, v = env_match.group(1), env_match.group(2).strip().strip('"').strip("'")
            self.env[k] = v
            return {"stdout": f"Set environment variable {k}", "stderr": "", "exit_code": 0}

        # 3. Background job execution
        if background:
            job_id = f"job_{uuid.uuid4().hex[:6]}"
            proc = subprocess.Popen(
                cmd,
                shell=True,
                cwd=str(self.cwd),
                env=self.env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8", errors="replace",
            )
            with self._lock:
                self.bg_jobs[job_id] = proc
            return {"status": "running", "job_id": job_id, "pid": proc.pid, "cwd": str(self.cwd)}

        # 4. Foreground execution with timeout + cooperative Esc cancellation
        try:
            proc = subprocess.Popen(
                cmd,
                shell=True,
                cwd=str(self.cwd),
                env=self.env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8", errors="replace",
            )
            deadline = time.monotonic() + max(1, timeout)
            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    return {
                        "error": "Command interrupted via Esc; shell session remains consistent.",
                        "error_type": "interrupted",
                        "cwd": str(self.cwd),
                    }
                if time.monotonic() >= deadline:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    return {"error": f"Command timed out after {timeout} seconds.", "error_type": "timeout"}
                time.sleep(0.03)

            out, err = proc.communicate()
            stdout = redact_secrets(out[-8000:] if len(out) > 8000 else out)
            stderr = redact_secrets(err[-3000:] if len(err) > 3000 else err)
            return {
                "cwd": str(self.cwd),
                "exit_code": proc.returncode,
                "stdout": stdout,
                "stderr": stderr,
            }
        except Exception as e:
            return {"error": f"Shell execution failed: {e}", "error_type": "execution_error"}

    def bash_output(self, job_id: str) -> dict:
        with self._lock:
            proc = self.bg_jobs.get(job_id)
        if not proc:
            return {"error": f"Unknown background job: {job_id}", "error_type": "not_found"}

        poll = proc.poll()
        if poll is None:
            return {"job_id": job_id, "status": "running", "pid": proc.pid}

        out, err = proc.communicate()
        with self._lock:
            self.bg_jobs.pop(job_id, None)
        return {
            "job_id": job_id,
            "status": "exited",
            "exit_code": poll,
            "stdout": redact_secrets(out[-5000:]),
            "stderr": redact_secrets(err[-2000:]),
        }

    def kill_shell(self, job_id: str) -> dict:
        with self._lock:
            proc = self.bg_jobs.pop(job_id, None)
        if not proc:
            return {"error": f"Unknown background job: {job_id}", "error_type": "not_found"}
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
        return {"status": "terminated", "job_id": job_id}


def run_shell(
    command: str,
    timeout: int = 30,
    background: bool = False,
    cancel_event: threading.Event | None = None,
) -> dict:
    """FR-02: Persistent shell keeping cwd & env across calls, supporting timeouts, background jobs, and Esc cancel."""
    global _CURRENT_CWD
    # Sync module-level globals (supporting test monkeypatching of WORKSPACE_ROOT / _CURRENT_CWD)
    session = ShellSession(root=WORKSPACE_ROOT)
    session.cwd = _CURRENT_CWD
    session.env = _CURRENT_ENV
    session.bg_jobs = _BG_JOBS
    res = session.run(command=command, timeout=timeout, background=background, cancel_event=cancel_event)
    _CURRENT_CWD = session.cwd
    return res


def bash_output(job_id: str) -> dict:
    """Check status and read output of a background shell job."""
    proc = _BG_JOBS.get(job_id)
    if not proc:
        return {"error": f"Unknown background job: {job_id}"}

    poll = proc.poll()
    if poll is None:
        return {"job_id": job_id, "status": "running", "pid": proc.pid}

    out, err = proc.communicate()
    del _BG_JOBS[job_id]
    return {
        "job_id": job_id,
        "status": "exited",
        "exit_code": poll,
        "stdout": redact_secrets(out[-5000:]),
        "stderr": redact_secrets(err[-2000:]),
    }


def kill_shell(job_id: str) -> dict:
    """Terminate a running background job cleanly."""
    proc = _BG_JOBS.pop(job_id, None)
    if not proc:
        return {"error": f"Unknown background job: {job_id}"}
    proc.terminate()
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
    return {"status": "terminated", "job_id": job_id}
