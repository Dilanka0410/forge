import os
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path
from forge.sandbox.guard import WORKSPACE_ROOT, build_non_interactive_env, redact_secrets

_CURRENT_CWD: Path = WORKSPACE_ROOT
_CURRENT_ENV: dict[str, str] = build_non_interactive_env()
_BG_JOBS: dict[str, subprocess.Popen] = {}

_ACTIVATE_RE = re.compile(
    r"^(?:call\s+|source\s+|\.\s+)?['\"]?([^\s'\"]*?(?:Scripts|bin)[\\/]+activate(?:\.bat|\.ps1)?)['\"]?$",
    re.IGNORECASE,
)


def _terminate_process_tree(proc: subprocess.Popen) -> None:
    """Terminate a subprocess and any child processes cleanly across Windows/POSIX."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=5,
            )
        except Exception:
            pass
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()


def _normalize_windows_command(cmd: str, cwd: Path) -> str:
    """Convert forward slashes in a leading relative executable path on Windows cmd.exe."""
    if os.name != "nt" or not cmd or cmd[0] in ('"', "'", "/"):
        return cmd
    head, sep, tail = cmd.partition(" ")
    if "/" not in head or "://" in head:
        return cmd
    candidate = head.replace("/", "\\")
    probe = cwd / candidate
    if probe.exists() or probe.with_suffix(".exe").exists() or probe.with_suffix(".cmd").exists() or probe.with_suffix(".bat").exists():
        return f"{candidate}{sep}{tail}" if sep else candidate
    return cmd


class ShellSession:
    """Isolated persistent shell session keeping cwd, env, background jobs, and cancellation support."""

    def __init__(self, root: Path | None = None):
        self.root = (root or WORKSPACE_ROOT).resolve()
        self.cwd = self.root
        self.env = build_non_interactive_env()
        self.bg_jobs: dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()

    def _activate_venv(self, activate_arg: str) -> dict:
        raw = activate_arg.strip().strip('"').strip("'")
        script_path = (self.cwd / raw).resolve()
        if script_path != self.root and self.root not in script_path.parents:
            return {"error": f"Sandbox Blocked: Cannot activate venv outside workspace ({self.root}).", "error_type": "permission_denied"}
        bin_dir = script_path.parent
        venv_dir = bin_dir.parent
        # On Windows, map POSIX-style `source .venv/bin/activate` to `.venv/Scripts` when present.
        if os.name == "nt" and bin_dir.name == "bin" and (venv_dir / "Scripts").is_dir():
            bin_dir = venv_dir / "Scripts"
        if not venv_dir.is_dir() or not bin_dir.is_dir():
            return {"error": f"Virtual environment not found: {activate_arg}", "error_type": "file_not_found"}
        self.env["VIRTUAL_ENV"] = str(venv_dir)
        self.env.pop("PYTHONHOME", None)
        path_key = "Path" if ("Path" in self.env and "PATH" not in self.env) else "PATH"
        cur_path = self.env.get(path_key, "")
        entries = [p for p in cur_path.split(os.pathsep) if p]
        if str(bin_dir) not in entries:
            self.env[path_key] = f"{bin_dir}{os.pathsep}{cur_path}" if cur_path else str(bin_dir)
        return {"stdout": f"Activated virtual environment: {venv_dir}", "stderr": "", "exit_code": 0}

    def run(
        self,
        command: str,
        timeout: int = 30,
        background: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> dict:
        cmd = command.strip()

        # 1. Persistent 'cd' handling (simple or standalone, including Windows 'cd /d')
        if cmd.lower().startswith("cd ") and "&&" not in cmd and ";" not in cmd and "\n" not in cmd:
            target = cmd[3:].strip()
            if target.lower().startswith("/d "):
                target = target[3:].strip()
            target = target.strip('"').strip("'")
            new_dir = (self.cwd / target).resolve()
            if new_dir != self.root and self.root not in new_dir.parents:
                return {"error": f"Sandbox Blocked: Cannot cd outside workspace ({self.root}).", "error_type": "permission_denied"}
            if new_dir.is_dir():
                self.cwd = new_dir
                return {"stdout": f"Changed directory to {self.cwd}", "stderr": "", "exit_code": 0}
            return {"error": f"Directory not found: {target}", "error_type": "file_not_found"}

        # 2. Persistent virtual environment activation (.venv\Scripts\activate, source .venv/bin/activate)
        if "&&" not in cmd and ";" not in cmd and "\n" not in cmd:
            act_match = _ACTIVATE_RE.match(cmd)
            if act_match:
                return self._activate_venv(act_match.group(1))

        # 3. Persistent environment variable setting (export KEY=VAL or $env:KEY="VAL" or set KEY=VAL)
        env_match = re.match(r"^(?:export\s+|\$env:|set\s+)([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", cmd)
        if env_match and "&&" not in cmd and ";" not in cmd and "\n" not in cmd:
            k, v = env_match.group(1), env_match.group(2).strip().strip('"').strip("'")
            self.env[k] = v
            return {"stdout": f"Set environment variable {k}", "stderr": "", "exit_code": 0}

        exec_cmd = _normalize_windows_command(cmd, self.cwd)

        # 4. Background job execution
        if background:
            job_id = f"job_{uuid.uuid4().hex[:6]}"
            proc = subprocess.Popen(
                exec_cmd,
                shell=True,
                cwd=str(self.cwd),
                env=self.env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8", errors="replace",
            )
            with self._lock:
                self.bg_jobs[job_id] = proc
            return {"status": "running", "job_id": job_id, "pid": proc.pid, "cwd": str(self.cwd)}

        # 5. Foreground execution with non-blocking pipe drain, timeout & cooperative Esc cancellation
        try:
            proc = subprocess.Popen(
                exec_cmd,
                shell=True,
                cwd=str(self.cwd),
                env=self.env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8", errors="replace",
            )
            out_chunks: list[str] = []
            err_chunks: list[str] = []

            def _drain(stream, bucket: list[str]) -> None:
                if stream is None:
                    return
                try:
                    bucket.append(stream.read())
                except Exception:
                    pass

            t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
            t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
            t_out.start()
            t_err.start()

            deadline = time.monotonic() + max(1, timeout)
            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    _terminate_process_tree(proc)
                    t_out.join(timeout=1)
                    t_err.join(timeout=1)
                    return {
                        "error": "Command interrupted via Esc; shell session remains consistent.",
                        "error_type": "interrupted",
                        "cwd": str(self.cwd),
                    }
                if time.monotonic() >= deadline:
                    _terminate_process_tree(proc)
                    t_out.join(timeout=1)
                    t_err.join(timeout=1)
                    return {"error": f"Command timed out after {timeout} seconds.", "error_type": "timeout"}
                time.sleep(0.03)

            t_out.join(timeout=2)
            t_err.join(timeout=2)
            out = "".join(out_chunks)
            err = "".join(err_chunks)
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
        _terminate_process_tree(proc)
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
    _terminate_process_tree(proc)
    return {"status": "terminated", "job_id": job_id}
