import subprocess
from pathlib import Path
from forge.sandbox.guard import WORKSPACE_ROOT

_CURRENT_CWD: Path = WORKSPACE_ROOT


def run_shell(command: str, timeout: int = 30) -> dict:
    """Terminal command එකක් run කරලා stdout, stderr, exit_code return කරනවා."""
    global _CURRENT_CWD
    cmd = command.strip()

    if cmd.startswith("cd ") and "&&" not in cmd and ";" not in cmd:
        target = cmd[3:].strip().strip('"').strip("'")
        new_dir = (_CURRENT_CWD / target).resolve()
        if new_dir != WORKSPACE_ROOT and WORKSPACE_ROOT not in new_dir.parents:
            return {"error": f"Sandbox Blocked: Cannot cd outside workspace ({WORKSPACE_ROOT})."}
        if new_dir.is_dir():
            _CURRENT_CWD = new_dir
            return {"stdout": f"Changed directory to {_CURRENT_CWD}", "stderr": "", "exit_code": 0}
        return {"error": f"Directory not found: {target}"}

    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=str(_CURRENT_CWD),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        stdout = proc.stdout[-6000:] if len(proc.stdout) > 6000 else proc.stdout
        stderr = proc.stderr[-2000:] if len(proc.stderr) > 2000 else proc.stderr
        return {
            "cwd": str(_CURRENT_CWD),
            "exit_code": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
        }
    except subprocess.TimeoutExpired:
        return {"error": f"Command timed out after {timeout} seconds."}
    except Exception as e:
        return {"error": f"Shell execution failed: {e}"}