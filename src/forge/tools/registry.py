import json
import os
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.request
import webbrowser
from typing import Callable
from urllib.parse import urlparse
import jsonschema
from forge.tools.file_tools import read_file, write_file, edit_file, multi_edit_file
from forge.tools.search_tools import glob_files, grep_search
from forge.tools.shell_tool import run_shell, bash_output, kill_shell
from forge.tools.web_and_todo_tools import web_fetch, todo_write, todo_read
from forge.tools.mcp_bridge import call_mcp_tool, get_mcp_tool_schemas
from forge.orchestrator.subagents import run_subagent, run_parallel_subagents
from forge.sandbox.worktrees import run_parallel_worktree_tasks
from forge.orchestrator.verify import run_self_verification, git_safe_commit
from forge.context.indexer import code_search
from forge.context.loader import truncate_tool_output, read_archived_output
from forge.context.skills import load_skill
from forge.memory.store import remember_fact, recall_facts
from forge.policy.permissions import PermissionEngine
from forge.policy.plan_mode import submit_plan
from forge.policy.hooks import run_hooks

permission_engine = PermissionEngine()


def _submit_plan_wrapper(title: str, steps: list[str]) -> dict:
    return submit_plan(title=title, steps=steps, permission_engine=permission_engine)


def _parallel_worktrees_wrapper(tasks: list[dict]) -> dict:
    return run_parallel_worktree_tasks(
        tasks=tasks,
        worker_fn=lambda task_description, workdir: run_subagent("implementer", task_description, workdir=workdir),
    )


def _terminate_listener_on_port(port: int) -> None:
    """Terminate any stale local process listening on `port` before starting a new preview server."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.25):
            pass
    except OSError:
        return

    my_pid = os.getpid()
    killed = False
    if os.name == "nt":
        try:
            res = subprocess.run(
                ["netstat", "-ano", "-p", "tcp"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=5,
            )
            pids: set[int] = set()
            port_tok = f":{port}"
            for line in res.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[1].endswith(port_tok) and parts[3].upper() == "LISTENING":
                    if parts[4].isdigit():
                        pid = int(parts[4])
                        if pid > 0 and pid != my_pid:
                            pids.add(pid)
            for pid in pids:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=5,
                )
                killed = True
        except Exception:
            pass
    else:
        try:
            lsof_bin = shutil.which("lsof")
            if lsof_bin:
                res = subprocess.run(
                    [lsof_bin, "-ti", f"tcp:{port}", "-sTCP:LISTEN"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                for tok in res.stdout.split():
                    if tok.isdigit():
                        pid = int(tok)
                        if pid > 0 and pid != my_pid:
                            os.kill(pid, signal.SIGTERM)
                            killed = True
        except Exception:
            pass
    if killed:
        time.sleep(0.3)


def preview_web_app(
    command: str,
    url: str = "http://127.0.0.1:8000",
    wait_seconds: int = 10,
) -> dict:
    """Start a local web dev server in the background, poll until reachable, and open the browser."""
    import forge.sandbox.guard as guard
    from forge.tools.shell_tool import _normalize_windows_command, _terminate_process_tree

    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or host not in ("127.0.0.1", "localhost", "0.0.0.0", "::1"):
        return {
            "error": f"Blocked: PreviewWebApp only supports local HTTP/HTTPS URLs, got '{url}'.",
            "error_type": "security_error",
        }

    port = parsed.port or (443 if parsed.scheme == "https" else 8000)
    _terminate_listener_on_port(port)

    root = guard.WORKSPACE_ROOT
    cmd = _normalize_windows_command(command.strip(), root)
    env = guard.build_non_interactive_env()
    existing_pp = env.get("PYTHONPATH", "").strip()
    env["PYTHONPATH"] = f".{os.pathsep}{existing_pp}" if existing_pp else "."

    popen_kwargs: dict = {
        "shell": True,
        "cwd": str(root),
        "env": env,
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_CONSOLE", 0x00000010)
    else:
        popen_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
    except Exception as e:
        return {"error": f"Failed to launch preview server: {e}", "error_type": "launch_error"}

    deadline = time.monotonic() + max(1, int(wait_seconds))
    while True:
        if proc.poll() is not None:
            return {
                "error": f"Preview server exited early with code {proc.returncode} before {url} became reachable.",
                "error_type": "server_exited",
                "exit_code": proc.returncode,
                "url": url,
            }
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                status = getattr(resp, "status", None)
                if status is None and hasattr(resp, "getcode"):
                    status = resp.getcode()
                if status is None or (200 <= int(status) < 400):
                    webbrowser.open(url)
                    return {"status": "running", "url": url, "pid": proc.pid}
        except Exception:
            if time.monotonic() >= deadline:
                break
            time.sleep(0.5)

    _terminate_process_tree(proc)
    return {
        "error": f"Preview server did not respond at {url} within {wait_seconds}s.",
        "error_type": "preview_timeout",
        "url": url,
    }


BASE_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read a file (code lines, .ipynb notebooks, or image metadata). Always Read before Edit/Write.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Create a new file or overwrite an existing file (must Read first if existing).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Edit",
            "description": "Replace an exact unique string in a file (must Read first).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "MultiEdit",
            "description": "Atomically apply multiple unique string replacements to a single file (all-or-nothing).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_string": {"type": "string"},
                                "new_string": {"type": "string"},
                            },
                            "required": ["old_string", "new_string"],
                        },
                    },
                },
                "required": ["path", "edits"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Glob",
            "description": "Find files matching a glob pattern (e.g., '**/*.py').",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "default": "."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Grep",
            "description": "Ripgrep-backed regex search across files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "default": "."},
                    "file_glob": {"type": "string", "default": "*"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "CodeSearch",
            "description": "Fast (<300ms) incremental symbol definition, usage, and semantic lookup.",
            "parameters": {
                "type": "object",
                "properties": {"symbol": {"type": "string"}},
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Run a shell command in persistent cwd/env, optionally as a background job.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer", "default": 30},
                    "background": {"type": "boolean", "default": False},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "BashOutput",
            "description": "Read status and output of a background shell job.",
            "parameters": {
                "type": "object",
                "properties": {"job_id": {"type": "string"}},
                "required": ["job_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "KillShell",
            "description": "Terminate a running background shell job.",
            "parameters": {
                "type": "object",
                "properties": {"job_id": {"type": "string"}},
                "required": ["job_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "WebFetch",
            "description": "Fetch web documentation from allowlisted domains.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "TodoWrite",
            "description": "Update the live tracked task checklist.",
            "parameters": {
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "content": {"type": "string"},
                                "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                            },
                            "required": ["content", "status"],
                        },
                    }
                },
                "required": ["todos"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "TodoRead",
            "description": "Read the current tracked task checklist.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "SubmitPlan",
            "description": "Submit a structured execution plan for user approval (FR-05 Plan Mode).",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "steps": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "steps"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Delegate",
            "description": "Spawn a specialized CrewAI subagent ('explorer', 'architect', 'implementer', 'tester', 'reviewer', 'security_auditor').",
            "parameters": {
                "type": "object",
                "properties": {
                    "role_type": {
                        "type": "string",
                        "enum": ["explorer", "architect", "implementer", "tester", "reviewer", "security_auditor"],
                    },
                    "task_description": {"type": "string"},
                },
                "required": ["role_type", "task_description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "DelegateParallel",
            "description": "Run multiple isolated analysis subagents concurrently.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subtasks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "role_type": {"type": "string"},
                                "task_description": {"type": "string"},
                            },
                            "required": ["role_type", "task_description"],
                        },
                    }
                },
                "required": ["subtasks"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ParallelWorktreeEdit",
            "description": "Run parallel Implementer subagents in isolated git worktrees and auto-merge results (FR-07).",
            "parameters": {
                "type": "object",
                "properties": {
                    "tasks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "task_description": {"type": "string"},
                            },
                            "required": ["task_description"],
                        },
                    }
                },
                "required": ["tasks"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "VerifyProject",
            "description": (
                "Auto-detect stack (Python uv/.venv/python -m pytest with PYTHONPATH=., Node npm, Rust cargo, Go) "
                "from workspace root, run build/lint/type-check/test suites, and capture git diff evidence (FR-13)."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "PreviewWebApp",
            "description": "Launch a local web dev server in the background, wait until the URL responds, and open it in the user's default browser.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "url": {"type": "string", "default": "http://127.0.0.1:8000"},
                    "wait_seconds": {"type": "integer", "default": 10},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "GitCommit",
            "description": "Safely create a branch and commit changes with a descriptive message (never force-pushes).",
            "parameters": {
                "type": "object",
                "properties": {
                    "commit_message": {"type": "string"},
                    "branch_name": {"type": "string"},
                },
                "required": ["commit_message"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Remember",
            "description": "Persist a cross-session project memory fact.",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}, "value": {"type": "string"}},
                "required": ["key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Recall",
            "description": "Query saved persistent project memories.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string", "default": ""}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ReadOutput",
            "description": "Retrieve the full archived output of a truncated tool result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "output_id": {"type": "string"},
                    "start_char": {"type": "integer", "default": 0},
                    "length": {"type": "integer", "default": 8000},
                },
                "required": ["output_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "UseSkill",
            "description": "Lazily load full instructions for an available skill by name (FR-16).",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
]


def get_all_tool_schemas() -> list[dict]:
    return BASE_TOOL_SCHEMAS + get_mcp_tool_schemas()


TOOL_MAP: dict[str, Callable] = {
    "Read": read_file,
    "Write": write_file,
    "Edit": edit_file,
    "MultiEdit": multi_edit_file,
    "Glob": glob_files,
    "Grep": grep_search,
    "CodeSearch": code_search,
    "Bash": run_shell,
    "BashOutput": bash_output,
    "KillShell": kill_shell,
    "WebFetch": web_fetch,
    "TodoWrite": todo_write,
    "TodoRead": todo_read,
    "SubmitPlan": _submit_plan_wrapper,
    "Delegate": run_subagent,
    "DelegateParallel": run_parallel_subagents,
    "ParallelWorktreeEdit": _parallel_worktrees_wrapper,
    "VerifyProject": run_self_verification,
    "PreviewWebApp": preview_web_app,
    "GitCommit": git_safe_commit,
    "Remember": remember_fact,
    "Recall": recall_facts,
    "ReadOutput": read_archived_output,
    "UseSkill": load_skill,
}

AUTO_SAFE_TOOLS = {
    "Delegate", "DelegateParallel", "Recall", "CodeSearch",
    "TodoWrite", "TodoRead", "SubmitPlan", "ReadOutput", "UseSkill",
}

_SCHEMA_INDEX: dict[str, dict] = {
    s["function"]["name"]: s["function"]["parameters"] for s in BASE_TOOL_SCHEMAS
}
_READ_OUTPUT_LOCK = threading.Lock()
_SEEN_READ_OUTPUT_IDS: set[str] = set()


def validate_tool_args(name: str, args: dict) -> str | None:
    """Validate tool call arguments against JSONSchema before dispatch."""
    schema = _SCHEMA_INDEX.get(name)
    if schema is None:
        for s in get_mcp_tool_schemas():
            if s["function"]["name"] == name:
                schema = s["function"]["parameters"]
                break
    if schema is None:
        return None
    try:
        jsonschema.validate(instance=args, schema=schema)
        return None
    except jsonschema.ValidationError as e:
        return f"Schema validation error for '{name}': {e.message}"


def execute_tool(
    name: str,
    arguments_json: str,
    cancel_event: threading.Event | None = None,
) -> str:
    t0 = time.perf_counter()
    if cancel_event is not None and cancel_event.is_set():
        return json.dumps({"error": "Tool call skipped due to Esc interrupt.", "error_type": "interrupted"})

    try:
        args = json.loads(arguments_json) if arguments_json else {}
        if not isinstance(args, dict):
            return json.dumps({"error": "Tool arguments must decode to a JSON object.", "error_type": "validation_error"})
    except Exception as e:
        return json.dumps({"error": f"Invalid JSON arguments: {e}", "error_type": "validation_error"})

    if not name.startswith("mcp__") and name not in TOOL_MAP:
        return json.dumps({"error": f"Unknown tool: {name}", "error_type": "unknown_tool"})

    if val_err := validate_tool_args(name, args):
        return json.dumps({"error": val_err, "error_type": "schema_validation_error"})

    if name == "ReadOutput":
        oid = str(args.get("output_id") or "").strip()
        with _READ_OUTPUT_LOCK:
            if oid in _SEEN_READ_OUTPUT_IDS:
                return json.dumps(
                    {
                        "error": "LOOP_BREAKER_TRIGGERED",
                        "error_type": "duplicate_read_output",
                        "directive": (
                            f"Stop repeating ReadOutput on {oid}. "
                            "Proceed immediately to the next step."
                        ),
                    }
                )
            _SEEN_READ_OUTPUT_IDS.add(oid)

    # 1. Permission Engine Check (applies to built-in AND mcp__server__tool)
    if name not in AUTO_SAFE_TOOLS:
        allowed, reason = permission_engine.check(name, args)
        if not allowed:
            return json.dumps({"error": reason, "error_type": "permission_denied"})

    # 2. PreToolUse Hook (Exit code 2 blocks action and feeds stderr back to model)
    hook_ok, hook_msg = run_hooks("PreToolUse", {"tool_name": name, "arguments": args})
    if not hook_ok:
        return json.dumps({"error": f"PreToolUse Hook Blocked: {hook_msg}", "error_type": "hook_blocked"})

    # 3. Dispatch Tool
    dispatch_ms = round((time.perf_counter() - t0) * 1000, 2)
    try:
        if name.startswith("mcp__"):
            result = call_mcp_tool(name, args)
        else:
            func = TOOL_MAP[name]
            if name == "Bash":
                result = func(cancel_event=cancel_event, **args)
            else:
                result = func(**args)

        if isinstance(result, dict):
            result.setdefault("_dispatch_overhead_ms", dispatch_ms)
        serialized = json.dumps(result)
        run_hooks("PostToolUse", {"tool_name": name, "arguments": args, "result_preview": serialized[:500]})
        return truncate_tool_output(serialized)
    except Exception as e:
        return json.dumps({"error": f"Tool execution failed: {e}", "error_type": "execution_error"})
