import json
from typing import Callable
from forge.tools.file_tools import read_file, write_file, edit_file
from forge.tools.search_tools import glob_files, grep_search
from forge.tools.shell_tool import run_shell
from forge.orchestrator.subagents import run_subagent
from forge.policy.permissions import PermissionEngine

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read a file with line numbers. Always call this before Edit or Write.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read"},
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
            "description": "Create a new file or overwrite an existing file (must Read first if it exists).",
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
            "description": "Search for a text or regex pattern inside files.",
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
            "name": "Bash",
            "description": "Run a shell command in the project workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer", "default": 30},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Delegate",
            "description": "Spawn an isolated CrewAI subagent ('explorer', 'planner', or 'reviewer') to investigate code, plan changes, or audit security.",
            "parameters": {
                "type": "object",
                "properties": {
                    "role_type": {
                        "type": "string",
                        "enum": ["explorer", "planner", "reviewer"],
                        "description": "Type of subagent to spawn",
                    },
                    "task_description": {
                        "type": "string",
                        "description": "Detailed task instructions for the subagent",
                    },
                },
                "required": ["role_type", "task_description"],
            },
        },
    },
]

TOOL_MAP: dict[str, Callable] = {
    "Read": read_file,
    "Write": write_file,
    "Edit": edit_file,
    "Glob": glob_files,
    "Grep": grep_search,
    "Bash": run_shell,
    "Delegate": run_subagent,
}

permission_engine = PermissionEngine()


def execute_tool(name: str, arguments_json: str) -> str:
    func = TOOL_MAP.get(name)
    if not func:
        return json.dumps({"error": f"Unknown tool: {name}"})
    try:
        args = json.loads(arguments_json) if arguments_json else {}
    except Exception as e:
        return json.dumps({"error": f"Invalid JSON arguments: {e}"})

    # Delegate subagent is read-only, so auto-allow; others go through PermissionEngine
    if name != "Delegate":
        allowed, reason = permission_engine.check(name, args)
        if not allowed:
            return json.dumps({"error": reason})

    try:
        result = func(**args)
        return json.dumps(result)
    except Exception as e:
        return json.dumps({"error": f"Tool execution failed: {e}"})