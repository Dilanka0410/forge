import os
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml
from crewai import Agent, Task, Crew, LLM
from crewai.tools import tool
from forge.tools.file_tools import read_file, write_file, edit_file
from forge.tools.search_tools import glob_files, grep_search
from forge.tools.shell_tool import ShellSession, run_shell
from forge.policy.hooks import run_hooks
from forge.state.telemetry import trace_span, emit_telemetry, append_transcript

AGENTS_DIR = Path(".forge/agents")

DEFAULT_AGENT_SPECS = {
    "explorer.md": """---
name: explorer
role: Codebase Explorer Subagent
model: openai/gpt-4o-mini
tools: [Read, Glob, Grep]
---
You are an expert codebase investigator. Quickly locate files, trace symbol usages, and summarize exact findings without modifying any files.
""",
    "architect.md": """---
name: architect
role: Software Architect Subagent
model: openai/gpt-4o-mini
tools: [Read, Glob, Grep]
---
You are a principal software architect. Inspect the repository structure and design a clean, modular, step-by-step implementation plan.
""",
    "implementer.md": """---
name: implementer
role: Senior Implementer Subagent
model: openai/gpt-4o-mini
tools: [Read, Write, Edit, Glob, Grep]
---
You are a senior software engineer. Read target files carefully and apply clean, well-typed code edits to complete your assigned module.
""",
    "tester.md": """---
name: tester
role: QA & Test Engineer Subagent
model: openai/gpt-4o-mini
tools: [Read, Write, Edit, Glob, Grep, Bash]
---
You are a test automation engineer. Write thorough unit/integration tests and execute pytest to verify behavior.
""",
    "reviewer.md": """---
name: reviewer
role: Code Reviewer Subagent
model: openai/gpt-4o-mini
tools: [Read, Glob, Grep]
---
You are a strict principal code reviewer. Check diffs and modules for bugs, edge cases, maintainability, and adherence to project standards.
""",
    "security_auditor.md": """---
name: security_auditor
role: Application Security Auditor Subagent
model: openai/gpt-4o-mini
tools: [Read, Glob, Grep]
---
You are an offensive security auditor. Inspect code for injection flaws, path traversal, secret leaks, and unsafe shell invocations.
""",
}


def ensure_default_agents() -> None:
    """FR-06: Ship 6+ Markdown subagent definitions with YAML frontmatter in .forge/agents/*.md."""
    AGENTS_DIR.mkdir(parents=True, exist_ok=True)
    for fname, content in DEFAULT_AGENT_SPECS.items():
        fpath = AGENTS_DIR / fname
        if not fpath.exists():
            fpath.write_text(content.strip() + "\n", encoding="utf-8")


def load_agent_configs() -> dict[str, dict]:
    ensure_default_agents()
    configs: dict[str, dict] = {}
    for md_file in sorted(AGENTS_DIR.glob("*.md")):
        raw = md_file.read_text(encoding="utf-8")
        if raw.startswith("---"):
            parts = raw.split("---", 2)
            if len(parts) == 3:
                meta = yaml.safe_load(parts[1]) or {}
                body = parts[2].strip()
                name = str(meta.get("name", md_file.stem)).lower()
                configs[name] = {
                    "name": name,
                    "role": meta.get("role", f"{name.title()} Subagent"),
                    "model": meta.get("model", "openai/gpt-4o-mini"),
                    "tools": meta.get("tools", ["Read", "Glob", "Grep"]),
                    "prompt": body,
                }
    return configs


# Default workspace-bound CrewAI tools (used when workdir is None)
@tool("Read")
def crew_read(path: str, start_line: int = 1, end_line: int | None = None) -> str:
    """Read a file inside the workspace with line numbers."""
    return json.dumps(read_file(path=path, start_line=start_line, end_line=end_line))


@tool("Glob")
def crew_glob(pattern: str, path: str = ".") -> str:
    """Find files matching a glob pattern."""
    return json.dumps(glob_files(pattern=pattern, path=path))


@tool("Grep")
def crew_grep(pattern: str, path: str = ".", file_glob: str = "*") -> str:
    """Search for a regex pattern in project files."""
    return json.dumps(grep_search(pattern=pattern, path=path, file_glob=file_glob))


@tool("Write")
def crew_write(path: str, content: str) -> str:
    """Create or overwrite a file (must Read first if existing)."""
    return json.dumps(write_file(path=path, content=content))


@tool("Edit")
def crew_edit(path: str, old_string: str, new_string: str) -> str:
    """Replace an exact unique string in a file (must Read first)."""
    return json.dumps(edit_file(path=path, old_string=old_string, new_string=new_string))


@tool("Bash")
def crew_bash(command: str, timeout: int = 30) -> str:
    """Run a shell command in the workspace."""
    return json.dumps(run_shell(command=command, timeout=timeout))


CREW_TOOL_REGISTRY = {
    "Read": crew_read,
    "Glob": crew_glob,
    "Grep": crew_grep,
    "Write": crew_write,
    "Edit": crew_edit,
    "Bash": crew_bash,
}


def _build_workdir_tool_registry(workdir: Path) -> dict:
    """Create isolated, workdir-scoped CrewAI tools for parallel git worktree subagents."""
    local_hashes: dict[str, str] = {}
    local_shell = ShellSession(root=workdir)

    @tool("Read")
    def wt_read(path: str, start_line: int = 1, end_line: int | None = None) -> str:
        """Read a file inside the assigned worktree with line numbers."""
        return json.dumps(read_file(path=path, start_line=start_line, end_line=end_line, root=workdir, read_cache=local_hashes))

    @tool("Glob")
    def wt_glob(pattern: str, path: str = ".") -> str:
        """Find files matching a glob pattern inside the assigned worktree."""
        return json.dumps(glob_files(pattern=pattern, path=path, root=workdir))

    @tool("Grep")
    def wt_grep(pattern: str, path: str = ".", file_glob: str = "*") -> str:
        """Search for a regex pattern inside the assigned worktree."""
        return json.dumps(grep_search(pattern=pattern, path=path, file_glob=file_glob, root=workdir))

    @tool("Write")
    def wt_write(path: str, content: str) -> str:
        """Create or overwrite a file inside the assigned worktree."""
        return json.dumps(write_file(path=path, content=content, root=workdir, read_cache=local_hashes))

    @tool("Edit")
    def wt_edit(path: str, old_string: str, new_string: str) -> str:
        """Replace an exact unique string in a file inside the assigned worktree."""
        return json.dumps(edit_file(path=path, old_string=old_string, new_string=new_string, root=workdir, read_cache=local_hashes))

    @tool("Bash")
    def wt_bash(command: str, timeout: int = 30) -> str:
        """Run a shell command inside the assigned worktree."""
        return json.dumps(local_shell.run(command=command, timeout=timeout))

    return {
        "Read": wt_read,
        "Glob": wt_glob,
        "Grep": wt_grep,
        "Write": wt_write,
        "Edit": wt_edit,
        "Bash": wt_bash,
    }


def run_subagent(role_type: str, task_description: str, workdir: Path | None = None) -> dict:
    """FR-06: Spawn an isolated CrewAI subagent loaded from .forge/agents/*.md."""
    configs = load_agent_configs()
    cfg = configs.get(role_type.lower(), configs.get("explorer"))
    registry = _build_workdir_tool_registry(workdir) if workdir is not None else CREW_TOOL_REGISTRY
    selected_tools = [registry[t] for t in cfg["tools"] if t in registry]

    full_task = task_description
    if workdir:
        full_task = f"[Working Directory: {workdir}]\n{task_description}"

    models_to_try = [cfg["model"], "groq/llama-3.3-70b-versatile"]
    last_err = "Unknown error"

    with trace_span("forge.subagent", {"role": cfg["name"], "workdir": str(workdir or "")}):
        for model_name in models_to_try:
            try:
                llm = LLM(model=model_name, temperature=0.1)
                subagent = Agent(
                    role=cfg["role"],
                    goal=cfg["prompt"],
                    backstory=cfg["prompt"],
                    tools=selected_tools,
                    llm=llm,
                    verbose=False,
                    allow_delegation=False,
                )
                task = Task(
                    description=full_task,
                    expected_output="A concise, evidence-backed summary report with exact file paths and changes.",
                    agent=subagent,
                )
                crew = Crew(agents=[subagent], tasks=[task], verbose=False)
                result = str(crew.kickoff())
                run_hooks("SubagentStop", {"role": cfg["name"], "status": "completed"})
                emit_telemetry("subagent", {"role": cfg["name"], "model": model_name, "status": "completed"})
                append_transcript("subagent", {"role": cfg["name"], "model": model_name, "status": "completed"})
                return {"role": cfg["role"], "model": model_name, "report": result}
            except Exception as e:
                last_err = str(e)
                continue

        run_hooks("SubagentStop", {"role": cfg["name"], "status": "failed", "error": last_err})
        emit_telemetry("subagent", {"role": cfg["name"], "status": "failed", "error": last_err})
        return {"error": f"Subagent '{role_type}' failed: {last_err}"}


def run_parallel_subagents(subtasks: list[dict]) -> dict:
    """FR-06: Execute up to N read-only/analysis subagents concurrently in isolated contexts."""
    with ThreadPoolExecutor(max_workers=min(6, max(1, len(subtasks)))) as pool:
        futures = [
            pool.submit(run_subagent, item.get("role_type", "explorer"), item.get("task_description", ""))
            for item in subtasks
        ]
        reports = [f.result() for f in futures]
    return {"count": len(reports), "reports": reports}
