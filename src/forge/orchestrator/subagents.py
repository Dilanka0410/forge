import os
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

import json
from crewai import Agent, Task, Crew, LLM
from crewai.tools import tool
from forge.tools.file_tools import read_file
from forge.tools.search_tools import glob_files, grep_search


@tool("Read")
def crew_read(path: str, start_line: int = 1, end_line: int | None = None) -> str:
    """Read a file inside the project workspace with line numbers."""
    return json.dumps(read_file(path=path, start_line=start_line, end_line=end_line))


@tool("Glob")
def crew_glob(pattern: str, path: str = ".") -> str:
    """Find files matching a glob pattern inside the project workspace."""
    return json.dumps(glob_files(pattern=pattern, path=path))


@tool("Grep")
def crew_grep(pattern: str, path: str = ".", file_glob: str = "*") -> str:
    """Search for a text or regex pattern inside project files."""
    return json.dumps(grep_search(pattern=pattern, path=path, file_glob=file_glob))


ROLE_CONFIGS = {
    "explorer": {
        "role": "Codebase Explorer Subagent",
        "goal": "Quickly locate relevant files, trace symbol usages, and summarize findings concisely.",
        "backstory": "You are an expert code investigator. Use Glob, Grep, and Read to gather exact facts without modifying any files.",
    },
    "planner": {
        "role": "Software Architect & Planner Subagent",
        "goal": "Analyze the codebase and design a clear, step-by-step implementation plan.",
        "backstory": "You are a senior systems architect. Inspect existing modules and produce an actionable file-by-file plan.",
    },
    "reviewer": {
        "role": "Code & Security Reviewer Subagent",
        "goal": "Audit code for bugs, security risks, edge cases, and missing requirements.",
        "backstory": "You are a strict principal engineer reviewing code quality, error handling, and security boundaries.",
    },
}


def run_subagent(role_type: str, task_description: str) -> dict:
    """CrewAI isolated subagent එකක් spawn කරලා task එක run කරනවා (FR-07)."""
    config = ROLE_CONFIGS.get(role_type.lower(), ROLE_CONFIGS["explorer"])
    last_err = "Unknown error"

    for model_name in ("openai/gpt-4o-mini", "groq/llama-3.3-70b-versatile"):
        try:
            llm = LLM(model=model_name, temperature=0.1)
            subagent = Agent(
                role=config["role"],
                goal=config["goal"],
                backstory=config["backstory"],
                tools=[crew_read, crew_glob, crew_grep],
                llm=llm,
                verbose=False,
                allow_delegation=False,
            )
            task = Task(
                description=task_description,
                expected_output="A concise, structured technical report with exact file paths and line references.",
                agent=subagent,
            )
            crew = Crew(agents=[subagent], tasks=[task], verbose=False)
            result = crew.kickoff()
            return {"role": config["role"], "report": str(result)}
        except Exception as e:
            last_err = str(e)
            continue

    return {"error": f"Subagent execution failed: {last_err}"}