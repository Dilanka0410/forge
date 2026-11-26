from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from forge.policy.permissions import PermissionMode
from forge.tools.web_and_todo_tools import todo_write

console = Console()
PLAN_FILE = Path(".forge/current_plan.md")


def submit_plan(title: str, steps: list[str], permission_engine) -> dict:
    """FR-05: Written plan එක user ට පෙන්නලා Approve / Edit / Reject කරලා live to-do list එකක් හදනවා."""
    PLAN_FILE.parent.mkdir(parents=True, exist_ok=True)
    md_lines = [f"# Plan: {title}", ""] + [f"{i}. {s}" for i, s in enumerate(steps, start=1)]
    plan_text = "\n".join(md_lines)
    PLAN_FILE.write_text(plan_text, encoding="utf-8")

    console.print(Panel(plan_text, title="[bold yellow]Proposed Execution Plan (FR-05)[/bold yellow]", border_style="yellow"))
    choice = console.input("Plan Action — (a)pprove / (e)dit / (r)eject: ").strip().lower()

    if choice == "r":
        return {"status": "rejected", "message": "User rejected the plan. Do not modify any files; ask how to revise."}

    if choice == "e":
        console.print("[yellow]Enter revised steps separated by ';' (semicolon):[/yellow]")
        edited_raw = console.input("> ").strip()
        if edited_raw:
            steps = [s.strip() for s in edited_raw.split(";") if s.strip()]
            PLAN_FILE.write_text("\n".join([f"# Plan: {title}", ""] + [f"{i}. {s}" for i, s in enumerate(steps, start=1)]), encoding="utf-8")

    # Approve: Convert plan steps into live tracked Todo list & unlock edits
    todos = [{"id": str(i), "content": step, "status": "pending"} for i, step in enumerate(steps, start=1)]
    todo_write(todos)

    if permission_engine.mode == PermissionMode.PLAN:
        permission_engine.set_mode(PermissionMode.ACCEPT_EDITS)
        console.print("[green]Plan approved! Mode switched from 'plan' to 'accept-edits'.[/green]")

    return {
        "status": "approved",
        "approved_steps": steps,
        "message": "Plan approved and loaded into TodoWrite. Execute step-by-step and update TodoWrite as you complete each step.",
    }
