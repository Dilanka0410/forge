from dotenv import load_dotenv
load_dotenv()

import typer
from rich.console import Console
from forge.orchestrator.router import ModelRouter, BudgetExceededError
from forge.orchestrator.loop import AgentLoop
from forge.policy.permissions import PermissionMode
from forge.tools.registry import permission_engine

app = typer.Typer(help="FORGE - Agentic AI Coding CLI")
console = Console()

DEFAULT_MODELS = [
    "openai/gpt-4o-mini",
    "groq/llama-3.3-70b-versatile",
]


@app.command()
def main(
    prompt: str | None = typer.Argument(None, help="Goal in natural language"),
    headless: bool = typer.Option(False, "-p", "--print", help="Run in headless/CI mode"),
    resume: bool = typer.Option(False, "--resume", help="Resume last crashed session"),
):
    router = ModelRouter(models=DEFAULT_MODELS, budget_cap_usd=0.60)
    agent = AgentLoop(router=router)

    if headless:
        if not prompt:
            console.print("[red]Error: -p mode requires a prompt.[/red]")
            raise typer.Exit(code=2)
        permission_engine.mode = PermissionMode.BYPASS
        reply = agent.run_turn(prompt)
        console.print(reply)
        return

    console.print(
        "[bold green]FORGE Interactive Mode[/bold green] "
        "(Commands: '/mode', '/cost', 'exit')"
    )

    if prompt:
        console.print(f"\n[bold cyan]You:[/bold cyan] {prompt}")
        console.print(f"[bold green]FORGE:[/bold green] {agent.run_turn(prompt)}")

    while True:
        try:
            user_input = console.input("\n[bold cyan]You > [/bold cyan]").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                break
            if user_input == "/cost":
                console.print(
                    f"[yellow]Tokens: {router.total_tokens} | "
                    f"Cost: ${router.total_cost_usd:.5f} / ${router.budget_cap_usd:.2f}[/yellow]"
                )
                continue
            if user_input.startswith("/mode"):
                parts = user_input.split()
                if len(parts) == 2 and parts[1] in [m.value for m in PermissionMode]:
                    permission_engine.mode = PermissionMode(parts[1])
                    console.print(f"[green]Permission mode switched to: {permission_engine.mode.value}[/green]")
                else:
                    console.print(
                        f"[yellow]Current mode: {permission_engine.mode.value} | "
                        f"Options: ask, accept-edits, plan, bypass[/yellow]"
                    )
                continue

            reply = agent.run_turn(user_input)
            console.print(f"\n[bold green]FORGE:[/bold green] {reply}")
        except BudgetExceededError as e:
            console.print(f"[red]{e}[/red]")
            break
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted. Type 'exit' to quit.[/yellow]")


if __name__ == "__main__":
    app()