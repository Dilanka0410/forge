from dotenv import load_dotenv
load_dotenv()

import typer
from rich.console import Console
from forge.orchestrator.router import ModelRouter, BudgetExceededError
from forge.orchestrator.loop import AgentLoop
from forge.policy.permissions import PermissionMode
from forge.tools.registry import permission_engine
from forge.context.loader import compact_messages
from forge.state.session import load_last_session
from forge.state.checkpoints import rewind_last

app = typer.Typer(help="FORGE - Agentic AI Coding CLI")
console = Console()

DEFAULT_MODELS = [
    "openai/gpt-4o-mini",
    "groq/llama-3.3-70b-versatile",
]


def handle_slash_command(cmd: str, router: ModelRouter, agent: AgentLoop) -> bool:
    """Slash commands (/cost, /compact, /rewind, /mode) handle කරනවා."""
    if cmd == "/cost":
        console.print(
            f"[yellow]Tokens: {router.total_tokens} | "
            f"Cost: ${router.total_cost_usd:.5f} / ${router.budget_cap_usd:.2f}[/yellow]"
        )
        return True

    if cmd == "/compact":
        agent.messages = compact_messages(agent.messages, router)
        console.print(f"[green]Session compacted to {len(agent.messages)} messages.[/green]")
        return True

    if cmd == "/rewind":
        console.print(f"[green]{rewind_last()}[/green]")
        return True

    if cmd.startswith("/mode"):
        parts = cmd.split()
        if len(parts) == 2 and parts[1] in [m.value for m in PermissionMode]:
            permission_engine.mode = PermissionMode(parts[1])
            console.print(f"[green]Permission mode switched to: {permission_engine.mode.value}[/green]")
        else:
            console.print(
                f"[yellow]Current mode: {permission_engine.mode.value} | "
                f"Options: ask, accept-edits, plan, bypass[/yellow]"
            )
        return True

    return False


@app.command()
def main(
    prompt: str | None = typer.Argument(None, help="Goal in natural language"),
    headless: bool = typer.Option(False, "-p", "--print", help="Run in headless/CI mode"),
    resume: bool = typer.Option(False, "--resume", help="Resume last saved session"),
):
    router = ModelRouter(models=DEFAULT_MODELS, budget_cap_usd=0.60)
    agent = AgentLoop(router=router)

    if resume:
        saved = load_last_session()
        if saved:
            agent.messages = saved["messages"]
            router.total_cost_usd = saved.get("total_cost_usd", 0.0)
            router.total_tokens = saved.get("total_tokens", 0)
            console.print(
                f"[green]Resumed previous session ({len(agent.messages)} messages, "
                f"${router.total_cost_usd:.5f} spent).[/green]"
            )
        else:
            console.print("[yellow]No previous session found. Starting fresh.[/yellow]")

    if headless:
        if not prompt:
            console.print("[red]Error: -p mode requires a prompt.[/red]")
            raise typer.Exit(code=2)
        permission_engine.mode = PermissionMode.BYPASS
        reply = agent.run_turn(prompt)
        console.print(reply)
        return

    # CLI argument එකක් විදිහට කෙලින්ම slash command එකක් දුන්නොත් (උදා: uv run forge /rewind)
    if prompt and prompt.strip().startswith("/"):
        if handle_slash_command(prompt.strip(), router, agent):
            return

    console.print(
        "[bold green]FORGE Interactive Mode[/bold green] "
        "(Commands: '/mode', '/cost', '/compact', '/rewind', 'exit')"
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
            if handle_slash_command(user_input, router, agent):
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