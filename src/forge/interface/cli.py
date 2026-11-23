import typer
from rich.console import Console

app = typer.Typer(help="FORGE - Agentic AI Coding CLI")
console = Console()


@app.command()
def main(
    prompt: str | None = typer.Argument(None, help="Goal in natural language"),
    headless: bool = typer.Option(False, "-p", "--print", help="Run in headless/CI mode"),
    resume: bool = typer.Option(False, "--resume", help="Resume last crashed session"),
):
    """Start FORGE in interactive TUI or headless mode."""
    if headless:
        if not prompt:
            console.print("[red]Error: -p mode requires a prompt.[/red]")
            raise typer.Exit(code=2)
        console.print(f"[cyan][HEADLESS][/cyan] Running goal: {prompt}")
        return

    if resume:
        console.print("[yellow]Resuming previous session...[/yellow]")
        return

    console.print("[bold green]FORGE Interactive Mode[/bold green] (Type 'exit' to quit)")
    if prompt:
        console.print(f"[bold]Initial goal:[/bold] {prompt}")


if __name__ == "__main__":
    app()