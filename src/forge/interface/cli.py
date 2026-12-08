from forge.config import (
    PROVIDER_CATALOG,
    clean_env_value,
    get_configured_providers,
    get_provider_key,
    get_startup_models,
    has_any_api_key,
    infer_provider_from_model,
    is_cross_provider_fallback_enabled,
    is_forge_model_ready,
    load_forge_env,
    mask_api_key,
    remove_provider_key,
    save_active_model,
    save_provider_key,
    set_active_model,
    set_env_var_in_file,
    set_provider_api_key,
)

load_forge_env()

import builtins
import json
import logging
import os
import sys
from pathlib import Path
import typer
from rich.console import Console
from rich.prompt import Prompt
from forge.orchestrator.router import ModelRouter, BudgetExceededError
from forge.orchestrator.loop import AgentLoop
from forge.orchestrator.verify import run_self_verification
from forge.policy.permissions import PermissionMode
from forge.policy.hooks import run_hooks
from forge.tools.registry import permission_engine
from forge.tools.mcp_bridge import start_forge_mcp_server, load_mcp_config
from forge.context.loader import compact_messages, append_remember_rule
from forge.context.skills import load_skill, list_skill_frontmatters
from forge.state.session import load_last_session
from forge.state.checkpoints import rewind_last
from forge.state.telemetry import replay_transcript
from forge.interface.tui import StreamingTUI
from forge.interface.jsonrpc import JsonRpcServer
from forge.interface.dashboard import start_dashboard

app = typer.Typer(help="FORGE - Autonomous Multi-Agent Software Engineering CLI")
console = Console()
_ORIGINAL_INPUT = builtins.input
_ORIGINAL_PROMPT_ASK_FUNC = getattr(Prompt.ask, "__func__", Prompt.ask)

DEFAULT_MODELS = [
    "gemini/gemini-3.5-flash-lite",
]


def prompt_masked_secret(
    prompt_label: str,
    active_console: Console | None = None,
) -> str:
    """Prompt for a secret showing `*` per character in interactive TTYs, safe in non-TTY/tests."""
    if builtins.input is not _ORIGINAL_INPUT:
        return builtins.input(prompt_label)
    if getattr(Prompt.ask, "__func__", Prompt.ask) is not _ORIGINAL_PROMPT_ASK_FUNC:
        clean_label = prompt_label.rstrip().rstrip(":")
        return Prompt.ask(
            clean_label,
            default="",
            password=True,
            show_default=False,
            console=active_console or console,
        )
    if not (sys.stdin and sys.stdin.isatty()):
        return builtins.input(prompt_label)

    sys.stdout.write(prompt_label)
    sys.stdout.flush()
    buf: list[str] = []

    if os.name == "nt":
        import msvcrt

        while True:
            ch = msvcrt.getwch()
            if ch in ("\r", "\n"):
                sys.stdout.write("\n")
                sys.stdout.flush()
                return "".join(buf)
            if ch == "\x03":
                sys.stdout.write("\n")
                sys.stdout.flush()
                raise KeyboardInterrupt
            if ch in ("\x08", "\x7f"):
                if buf:
                    buf.pop()
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
                continue
            if ch in ("\x00", "\xe0"):
                msvcrt.getwch()
                continue
            if ch and ch.isprintable():
                buf.extend(ch)
                sys.stdout.write("*" * len(ch))
                sys.stdout.flush()
    else:
        import termios
        import tty

        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            while True:
                ch = sys.stdin.read(1)
                if not ch or ch in ("\r", "\n"):
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                    return "".join(buf)
                if ch == "\x03":
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                    raise KeyboardInterrupt
                if ch in ("\x08", "\x7f"):
                    if buf:
                        buf.pop()
                        sys.stdout.write("\b \b")
                        sys.stdout.flush()
                    continue
                if ch == "\x1b":
                    continue
                if ch and ch.isprintable():
                    buf.extend(ch)
                    sys.stdout.write("*" * len(ch))
                    sys.stdout.flush()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def load_custom_slash_command(raw_input: str) -> str | None:
    """FR-16: Load .forge/commands/*.md (project or user) and substitute $ARGUMENTS."""
    parts = raw_input[1:].split(" ", 1)
    cmd_name = parts[0].strip()
    args = parts[1].strip() if len(parts) > 1 else ""
    for base in (Path(".forge/commands"), Path.home() / ".forge" / "commands"):
        cmd_file = base / f"{cmd_name}.md"
        if cmd_file.is_file():
            template = cmd_file.read_text(encoding="utf-8")
            rendered = template.replace("$ARGUMENTS", args)
            for idx, arg in enumerate(args.split(), start=1):
                rendered = rendered.replace(f"${idx}", arg)
            return rendered
    return None


def _prompt_provider_api_key(
    prov_key: str,
    info: dict,
    active_console: Console,
    env_path: Path | None = None,
) -> bool:
    """Prompt for provider API key, accepting any non-empty trimmed key string."""
    existing = get_provider_key(prov_key)
    if existing:
        active_console.print(f"  Existing {info['env']}: [dim]{mask_api_key(existing)}[/dim]")
        new_key = clean_env_value(
            prompt_masked_secret(
                "Press Enter to keep existing key, or paste a new API key to replace: ",
                active_console=active_console,
            )
        )
        if new_key:
            save_provider_key(prov_key, new_key, env_path=env_path)
        return True

    entered = clean_env_value(
        prompt_masked_secret(
            f"Enter your {info['label']} API key: ",
            active_console=active_console,
        )
    )
    if not entered:
        active_console.print("[yellow]API key not provided; setup cancelled.[/yellow]")
        return False
    save_provider_key(prov_key, entered, env_path=env_path)
    return True


def run_model_setup_wizard(
    router: ModelRouter,
    active_console: Console | None = None,
    env_path: Path | None = None,
    allow_resume: bool = False,
) -> str | None:
    """Interactive Provider -> API Key -> Model selection wizard (6 options + fast resume)."""
    c = active_console or console
    providers = list(PROVIDER_CATALOG.items())
    saved_model, can_resume = is_forge_model_ready()

    c.print("\n[bold cyan]FORGE Provider & Model Setup[/bold cyan]")
    if allow_resume and can_resume:
        c.print(
            f"[bold green]Current model: {saved_model}[/bold green] "
            "— Press Enter to start immediately, or pick a number (1-6) to switch:"
        )
    for idx, (_key, info) in enumerate(providers, start=1):
        c.print(f"  {idx}. {info['label']}")
    c.print("  6. Custom Model (Any LiteLLM ID)")

    try:
        if allow_resume and can_resume:
            while True:
                p_choice = clean_env_value(
                    Prompt.ask(
                        "Select provider (1-6, or Enter to resume)",
                        default="",
                        show_default=False,
                        console=c,
                    )
                )
                if p_choice == "":
                    active = save_active_model(saved_model, router=router, env_path=env_path)
                    c.print(f"[green]✔ Active model: {active}[/green]")
                    return active
                if p_choice in ("1", "2", "3", "4", "5", "6"):
                    break
                c.print("[yellow]Please press Enter or choose 1-6.[/yellow]")
        else:
            p_choice = Prompt.ask(
                "Select provider",
                choices=["1", "2", "3", "4", "5", "6"],
                default="1",
                console=c,
            )

        if p_choice == "6":
            selected_model = clean_env_value(
                Prompt.ask(
                    "Enter LiteLLM model ID (e.g. openrouter/..., mistral/..., gemini/...)",
                    console=c,
                )
            )
            if not selected_model:
                c.print("[yellow]Model ID not provided; setup cancelled.[/yellow]")
                return None
            env_var_name = clean_env_value(
                Prompt.ask(
                    "Optional API key env var name (e.g. OPENROUTER_API_KEY, Enter to skip)",
                    default="",
                    show_default=False,
                    console=c,
                )
            )
            if env_var_name:
                api_val = clean_env_value(
                    prompt_masked_secret(
                        f"Enter value for {env_var_name} (Enter to skip): ",
                        active_console=c,
                    )
                )
                if api_val:
                    set_env_var_in_file(env_var_name, api_val, env_path=env_path)
            inferred = infer_provider_from_model(selected_model) or "custom"
            active = save_active_model(selected_model, router=router, env_path=env_path, provider=inferred)
            c.print(f"[green]✔ Active Provider: Custom ({inferred}) | Model: {active}[/green]")
            return active

        prov_key, info = providers[int(p_choice) - 1]

        if info["env"] is not None:
            if not _prompt_provider_api_key(prov_key, info, active_console=c, env_path=env_path):
                return None

        models = list(info["models"])
        c.print(f"\n[cyan]Available {info['label']} models:[/cyan]")
        for idx, model_id in enumerate(models, start=1):
            c.print(f"  {idx}. {model_id}")
        custom_idx = len(models) + 1
        c.print(f"  {custom_idx}. Custom model string")

        m_choice = Prompt.ask(
            "Select model",
            choices=[str(i) for i in range(1, custom_idx + 1)],
            default="1",
            console=c,
        )
        if int(m_choice) <= len(models):
            selected_model = models[int(m_choice) - 1]
        else:
            selected_model = clean_env_value(
                Prompt.ask("Enter custom model ID", default=models[0], console=c)
            )

        active = save_active_model(selected_model, router=router, env_path=env_path, provider=prov_key)
        c.print(f"[green]✔ Active Provider: {info['label']} | Model: {active}[/green]")
        return active
    except (EOFError, KeyboardInterrupt):
        c.print("\n[yellow]Setup cancelled.[/yellow]")
        return None


def handle_slash_command(cmd: str, router: ModelRouter, agent: AgentLoop) -> bool:
    cmd = (cmd or "").strip()
    if cmd == "/cost":
        hit_pct = round(router.cache_tracker.cache_hit_rate * 100, 1)
        console.print(
            f"[yellow]Tokens: {router.total_tokens} | "
            f"Cost: ${router.total_cost_usd:.5f} / ${router.budget_cap_usd:.2f} | "
            f"Prompt Cache Hit: {hit_pct}%[/yellow]"
        )
        return True

    if cmd == "/compact":
        agent.messages = compact_messages(agent.messages, router)
        console.print(f"[green]Session compacted to {len(agent.messages)} messages.[/green]")
        return True

    if cmd.startswith("/rewind"):
        parts = cmd.split()
        target_turn = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else None
        msg, restored_msgs = rewind_last(target_turn=target_turn)
        if restored_msgs is not None:
            agent.messages = restored_msgs
        console.print(f"[green]{msg}[/green]")
        return True

    if cmd.startswith("/remember"):
        rule = cmd[len("/remember"):].strip()
        if not rule:
            console.print("[yellow]Usage: /remember <rule or project convention>[/yellow]")
        else:
            console.print(f"[green]{append_remember_rule(rule)}[/green]")
        return True

    if cmd == "/verify":
        report = run_self_verification()
        console.print_json(json.dumps(report))
        return True

    if cmd == "/mcp":
        servers = load_mcp_config()
        console.print(f"[cyan]Configured MCP Servers: {list(servers.keys()) or 'None'}[/cyan]")
        return True

    if cmd == "/plan":
        permission_engine.set_mode(PermissionMode.PLAN)
        console.print("[green]Entered Plan Mode (read-only exploration until plan approval).[/green]")
        return True

    if cmd.startswith("/skill"):
        parts = cmd.split(maxsplit=1)
        if len(parts) == 1:
            skills = list_skill_frontmatters()
            console.print(f"[cyan]Available Skills: {[s['name'] for s in skills] or 'None'}[/cyan]")
        else:
            res = load_skill(parts[1])
            console.print_json(json.dumps(res))
        return True

    if cmd == "/key" or cmd.startswith("/key "):
        parts = cmd.split(maxsplit=2)
        if len(parts) == 1 or (len(parts) == 2 and parts[1].lower() == "status"):
            active = getattr(router, "active_model", None) or (router.models[0] if router.models else "none")
            console.print(f"[cyan]Active Model: {active}[/cyan]")
            for info in get_configured_providers():
                status_str = info["masked"] if info["configured"] else "(not set)"
                console.print(f"  - {info['provider']} ({info['env_var']}): {status_str}")
            console.print("  - ollama (local): no key required (use '/model ollama' or '/model ollama/<name>')")
            return True
        if len(parts) == 3 and parts[1].lower() in ("remove", "clear", "delete"):
            try:
                env_var, saved_path = remove_provider_key(parts[2])
                console.print(f"[green]Removed {env_var} from os.environ and {saved_path}.[/green]")
            except ValueError as e:
                console.print(f"[red]{e}[/red]")
            return True
        if len(parts) == 3:
            try:
                env_var, default_model, saved_path = set_provider_api_key(parts[1], parts[2])
                active = set_active_model(router, default_model, env_path=saved_path)
                console.print(
                    f"[green]Saved {env_var} ({mask_api_key(parts[2])}) to {saved_path}. "
                    f"Active model switched to: {active}[/green]"
                )
            except ValueError as e:
                console.print(f"[red]{e}[/red]")
            return True
        console.print("[yellow]Usage: /key <provider> <api_key> | /key remove <provider> | /key status[/yellow]")
        return True

    if cmd == "/setup":
        run_model_setup_wizard(router, active_console=console)
        return True

    if cmd == "/model" or cmd.startswith("/model "):
        parts = cmd.split(maxsplit=1)
        if len(parts) == 2 and parts[1].strip():
            try:
                active = set_active_model(router, parts[1].strip())
                console.print(f"[green]Active model switched to: {active}[/green]")
            except ValueError as e:
                console.print(f"[red]{e}[/red]")
        else:
            run_model_setup_wizard(router, active_console=console)
        return True

    if cmd.startswith("/mode"):
        parts = cmd.split()
        if len(parts) == 2 and parts[1] in [m.value for m in PermissionMode]:
            try:
                permission_engine.set_mode(PermissionMode(parts[1]))
                console.print(f"[green]Permission mode switched to: {permission_engine.mode.value}[/green]")
            except PermissionError as e:
                console.print(f"[red]{e}[/red]")
        else:
            console.print(
                f"[yellow]Current mode: {permission_engine.mode.value} | "
                f"Options: ask, accept-edits, autonomous, plan, bypass[/yellow]"
            )
        return True

    return False


@app.command()
def main(
    prompt: str | None = typer.Argument(None, help="Goal in natural language"),
    headless: bool = typer.Option(False, "-p", "--print", help="Run in headless/CI mode"),
    output_format: str = typer.Option("text", "--output-format", help="Output format: text | stream-json"),
    resume: bool = typer.Option(False, "--resume", help="Resume last saved session"),
    mcp_server: bool = typer.Option(False, "--mcp-server", help="Start FORGE as an MCP stdio server"),
    jsonrpc: bool = typer.Option(False, "--jsonrpc", help="Start FORGE as a JSON-RPC 2.0 IDE server over stdio"),
    dashboard: bool = typer.Option(False, "--dashboard", help="Launch live local web control center dashboard"),
    port: int = typer.Option(8765, "--port", "--dashboard-port", help="Port for local web control center dashboard"),
    replay: Path | None = typer.Option(None, "--replay", help="Replay a recorded JSONL transcript"),
):
    if mcp_server:
        start_forge_mcp_server()
        return

    if dashboard:
        console.print(f"[green]Starting FORGE Web Control Center at http://127.0.0.1:{port}[/green]")
        start_dashboard(port=port)
        return

    if replay is not None:
        events = replay_transcript(replay)
        console.print_json(json.dumps({"count": len(events), "events": events}))
        return

    run_hooks("SessionStart", {"headless": headless, "resume": resume, "jsonrpc": jsonrpc})
    logging.getLogger("crewai.flow.runtime").setLevel(logging.CRITICAL)
    stream_json = output_format.lower() == "stream-json"

    router = ModelRouter(
        models=get_startup_models(DEFAULT_MODELS),
        budget_cap_usd=0.60,
        strict_provider=not is_cross_provider_fallback_enabled(),
    )
    agent = AgentLoop(router=router, stream_json=stream_json)

    if resume:
        saved = load_last_session()
        if saved:
            agent.messages = saved["messages"]
            router.total_cost_usd = saved.get("total_cost_usd", 0.0)
            router.total_tokens = saved.get("total_tokens", 0)
            agent.turn_count = saved.get("turn_count", 0)
            saved_mode = saved.get("permission_mode")
            if saved_mode in [m.value for m in PermissionMode]:
                try:
                    permission_engine.set_mode(PermissionMode(saved_mode))
                except PermissionError:
                    pass
            if not stream_json and not jsonrpc:
                console.print(
                    f"[green]Resumed previous session ({len(agent.messages)} messages, "
                    f"${router.total_cost_usd:.5f} spent).[/green]"
                )
        elif not stream_json and not jsonrpc:
            console.print("[yellow]No previous session found. Starting fresh.[/yellow]")

    if jsonrpc:
        permission_engine.headless = True
        JsonRpcServer(router=router, agent=agent).serve()
        return

    # FR-14: Headless / CI mode with structured exit codes (0=ok, 1=error, 2=usage, 3=budget, 4=security)
    if headless:
        if not prompt:
            console.print("[red]Error: -p mode requires a prompt.[/red]")
            raise typer.Exit(code=2)
        permission_engine.headless = True
        try:
            permission_engine.set_mode(PermissionMode.BYPASS)
        except PermissionError:
            permission_engine.set_mode(PermissionMode.ACCEPT_EDITS)

        try:
            if stream_json:
                print(json.dumps({"type": "start", "prompt": prompt}), flush=True)
            reply = agent.run_turn(prompt)
            if stream_json:
                print(
                    json.dumps(
                        {
                            "type": "result",
                            "status": "success",
                            "cost_usd": round(router.total_cost_usd, 6),
                            "tokens": router.total_tokens,
                            "output": reply,
                        }
                    ),
                    flush=True,
                )
            else:
                console.print(reply)
            raise typer.Exit(code=0)
        except BudgetExceededError as e:
            if stream_json:
                print(json.dumps({"type": "error", "code": 3, "message": str(e)}), flush=True)
            raise typer.Exit(code=3)
        except PermissionError as e:
            if stream_json:
                print(json.dumps({"type": "error", "code": 4, "message": str(e)}), flush=True)
            raise typer.Exit(code=4)
        except typer.Exit:
            raise
        except Exception as e:
            if stream_json:
                print(json.dumps({"type": "error", "code": 1, "message": str(e)}), flush=True)
            raise typer.Exit(code=1)

    if prompt and prompt.strip().startswith("/"):
        if handle_slash_command(prompt.strip(), router, agent):
            return

    tui = (
        StreamingTUI(console=console, refresh_hz=30, active_model=getattr(router, "active_model", router.models[0]))
        if (sys.stdout.isatty() and not stream_json)
        else None
    )
    if tui is not None:
        agent.on_event = tui.on_event

    console.print(
        "[bold green]FORGE Interactive Mode[/bold green] "
        "(Commands: '/setup', '/key', '/model', '/mode', '/plan', '/skill', '/remember', '/verify', '/rewind', '/compact', '/cost', 'exit')"
    )
    if sys.stdin and sys.stdin.isatty():
        run_model_setup_wizard(router, active_console=console, allow_resume=True)
    elif not has_any_api_key() and not os.environ.get("FORGE_MODEL", "").strip():
        console.print("[yellow]No API key found. Run '/key gemini <YOUR_KEY>' or '/key openai <YOUR_KEY>' to get started.[/yellow]")

    def _exec_turn(p_text: str) -> str:
        if tui is not None:
            tui.set_active_model(getattr(router, "active_model", router.models[0] if router.models else ""))
            return tui.run_with_live(lambda: agent.run_turn(p_text))
        return agent.run_turn(p_text)

    if prompt:
        console.print(f"\n[bold cyan]You:[/bold cyan] {prompt}")
        try:
            console.print(f"[bold green]FORGE:[/bold green] {_exec_turn(prompt)}")
        except BudgetExceededError as e:
            console.print(f"[red]{e}[/red]")
            return
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")

    while True:
        try:
            user_input = console.input("\n[bold cyan]You > [/bold cyan]")
            user_input = user_input.strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                break
            if user_input.startswith("/"):
                if handle_slash_command(user_input, router, agent):
                    continue
                custom_prompt = load_custom_slash_command(user_input)
                if custom_prompt:
                    user_input = custom_prompt

            reply = _exec_turn(user_input)
            if isinstance(reply, str) and reply.startswith("Interrupted."):
                console.print(f"\n[yellow]{reply}[/yellow]")
            else:
                console.print(f"\n[bold green]FORGE:[/bold green] {reply}")
        except BudgetExceededError as e:
            console.print(f"[red]{e}[/red]")
            break
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted. Type 'exit' to quit.[/yellow]")
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")


if __name__ == "__main__":
    app()
