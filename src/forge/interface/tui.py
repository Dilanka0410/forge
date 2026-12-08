import json
import threading
import time
from contextlib import contextmanager
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.text import Text
from forge.tools.web_and_todo_tools import todo_read


def format_tool_label(tool: str, arguments: str | dict | None = None) -> str:
    """Format a descriptive tool label including the primary target argument."""
    args: dict = {}
    if isinstance(arguments, dict):
        args = arguments
    elif isinstance(arguments, str) and arguments.strip():
        try:
            parsed = json.loads(arguments)
            if isinstance(parsed, dict):
                args = parsed
        except Exception:
            pass

    if tool in ("Write", "Edit", "MultiEdit", "Read") and args.get("path"):
        return f"{tool}({args['path']})"
    if tool == "Bash" and args.get("command"):
        cmd = " ".join(str(args["command"]).split())
        if len(cmd) > 55:
            cmd = cmd[:52] + "..."
        return f"Bash({cmd})"
    if tool == "PreviewWebApp":
        url = args.get("url") or "http://127.0.0.1:8000"
        return f"PreviewWebApp({url})"
    if tool in ("Glob", "Grep", "CodeSearch"):
        target = args.get("pattern") or args.get("symbol") or args.get("query")
        if target:
            val = str(target)
            return f"{tool}({val[:40] + '...' if len(val) > 40 else val})"
    return tool


def _summarize_tool_result(tool: str, result_preview: str) -> str:
    """Extract a crisp 1-2 line preview from a tool result payload."""
    raw = (result_preview or "").strip()
    if not raw:
        return ""
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            if data.get("error"):
                return f"Error: {str(data['error']).splitlines()[0][:140]}"
            if tool == "VerifyProject":
                results = data.get("results") or []
                if results:
                    last = results[-1]
                    out = str(last.get("output") or "").strip().splitlines()
                    summary = " | ".join(line.strip() for line in out[-2:] if line.strip())
                    return summary[:160] or f"Verification {data.get('status', 'done')}"
                return f"Verification {data.get('status', 'done')}"
            if tool == "PreviewWebApp" and data.get("url"):
                return f"Server running at {data['url']}"
            if tool in ("Write", "Edit", "MultiEdit"):
                warn = data.get("warning")
                path = data.get("path", "")
                if warn:
                    return str(warn).splitlines()[0][:160]
                return f"Saved {path}" if path else "Saved file"
            if tool == "Bash":
                out_txt = str(data.get("stdout") or data.get("stderr") or "").strip()
                if out_txt:
                    lines = [ln.strip() for ln in out_txt.splitlines() if ln.strip()]
                    return "\n".join(lines[:2])[:160]
                return f"exit_code={data.get('exit_code', 0)}"
    except Exception:
        pass
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    return "\n".join(lines[:2])[:160]


@contextmanager
def _suppress_crewai_flow_console():
    """Mute CrewAI Flow console banners while Rich Live owns the terminal."""
    tui_token = None
    suppress_token = None
    try:
        from crewai.events.listeners.tracing.utils import set_tui_mode
        tui_token = set_tui_mode(True)
    except Exception:
        pass
    try:
        from crewai_core.printer import set_suppress_console_output
        suppress_token = set_suppress_console_output(True)
    except Exception:
        pass
    try:
        yield
    finally:
        if suppress_token is not None:
            try:
                from crewai_core.printer import _suppress_console_output
                _suppress_console_output.reset(suppress_token)
            except Exception:
                pass
        if tui_token is not None:
            try:
                from crewai.events.listeners.tracing.utils import _tui_mode
                _tui_mode.reset(tui_token)
            except Exception:
                pass


def _short_model_name(model: str) -> str:
    """Display short model name in TUI footer (e.g. gemini/gemini-2.5-flash -> gemini-2.5-flash)."""
    clean = (model or "").strip()
    if "/" in clean:
        return clean.split("/", 1)[1]
    return clean


class StreamingTUI:
    """Layer 1: Rich Live streaming TUI with bounded height, live header, and cyan/dim styling."""

    def __init__(self, console: Console | None = None, refresh_hz: int = 30, active_model: str = ""):
        self.console = console or Console()
        self.refresh_hz = max(1, refresh_hz)
        self._lock = threading.Lock()
        self._assistant_buf: list[str] = []
        self._active_tools: list[str] = []
        self._status_line: str = "Thinking..."
        self._live: Live | None = None
        self._start_time: float | None = None
        self._step: int = 0
        self._max_steps: int = 40
        self._phase: str = "Coding"
        self._tokens: int = 0
        self._cost_usd: float = 0.0
        self._model: str = active_model
        self._latest_output: str = ""
        self._touched_files: list[str] = []
        self._preview_url: str = ""
        self._verified_passed: bool = False
        self._completed_summary: dict | None = None

    def set_active_model(self, model: str) -> None:
        with self._lock:
            self._model = model

    def _update_phase_for_tool(self, tool: str, arguments: str | dict | None = None) -> None:
        if tool == "VerifyProject":
            self._phase = "Verifying"
        elif tool == "PreviewWebApp":
            self._phase = "Previewing"
        elif tool == "Bash":
            arg_s = str(arguments or "").lower()
            if any(k in arg_s for k in ("pytest", "ruff", "mypy", "test", "build", "tsc")):
                self._phase = "Verifying"
            else:
                self._phase = "Coding"
        elif tool in ("Write", "Edit", "MultiEdit", "Read", "Glob", "Grep"):
            self._phase = "Coding"

    def on_event(self, event_type: str, payload: dict) -> None:
        with self._lock:
            if "tokens" in payload:
                self._tokens = int(payload.get("tokens") or 0)
            if "cost_usd" in payload:
                self._cost_usd = float(payload.get("cost_usd") or 0.0)
            if payload.get("model"):
                self._model = str(payload.get("model"))
            if "step" in payload:
                self._step = int(payload.get("step") or self._step)
            if "max_steps" in payload:
                self._max_steps = int(payload.get("max_steps") or self._max_steps)

            if event_type == "step_start":
                self._latest_output = ""
                self._status_line = f"Step {self._step}/{self._max_steps}..."
            elif event_type == "llm_usage":
                pass
            elif event_type == "assistant_delta":
                self._latest_output = ""
                self._assistant_buf.append(payload.get("delta", ""))
                self._status_line = "Streaming response..."
            elif event_type == "tool_call":
                tool = payload.get("tool", "")
                args = payload.get("arguments")
                self._update_phase_for_tool(tool, args)
                label = format_tool_label(tool, args)
                self._active_tools.append(f"▶ {label}")
                self._status_line = f"Running {label}..."
            elif event_type == "tool_result":
                tool = payload.get("tool", "")
                args = payload.get("arguments")
                label = format_tool_label(tool, args)
                preview = str(payload.get("result_preview") or "")
                is_err = '"error"' in preview[:120] or '"all_passed": false' in preview.lower()
                marker = "✖" if is_err else "✔"
                target_prefix = f"▶ {label}"
                for idx in range(len(self._active_tools) - 1, -1, -1):
                    if self._active_tools[idx] == target_prefix:
                        self._active_tools[idx] = f"{marker} {label}"
                        break
                else:
                    self._active_tools.append(f"{marker} {label}")

                summary = _summarize_tool_result(tool, preview)
                if summary:
                    self._latest_output = summary
                if not is_err:
                    if tool in ("Write", "Edit", "MultiEdit") and "(" in label and label.endswith(")"):
                        fpath = label[len(tool) + 1 : -1]
                        if fpath and fpath not in self._touched_files:
                            self._touched_files.append(fpath)
                    elif tool == "VerifyProject":
                        self._verified_passed = True
                    elif tool == "PreviewWebApp" and "(" in label and label.endswith(")"):
                        self._preview_url = label[len(tool) + 1 : -1]
            elif event_type == "compaction":
                self._status_line = "Compacted context..."
            elif event_type == "verification":
                self._phase = "Verifying"
                st = payload.get("status", "done")
                self._status_line = f"Verification: {st}"
                if payload.get("all_passed") is True:
                    self._verified_passed = True
            elif event_type == "turn_interrupted":
                self._completed_summary = None
                self._phase = "Coding"
                self._active_tools.clear()
                self._status_line = "Interrupted."
            elif event_type == "turn_complete":
                self._completed_summary = dict(payload)
                self._status_line = "Completed"

            if self._live is not None:
                self._live.update(self.render_panel())

    def _build_todo_lines(self) -> list[str]:
        todos = todo_read().get("todos", [])
        if todos:
            phase_order = {"Coding": 0, "Verifying": 1, "Previewing": 2}
            cur_rank = phase_order.get(self._phase, 0)
            lines: list[str] = []
            for idx, t in enumerate(todos[-4:]):
                status = t.get("status", "pending")
                content = str(t.get("content", ""))
                if self._step > 0 and status == "pending":
                    if self._completed_summary is not None:
                        status = "completed"
                    elif self._verified_passed and any(k in content.lower() for k in ("code", "write", "build", "verify", "test")):
                        status = "completed"
                    elif idx == min(cur_rank, len(todos[-4:]) - 1):
                        status = "in_progress"
                icon = "✔" if status == "completed" else ("▶" if status == "in_progress" else "○")
                lines.append(f"  {icon} {content}")
            return lines

        if self._step <= 0:
            return []

        done_all = self._completed_summary is not None
        coding_icon = "✔" if (done_all or self._verified_passed or self._phase in ("Verifying", "Previewing")) else "▶"
        verify_icon = "✔" if (done_all or self._verified_passed) else ("▶" if self._phase == "Verifying" else "○")
        preview_icon = "✔" if (done_all and self._preview_url) else ("▶" if self._phase == "Previewing" else "○")
        return [
            f"  {coding_icon} Coding & dependencies",
            f"  {verify_icon} VerifyProject tests",
            f"  {preview_icon} Live preview",
        ]

    def render_panel(self, cost_usd: float | None = None, tokens: int | None = None) -> Panel:
        eff_cost = self._cost_usd if cost_usd is None else cost_usd
        eff_tokens = self._tokens if tokens is None else tokens
        elapsed = int(max(0.0, time.monotonic() - self._start_time)) if self._start_time is not None else 0

        todo_lines = self._build_todo_lines()
        tool_text = "\n".join(self._active_tools[-4:]) or "  (none)"
        max_body_lines = max(4, (getattr(self.console, "height", 24) or 24) - 16)
        stream_txt = "".join(self._assistant_buf)[-1200:]
        raw_body = self._latest_output or stream_txt or "(awaiting response...)"
        body = "\n".join(raw_body.splitlines()[-max_body_lines:])

        header = (
            f"Step {self._step}/{self._max_steps} • {elapsed}s • Phase: {self._phase} | Esc to interrupt"
        )
        parts = [
            Text(header, style="cyan"),
            Text(f"\nTools:\n{tool_text}", style="dim"),
        ]
        if todo_lines:
            parts.append(Text("\nTodos:\n" + "\n".join(todo_lines), style="cyan"))
        parts.append(Text(f"\nOutput:\n{body}", style="dim"))
        subtitle = (
            f"[dim]Model: {_short_model_name(self._model)} | Tokens: {eff_tokens} | Cost: ${eff_cost:.5f}[/dim]"
            if self._model
            else f"[dim]Tokens: {eff_tokens} | Cost: ${eff_cost:.5f}[/dim]"
        )
        return Panel(
            Group(*parts),
            title="[bold cyan]FORGE Live Session[/bold cyan]",
            subtitle=subtitle,
            border_style="cyan",
        )

    def _render_completion_panel(self, summary: dict, elapsed_s: float) -> Panel:
        steps = summary.get("steps", self._step)
        max_steps = summary.get("max_steps", self._max_steps)
        tokens = summary.get("tokens", self._tokens)
        cost_usd = float(summary.get("cost_usd", self._cost_usd) or 0.0)
        files = summary.get("files") or self._touched_files
        preview_url = summary.get("preview_url") or self._preview_url

        lines = [
            f"Time: {elapsed_s:.1f}s  |  Steps: {steps}/{max_steps}  |  Tokens: {tokens} (${cost_usd:.5f})",
            f"Files modified ({len(files)}): {', '.join(files[:8]) if files else 'None'}",
        ]
        if preview_url:
            lines.append(f"Preview URL: {preview_url}")
        return Panel(
            Text("\n".join(lines), style="white"),
            title="[bold green]✅ FORGE Task Completed[/bold green]",
            border_style="green",
        )

    def run_with_live(self, fn):
        """Execute a turn while updating the terminal UI without flooding the console."""
        with self._lock:
            self._assistant_buf.clear()
            self._active_tools.clear()
            self._status_line = "Starting turn..."
            self._start_time = time.monotonic()
            self._step = 0
            self._phase = "Coding"
            self._latest_output = ""
            self._touched_files.clear()
            self._preview_url = ""
            self._verified_passed = False
            self._completed_summary = None

        stop_ticker = threading.Event()
        interrupted = False

        def _tick() -> None:
            while not stop_ticker.wait(0.5):
                with self._lock:
                    if self._live is not None:
                        self._live.update(self.render_panel())

        ticker = threading.Thread(target=_tick, daemon=True)
        result = ""
        with _suppress_crewai_flow_console():
            with Live(
                self.render_panel(),
                console=self.console,
                refresh_per_second=self.refresh_hz,
                vertical_overflow="ellipsis",
                transient=True,
                redirect_stdout=True,
                redirect_stderr=True,
            ) as live:
                with self._lock:
                    self._live = live
                ticker.start()
                try:
                    result = fn()
                except BaseException:
                    interrupted = True
                    raise
                finally:
                    stop_ticker.set()
                    ticker.join(timeout=1.0)
                    with self._lock:
                        self._live = None
                        self._phase = "Coding"
                        self._step = 0
                        self._active_tools.clear()
                        if interrupted:
                            self._completed_summary = None
                            self._status_line = "Interrupted."

        if not interrupted and self._completed_summary is not None:
            elapsed_s = max(0.0, time.monotonic() - (self._start_time or time.monotonic()))
            self.console.bell()
            self.console.print(self._render_completion_panel(self._completed_summary, elapsed_s))
        return result
