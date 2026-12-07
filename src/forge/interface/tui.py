import threading
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.text import Text
from forge.tools.web_and_todo_tools import todo_read


class StreamingTUI:
    """Layer 1: Rich Live streaming TUI with bounded height and cyan/dim styling."""

    def __init__(self, console: Console | None = None, refresh_hz: int = 8):
        self.console = console or Console()
        self.refresh_hz = max(1, min(refresh_hz, 8))
        self._lock = threading.Lock()
        self._assistant_buf: list[str] = []
        self._active_tools: list[str] = []
        self._status_line: str = "Thinking..."
        self._live: Live | None = None

    def on_event(self, event_type: str, payload: dict) -> None:
        with self._lock:
            if event_type == "assistant_delta":
                self._assistant_buf.append(payload.get("delta", ""))
                self._status_line = "Streaming response..."
            elif event_type == "tool_call":
                tool = payload.get("tool", "")
                self._active_tools.append(f"▶ {tool}")
                self._status_line = f"Running {tool}..."
            elif event_type == "tool_result":
                tool = payload.get("tool", "")
                self._active_tools.append(f"✔ {tool} done")
            elif event_type == "compaction":
                self._status_line = "Compacted context..."
            elif event_type == "verification":
                self._status_line = f"Verification: {payload.get('status', 'done')}"
            if self._live is not None:
                self._live.update(self.render_panel())

    def render_panel(self, cost_usd: float = 0.0, tokens: int = 0) -> Panel:
        todos = todo_read().get("todos", [])
        todo_lines = [
            f"  {'✔' if t['status'] == 'completed' else ('▶' if t['status'] == 'in_progress' else '○')} {t['content']}"
            for t in todos[-4:]
        ]
        tool_text = "\n".join(self._active_tools[-4:]) or "  (none)"
        max_body_lines = max(4, (getattr(self.console, "height", 24) or 24) - 14)
        raw_body = "".join(self._assistant_buf)[-1200:] or "(awaiting response...)"
        body = "\n".join(raw_body.splitlines()[-max_body_lines:])

        parts = [
            Text(f"Status: {self._status_line} | Esc to interrupt", style="cyan"),
            Text(f"\nTools:\n{tool_text}", style="dim"),
        ]
        if todo_lines:
            parts.append(Text("\nTodos:\n" + "\n".join(todo_lines), style="cyan"))
        parts.append(Text(f"\nOutput:\n{body}", style="dim"))
        return Panel(
            Group(*parts),
            title="[bold cyan]FORGE Live Session[/bold cyan]",
            subtitle=f"[dim]Tokens: {tokens} | Cost: ${cost_usd:.5f}[/dim]",
            border_style="cyan",
        )

    def run_with_live(self, fn):
        """Execute a turn while updating the terminal UI without flooding the console."""
        self._assistant_buf.clear()
        self._active_tools.clear()
        self._status_line = "Starting turn..."
        with Live(
            self.render_panel(),
            console=self.console,
            refresh_per_second=8,
            vertical_overflow="ellipsis",
            transient=True,
        ) as live:
            self._live = live
            try:
                return fn()
            finally:
                self._live = None
