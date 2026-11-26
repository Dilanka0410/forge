import threading
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.text import Text
from forge.tools.web_and_todo_tools import todo_read


class StreamingTUI:
    """Layer 1 + NFR Performance: Rich Live streaming TUI rendering at >= 30 fps."""

    def __init__(self, console: Console | None = None, refresh_hz: int = 30):
        self.console = console or Console()
        self.refresh_hz = max(30, refresh_hz)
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
            for t in todos[-6:]
        ]
        tool_text = "\n".join(self._active_tools[-6:]) or "  (none)"
        body = "".join(self._assistant_buf)[-2500:] or "(awaiting response...)"

        parts = [
            Text(f"Status: {self._status_line} | Esc to interrupt", style="bold cyan"),
            Text(f"\nTools:\n{tool_text}", style="yellow"),
        ]
        if todo_lines:
            parts.append(Text("\nTodos:\n" + "\n".join(todo_lines), style="green"))
        parts.append(Text(f"\nOutput:\n{body}", style="white"))
        return Panel(
            Group(*parts),
            title="[bold green]FORGE Live Session (30+ FPS)[/bold green]",
            subtitle=f"Tokens: {tokens} | Cost: ${cost_usd:.5f}",
            border_style="green",
        )

    def run_with_live(self, fn):
        """Execute a turn while updating the terminal UI at >= 30 fps."""
        self._assistant_buf.clear()
        self._active_tools.clear()
        self._status_line = "Starting turn..."
        with Live(self.render_panel(), console=self.console, refresh_per_second=self.refresh_hz, transient=True) as live:
            self._live = live
            try:
                return fn()
            finally:
                self._live = None
