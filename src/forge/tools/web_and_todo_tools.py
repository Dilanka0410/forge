import json
import os
import re
import uuid
from pathlib import Path
from urllib.parse import urljoin
import httpx
from rich.console import Console
from forge.sandbox.guard import check_egress_url, redact_secrets, tag_untrusted

console = Console()
TODO_FILE = Path(".forge/todos.json")
MAX_REDIRECTS = 5


def web_fetch(url: str, max_chars: int = 8000) -> dict:
    """FR-02 + NFR Security: Fetch content from allowlisted web URLs, validating every redirect hop."""
    allowed, reason = check_egress_url(url)
    if not allowed:
        return {"error": reason, "error_type": "egress_blocked"}

    try:
        current_url = url
        with httpx.Client(timeout=15.0, follow_redirects=False) as client:
            resp = None
            for _ in range(MAX_REDIRECTS + 1):
                resp = client.get(current_url, headers={"User-Agent": "FORGE-Agent/1.0"})
                if resp.status_code in (301, 302, 303, 307, 308) and "location" in resp.headers:
                    next_url = urljoin(current_url, resp.headers["location"])
                    hop_ok, hop_reason = check_egress_url(next_url)
                    if not hop_ok:
                        return {"error": f"Redirect blocked: {hop_reason}", "error_type": "egress_blocked"}
                    current_url = next_url
                    continue
                break
            assert resp is not None
            resp.raise_for_status()
            raw = resp.text

        cleaned = re.sub(r"<script[\s\S]*?</script>", "", raw, flags=re.IGNORECASE)
        cleaned = re.sub(r"<style[\s\S]*?</style>", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        safe_text = redact_secrets(cleaned[:max_chars])
        return {
            "url": str(resp.url),
            "status_code": resp.status_code,
            "untrusted": True,
            "content": tag_untrusted(safe_text, f"web:{resp.url}"),
            "truncated": len(cleaned) > max_chars,
        }
    except Exception as e:
        return {"error": f"WebFetch failed: {e}", "error_type": "network_error"}


def todo_write(todos: list[dict]) -> dict:
    """FR-02 & FR-05: Atomically update the live tracked to-do list and render progress."""
    TODO_FILE.parent.mkdir(parents=True, exist_ok=True)
    normalized = []
    for idx, item in enumerate(todos, start=1):
        normalized.append(
            {
                "id": str(item.get("id", idx)),
                "content": str(item.get("content", "")),
                "status": item.get("status", "pending"),  # pending | in_progress | completed
            }
        )
    tmp = TODO_FILE.with_name(f".{TODO_FILE.name}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(normalized, indent=2), encoding="utf-8")
    os.replace(tmp, TODO_FILE)

    console.print("\n[bold cyan]--- Live Task Checklist ---[/bold cyan]")
    for t in normalized:
        icon = "[green]✔[/green]" if t["status"] == "completed" else ("[yellow]▶[/yellow]" if t["status"] == "in_progress" else "[dim]○[/dim]")
        console.print(f"  {icon} [{t['id']}] {t['content']} ({t['status']})")

    return {"status": "ok", "count": len(normalized), "todos": normalized}


def todo_read() -> dict:
    """Read current tracked to-do items."""
    if not TODO_FILE.is_file():
        return {"todos": []}
    try:
        return {"todos": json.loads(TODO_FILE.read_text(encoding="utf-8"))}
    except Exception:
        return {"todos": []}
