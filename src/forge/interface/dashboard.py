import json
from pathlib import Path
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route
from forge.state.session import load_last_session
from forge.state.telemetry import TELEMETRY_FILE, OTEL_SPANS_FILE

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>FORGE Live Observability Dashboard</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0d1117; color: #e6edf3; margin: 24px; }
  h1 { color: #58a6ff; margin-bottom: 4px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin: 16px 0; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; }
  .metric { font-size: 1.8rem; font-weight: 700; color: #3fb950; }
  pre { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 12px; overflow: auto; max-height: 360px; }
</style>
</head>
<body>
  <h1>FORGE Live Observability Dashboard</h1>
  <p>Real-time agent tree, OpenTelemetry spans, token consumption, and cost meter (FR-17)</p>
  <div class="grid">
    <div class="card"><div>Turns</div><div id="turns" class="metric">0</div></div>
    <div class="card"><div>Tokens</div><div id="tokens" class="metric">0</div></div>
    <div class="card"><div>Cost (USD)</div><div id="cost" class="metric">$0.00000</div></div>
    <div class="card"><div>Spans Recorded</div><div id="spans" class="metric">0</div></div>
  </div>
  <h2>Agent &amp; Tool Span Timeline</h2>
  <pre id="timeline">Loading...</pre>
  <script>
    async function refresh() {
      const res = await fetch('/api/state');
      const data = await res.json();
      document.getElementById('turns').textContent = data.turn_count;
      document.getElementById('tokens').textContent = data.total_tokens;
      document.getElementById('cost').textContent = '$' + Number(data.total_cost_usd).toFixed(5);
      document.getElementById('spans').textContent = data.events.length;
      document.getElementById('timeline').textContent = JSON.stringify(data.events.slice(-25).reverse(), null, 2);
    }
    refresh();
    setInterval(refresh, 1500);
  </script>
</body>
</html>
"""


def _read_jsonl_tail(path: Path, limit: int = 100) -> list[dict]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except Exception:
            continue
    return out


def get_dashboard_state() -> dict:
    sess = load_last_session() or {}
    events = _read_jsonl_tail(TELEMETRY_FILE, limit=100)
    otel_spans = _read_jsonl_tail(OTEL_SPANS_FILE, limit=100)
    return {
        "turn_count": sess.get("turn_count", 0),
        "total_tokens": sess.get("total_tokens", 0),
        "total_cost_usd": sess.get("total_cost_usd", 0.0),
        "permission_mode": sess.get("permission_mode", "ask"),
        "events": events,
        "otel_spans": otel_spans,
    }


def create_dashboard_app() -> Starlette:
    async def homepage(request):
        return HTMLResponse(DASHBOARD_HTML)

    async def api_state(request):
        return JSONResponse(get_dashboard_state())

    return Starlette(
        routes=[
            Route("/", homepage),
            Route("/api/state", api_state),
        ]
    )


def start_dashboard(host: str = "127.0.0.1", port: int = 8765) -> None:
    import uvicorn
    uvicorn.run(create_dashboard_app(), host=host, port=port, log_level="warning")
