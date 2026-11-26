import json
import sys
from typing import TextIO
from forge.context.indexer import code_search
from forge.orchestrator.loop import AgentLoop
from forge.orchestrator.router import ModelRouter
from forge.orchestrator.verify import run_self_verification
from forge.policy.permissions import PermissionMode
from forge.state.checkpoints import rewind_last
from forge.tools.registry import permission_engine


class JsonRpcServer:
    """Layer 1: JSON-RPC 2.0 server over stdio for IDE integrations."""

    def __init__(self, router: ModelRouter, agent: AgentLoop):
        self.router = router
        self.agent = agent
        self._running = True

    def handle_request(self, raw_line: str) -> dict | None:
        try:
            req = json.loads(raw_line)
        except Exception as e:
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {e}"}}

        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        try:
            if method == "initialize":
                result = {"serverInfo": {"name": "forge", "version": "0.1.0"}, "capabilities": {"streaming": True}}
            elif method == "forge/runTurn":
                prompt = params.get("prompt", "")
                if not prompt:
                    raise ValueError("'prompt' is required")
                output = self.agent.run_turn(prompt)
                result = {
                    "output": output,
                    "cost_usd": round(self.router.total_cost_usd, 6),
                    "tokens": self.router.total_tokens,
                }
            elif method == "forge/cancel":
                self.agent.cancel_active_turn()
                result = {"cancelled": True}
            elif method == "forge/rewind":
                msg, restored = rewind_last(target_turn=params.get("turn"))
                if restored is not None:
                    self.agent.messages = restored
                result = {"message": msg}
            elif method == "forge/setMode":
                mode = PermissionMode(params["mode"])
                permission_engine.set_mode(mode)
                result = {"mode": permission_engine.mode.value}
            elif method == "forge/getStatus":
                result = {
                    "mode": permission_engine.mode.value,
                    "turn_count": self.agent.turn_count,
                    "tokens": self.router.total_tokens,
                    "cost_usd": round(self.router.total_cost_usd, 6),
                    "cache_hit_rate": self.router.cache_tracker.cache_hit_rate,
                }
            elif method == "forge/verify":
                result = run_self_verification()
            elif method == "forge/codeSearch":
                result = code_search(params.get("symbol", ""))
            elif method == "shutdown":
                self._running = False
                result = {"shutdown": True}
            else:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as e:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(e)}}

    def serve(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout

        def _notify(event_type: str, payload: dict) -> None:
            notif = {"jsonrpc": "2.0", "method": f"forge/{event_type}", "params": payload}
            out_stream.write(json.dumps(notif, default=str) + "\n")
            out_stream.flush()

        self.agent.on_event = _notify
        for line in in_stream:
            line = line.strip()
            if not line:
                continue
            resp = self.handle_request(line)
            if resp is not None:
                out_stream.write(json.dumps(resp, default=str) + "\n")
                out_stream.flush()
            if not self._running:
                break
