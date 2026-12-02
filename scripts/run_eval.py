"""Lightweight offline/cassette-compatible evaluation runner for FORGE Capstone metrics."""

import argparse
import contextlib
import io
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

from forge.orchestrator.loop import AgentLoop
from forge.orchestrator.router import ModelRouter


def _msg_resp(content: str = "", tool_calls: list | None = None, prompt_tokens: int = 200, cached_tokens: int = 150, total_tokens: int = 240):
    tc_dumps = []
    if tool_calls:
        for tc in tool_calls:
            tc_dumps.append(
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
            )
    msg_dict = {"role": "assistant", "content": content}
    if tc_dumps:
        msg_dict["tool_calls"] = tc_dumps
    msg = SimpleNamespace(content=content, tool_calls=tool_calls, model_dump=lambda: msg_dict)
    usage = SimpleNamespace(
        total_tokens=total_tokens,
        prompt_tokens=prompt_tokens,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


def _tc(call_id: str, name: str, args: dict):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def _run_cassette_task(name: str, workspace: Path, prompt: str, cassette_factory, validator) -> dict:
    from forge.policy.permissions import PermissionMode
    from forge.sandbox import guard
    from forge.tools.registry import permission_engine

    prev_cwd = Path.cwd()
    prev_root = guard.WORKSPACE_ROOT
    prev_mode = permission_engine.mode
    os.chdir(workspace)
    guard.WORKSPACE_ROOT = workspace.resolve()
    try:
        router = ModelRouter(models=["openai/gpt-4o-mini"], budget_cap_usd=1.0)
        cassette = cassette_factory(workspace)

        def fake_chat(messages, tools=None, preferred_model=None, role=None, on_token=None, cancel_event=None):
            resp = cassette.pop(0)
            usage = resp.usage
            router.total_tokens += usage.total_tokens
            router.total_cost_usd += (usage.total_tokens / 1_000_000) * 0.60
            router.cache_tracker.record_request(
                messages,
                cached_tokens_from_api=usage.prompt_tokens_details.cached_tokens,
                prompt_tokens_from_api=usage.prompt_tokens,
            )
            return resp

        router.chat = fake_chat
        permission_engine.set_mode(PermissionMode.ACCEPT_EDITS)
        agent = AgentLoop(router=router, auto_verify=False)
        with contextlib.redirect_stdout(io.StringIO()):
            reply = agent.run_turn(prompt)
        passed = bool(validator(workspace, reply, agent))
        return {
            "task": name,
            "passed": passed,
            "turns": agent.last_turn_steps,
            "cache_hit_pct": round(router.cache_tracker.cache_hit_rate * 100, 1),
            "tokens": router.total_tokens,
            "cost_usd": round(router.total_cost_usd, 6),
        }
    finally:
        permission_engine.set_mode(prev_mode)
        guard.WORKSPACE_ROOT = prev_root
        os.chdir(prev_cwd)


def run_evaluation() -> dict:
    """Execute deterministic offline cassette tasks and compute summary metrics."""
    results: list[dict] = []

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # Task 1: MultiEdit bugfix using zero-turn repo map
        t1 = root / "task_multiedit"
        t1.mkdir()
        (t1 / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        results.append(
            _run_cassette_task(
                "Zero-Turn MultiEdit Bugfix",
                t1,
                "Fix add() in calc.py",
                lambda ws: [
                    _msg_resp(tool_calls=[_tc("1", "Read", {"path": "calc.py"})], cached_tokens=160),
                    _msg_resp(
                        tool_calls=[
                            _tc(
                                "2",
                                "MultiEdit",
                                {"path": "calc.py", "edits": [{"old_string": "return a - b", "new_string": "return a + b"}]},
                            )
                        ],
                        cached_tokens=180,
                    ),
                    _msg_resp(content="Fixed add() in calc.py via MultiEdit.", cached_tokens=185),
                ],
                lambda ws, reply, agent: "return a + b" in (ws / "calc.py").read_text(encoding="utf-8"),
            )
        )

        # Task 2: Circuit-breaker recovery from repeated failing Read
        t2 = root / "task_circuit_breaker"
        t2.mkdir()
        (t2 / "real.py").write_text("VALUE = 42\n", encoding="utf-8")
        results.append(
            _run_cassette_task(
                "Stuck-Loop Circuit Breaker",
                t2,
                "Read missing.py or recover with real.py",
                lambda ws: [
                    _msg_resp(tool_calls=[_tc("1", "Read", {"path": "missing.py"})], cached_tokens=150),
                    _msg_resp(tool_calls=[_tc("2", "Read", {"path": "missing.py"})], cached_tokens=170),
                    _msg_resp(tool_calls=[_tc("3", "Read", {"path": "missing.py"})], cached_tokens=175),
                    _msg_resp(tool_calls=[_tc("4", "Read", {"path": "real.py"})], cached_tokens=180),
                    _msg_resp(content="Recovered via real.py (VALUE=42).", cached_tokens=185),
                ],
                lambda ws, reply, agent: any("circuit_breaker" in str(m.get("content", "")) for m in agent.messages)
                and "42" in reply,
            )
        )

        # Task 3: Repo map comprehension + Grep lookup
        t3 = root / "task_repo_map"
        t3.mkdir()
        (t3 / "service.py").write_text("class TokenService:\n    def issue(self):\n        return 'ok'\n", encoding="utf-8")
        results.append(
            _run_cassette_task(
                "Repo Map & Symbol Lookup",
                t3,
                "Locate TokenService",
                lambda ws: [
                    _msg_resp(tool_calls=[_tc("1", "Grep", {"pattern": "TokenService"})], cached_tokens=160),
                    _msg_resp(content="Located TokenService in service.py.", cached_tokens=180),
                ],
                lambda ws, reply, agent: "TokenService" in agent.messages[1]["content"] and "service.py" in reply,
            )
        )

    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    summary = {
        "tasks_total": total,
        "tasks_passed": passed_count,
        "pass_rate_pct": round((passed_count / total) * 100, 1) if total else 0.0,
        "avg_turns": round(sum(r["turns"] for r in results) / total, 2) if total else 0.0,
        "avg_cache_hit_pct": round(sum(r["cache_hit_pct"] for r in results) / total, 1) if total else 0.0,
        "total_tokens": sum(r["tokens"] for r in results),
        "total_cost_usd": round(sum(r["cost_usd"] for r in results), 6),
    }
    return {"results": results, "summary": summary}


def format_markdown_report(report: dict) -> str:
    """Render evaluation metrics into a clean Markdown summary table."""
    lines = [
        "### FORGE Offline Evaluation Summary",
        "",
        "| Task | Status | Turns | Cache Hit | Tokens | Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in report["results"]:
        status = "PASS" if r["passed"] else "FAIL"
        lines.append(
            f"| {r['task']} | {status} | {r['turns']} | {r['cache_hit_pct']:.1f}% | {r['tokens']} | ${r['cost_usd']:.6f} |"
        )
    s = report["summary"]
    lines.extend(
        [
            "",
            f"- **Task Pass Rate:** {s['tasks_passed']}/{s['tasks_total']} ({s['pass_rate_pct']:.1f}%)",
            f"- **Average Turns:** {s['avg_turns']}",
            f"- **Average Prompt Cache Hit Ratio:** {s['avg_cache_hit_pct']:.1f}%",
            f"- **Total Token Cost:** {s['total_tokens']} tokens (${s['total_cost_usd']:.6f})",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FORGE offline cassette evaluation.")
    parser.add_argument("--json", action="store_true", help="Output raw JSON instead of Markdown.")
    args = parser.parse_args()
    report = run_evaluation()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_markdown_report(report))


if __name__ == "__main__":
    main()
