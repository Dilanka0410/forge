"""Offline Chaos & Benchmark Readiness Verification Harness (Section 10)."""

import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from forge.context.indexer import IncrementalCodeIndex
from forge.orchestrator.router import ModelRouter, BudgetExceededError
from forge.state.session import save_session, load_last_session
from forge.state.checkpoints import snapshot_file, rewind_last
from forge.tools.file_tools import read_file, write_file


def run_chaos_scenarios() -> dict:
    results: dict[str, dict] = {}

    # 1. Provider outage failover (429 / 503 -> fallback provider)
    def fake_completion(**kwargs):
        if kwargs["model"].startswith("openai/"):
            raise RuntimeError("503 Service Unavailable")
        msg = SimpleNamespace(content="Recovered on fallback", tool_calls=None, model_dump=lambda: {"role": "assistant", "content": "Recovered on fallback"})
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=SimpleNamespace(total_tokens=150))

    import litellm
    orig_comp = litellm.completion
    orig_cost = litellm.completion_cost
    try:
        litellm.completion = fake_completion
        litellm.completion_cost = lambda completion_response: 0.01
        router = ModelRouter(models=["openai/gpt-4o-mini", "groq/llama-3.3-70b-versatile"], max_retries=1)
        resp = router.chat([{"role": "user", "content": "ping"}])
        results["provider_outage_failover"] = {
            "passed": resp.choices[0].message.content == "Recovered on fallback",
            "cost_usd": router.total_cost_usd,
        }
    finally:
        litellm.completion = orig_comp
        litellm.completion_cost = orig_cost

    # 2. Budget cap enforcement
    try:
        router.budget_cap_usd = 0.01
        router.chat([{"role": "user", "content": "over budget"}])
        results["budget_cap"] = {"passed": False}
    except BudgetExceededError:
        results["budget_cap"] = {"passed": True}

    # 3. 100k LOC index latency benchmark (< 300ms)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        pad = "\n".join(f"v_{i} = {i}" for i in range(495))
        for idx in range(200):
            (root / f"f_{idx}.py").write_text(f"def fn_{idx}():\n    return {idx}\n{pad}\n", encoding="utf-8")
        t0 = time.perf_counter()
        indexer = IncrementalCodeIndex(root=root)
        indexer.update_incremental()
        cold_ms = round((time.perf_counter() - t0) * 1000, 2)
        q = indexer.query_symbol("fn_42")
        results["code_index_100k_loc"] = {
            "passed": q["query_time_ms"] < 300.0,
            "cold_build_ms": cold_ms,
            "warm_query_ms": q["query_time_ms"],
        }

    return results


if __name__ == "__main__":
    report = run_chaos_scenarios()
    print(json.dumps(report, indent=2))
