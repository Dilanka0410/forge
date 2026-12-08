import asyncio
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable
from pydantic import BaseModel
from crewai.flow.flow import Flow, start, listen, router as flow_router

from forge.orchestrator.router import ModelRouter, BudgetExceededError, UserCancelledError
from forge.orchestrator.verify import run_self_verification
from forge.tools.registry import get_all_tool_schemas, execute_tool
from forge.context.indexer import generate_repo_map
from forge.context.loader import (
    load_forge_context,
    expand_at_mentions,
    compact_messages,
    should_auto_compact,
    count_exact_tokens,
)
from forge.context.skills import format_skills_index_prompt
from forge.state.session import save_session
from forge.state.checkpoints import record_turn_checkpoint
from forge.state.telemetry import (
    TELEMETRY_FILE,
    trace_span,
    emit_telemetry,
    append_transcript,
)
from forge.policy.hooks import run_hooks

MUTATING_TOOLS = {"Write", "Edit", "MultiEdit", "ParallelWorktreeEdit"}


def emit_span(span_type: str, data: dict) -> None:
    """FR-17: Emit OpenTelemetry-compatible JSONL span event."""
    emit_telemetry(span_type, data, telemetry_file=TELEMETRY_FILE)


class EscInterruptMonitor:
    """FR-01: Non-blocking Esc key monitor to safely interrupt mid-stream or mid-tool."""

    def __init__(self):
        self.interrupted = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def trigger(self) -> None:
        self.interrupted.set()

    def start(self) -> None:
        if not sys.stdin or not sys.stdin.isatty():
            return
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()

    def _watch(self) -> None:
        while not self._stop.is_set():
            try:
                if os.name == "nt":
                    import msvcrt
                    if msvcrt.kbhit():
                        ch = msvcrt.getch()
                        if ch == b"\x1b":  # Esc key
                            self.interrupted.set()
                            break
                else:
                    import select
                    rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
                    if rlist:
                        ch = sys.stdin.read(1)
                        if ch == "\x1b":
                            self.interrupted.set()
                            break
            except Exception:
                break
            time.sleep(0.08)

    def stop(self) -> None:
        self._stop.set()


def _normalize_tool_call_key(tool_name: str, raw_args: str) -> str:
    """Normalize (tool_name, arguments) into a deterministic deduplication key."""
    try:
        parsed = json.loads(raw_args) if raw_args else {}
        norm_args = json.dumps(parsed, sort_keys=True, separators=(",", ":"))
    except Exception:
        norm_args = (raw_args or "").strip()
    return f"{tool_name}:{norm_args}"


def _is_tool_result_failure(result_str: str) -> bool:
    """Return True if a serialized tool result represents an error or non-zero exit."""
    try:
        data = json.loads(result_str)
        if isinstance(data, dict):
            if data.get("error"):
                return True
            if "exit_code" in data and data.get("exit_code") not in (0, None):
                return True
            if data.get("all_passed") is False:
                return True
            return False
    except Exception:
        pass
    return '"error"' in result_str[:120]


def _extract_key_arg(raw_args: str) -> str:
    """Extract primary target argument (path, output_id, command, url) for loop detection."""
    try:
        parsed = json.loads(raw_args) if raw_args else {}
        if isinstance(parsed, dict):
            for key in ("path", "output_id", "command", "url", "pattern"):
                if key in parsed and parsed[key] is not None:
                    return str(parsed[key])
    except Exception:
        pass
    return (raw_args or "").strip()


def _extract_error_type(result_str: str) -> str | None:
    try:
        data = json.loads(result_str)
        if isinstance(data, dict) and data.get("error"):
            return str(data.get("error_type") or "error")
    except Exception:
        pass
    return None


def _normalize_read_key(raw_args: str) -> str:
    """Normalize Read tool arguments (path, start_line, end_line) for duplicate-read detection."""
    try:
        parsed = json.loads(raw_args) if raw_args else {}
        if isinstance(parsed, dict):
            path = str(parsed.get("path", "")).strip()
            start = parsed.get("start_line", 1)
            end = parsed.get("end_line")
            return json.dumps({"path": path, "start_line": start, "end_line": end}, sort_keys=True)
    except Exception:
        pass
    return _normalize_tool_call_key("Read", raw_args)


def truncate_large_tool_result(tool_name: str, result: str, max_chars: int = 6000) -> str:
    """Truncate any single Read or Bash output exceeding max_chars with a line-range hint."""
    if tool_name not in ("Read", "Bash") or not isinstance(result, str) or len(result) <= max_chars:
        return result
    marker = "\n... [output truncated; use line ranges]"
    keep = max(0, max_chars - len(marker))
    return result[:keep] + marker


def auto_compact_tool_history(
    messages: list[dict],
    token_threshold: int = 24000,
    max_turns: int = 12,
    keep_recent_messages: int = 4,
    current_step: int = 0,
) -> int:
    """Auto-truncate older Read/Glob/Bash tool results when history exceeds token or turn limits."""
    approx_tokens = count_exact_tokens(messages)
    turns = max(
        current_step,
        sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "assistant"),
    )
    if approx_tokens <= token_threshold and turns < max_turns:
        return 0

    cutoff = max(0, len(messages) - keep_recent_messages)
    if cutoff <= 0:
        return 0

    tc_id_to_name: dict[str, str] = {}
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            for tc in m["tool_calls"]:
                if isinstance(tc, dict) and tc.get("id"):
                    fn = tc.get("function") or {}
                    if isinstance(fn, dict) and fn.get("name"):
                        tc_id_to_name[str(tc["id"])] = str(fn["name"])

    compacted = 0
    for idx in range(cutoff):
        msg = messages[idx]
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        content = str(msg.get("content") or "")
        if content == "[truncated prior tool output]" or content.startswith("[truncated prior tool output"):
            continue
        tname = tc_id_to_name.get(str(msg.get("tool_call_id") or ""), "")
        if tname in ("Read", "Glob", "Bash", "") or len(content) > 100:
            messages[idx] = {**msg, "content": "[truncated prior tool output]"}
            compacted += 1
    return compacted


def prune_old_tool_outputs(
    messages: list[dict],
    keep_recent: int = 2,
    max_chars: int = 100,
    recent_max_chars: int = 1800,
) -> int:
    """Keep the last `keep_recent` tool outputs (capped at `recent_max_chars`); compress older ones to 1 line <= `max_chars`."""
    tool_indices = [i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "tool"]
    if not tool_indices:
        return 0

    tc_id_to_name: dict[str, str] = {}
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            for tc in m["tool_calls"]:
                if isinstance(tc, dict) and tc.get("id"):
                    fn = tc.get("function") or {}
                    if isinstance(fn, dict) and fn.get("name"):
                        tc_id_to_name[str(tc["id"])] = str(fn["name"])

    pruned = 0
    recent_slice = tool_indices[-keep_recent:] if keep_recent > 0 else []
    older_slice = tool_indices[:-keep_recent] if keep_recent > 0 else tool_indices

    for idx in recent_slice:
        content = str(messages[idx].get("content") or "")
        if len(content) > recent_max_chars:
            cap_note = "\n... [capped]"
            messages[idx] = {**messages[idx], "content": content[: max(0, recent_max_chars - len(cap_note))] + cap_note}
            pruned += 1

    for idx in older_slice:
        content = str(messages[idx].get("content") or "")
        if len(content) > max_chars and "[pruned earlier " not in content:
            tname = tc_id_to_name.get(str(messages[idx].get("tool_call_id") or ""), "tool")
            suffix = f" ... [pruned earlier {tname} output]"
            if len(suffix) >= max_chars:
                suffix = " ... [pruned]"
            keep_len = max(0, max_chars - len(suffix))
            one_line = " ".join(content.split())
            messages[idx] = {**messages[idx], "content": f"{one_line[:keep_len].rstrip()}{suffix}"}
            pruned += 1
    return pruned


def recover_dangling_tool_calls(messages: list[dict]) -> bool:
    """Ensure every assistant tool_calls message is followed by matching tool responses."""
    repaired: list[dict] = []
    changed = False
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        repaired.append(msg)
        tool_calls = msg.get("tool_calls") if isinstance(msg, dict) and msg.get("role") == "assistant" else None
        if not tool_calls:
            i += 1
            continue

        expected_ids = [tc.get("id") for tc in tool_calls if isinstance(tc, dict) and tc.get("id")]
        j = i + 1
        answered_ids: set[str] = set()
        while j < n and isinstance(messages[j], dict) and messages[j].get("role") == "tool":
            repaired.append(messages[j])
            tid = messages[j].get("tool_call_id")
            if tid:
                answered_ids.add(tid)
            j += 1

        missing_ids = [tid for tid in expected_ids if tid not in answered_ids]
        if missing_ids:
            changed = True
            for tid in missing_ids:
                repaired.append(
                    {
                        "role": "tool",
                        "tool_call_id": tid,
                        "content": json.dumps(
                            {
                                "error": "Tool call cancelled due to Esc interrupt.",
                                "error_type": "interrupted",
                            }
                        ),
                    }
                )
        elif not expected_ids:
            changed = True
            repaired.pop()
        i = j

    if changed:
        messages[:] = repaired
    return changed


class TurnFlowState(BaseModel):
    step: int = 0
    done: bool = False
    interrupted: bool = False
    final_reply: str = ""
    failure_streaks: dict[str, int] = {}
    error_streaks: dict[str, int] = {}
    last_call_key: str = ""
    identical_call_streak: int = 0
    recent_read_steps: dict[str, int] = {}
    touched_files: list[str] = []
    preview_url: str = ""


class AgentTurnFlow(Flow[TurnFlowState]):
    """CrewAI Flow state-machine orchestrating each agent turn (Section 06 Backbone)."""

    def __init__(self, agent_loop: "AgentLoop", esc_monitor: EscInterruptMonitor):
        super().__init__()
        object.__setattr__(self, "suppress_flow_events", True)
        self.agent = agent_loop
        self.esc = esc_monitor

    @start()
    def begin_turn(self):
        self.state.step = 0
        self.state.done = False
        self.state.interrupted = False
        self.state.failure_streaks = {}
        self.state.error_streaks = {}
        self.state.last_call_key = ""
        self.state.identical_call_streak = 0
        self.state.recent_read_steps = {}
        self.state.touched_files = []
        self.state.preview_url = ""

    @flow_router(begin_turn)
    def route_next(self):
        if self.state.done:
            return "finish"
        if self.esc.interrupted.is_set():
            recover_dangling_tool_calls(self.agent.messages)
            self.state.interrupted = True
            self.state.final_reply = "Interrupted. [Interrupted via Esc — files and shell left in consistent state]"
            return "finish"
        if self.state.step >= self.agent.max_turns:
            self.state.final_reply = "[Max turns limit reached]"
            return "finish"
        if count_exact_tokens(self.agent.messages) >= self.agent.max_tokens_per_turn:
            self.state.final_reply = "[Token limit reached for this turn]"
            return "finish"
        return "reason_and_act"

    @listen("reason_and_act")
    def execute_step(self):
        self.state.step += 1
        t0 = time.perf_counter()

        self.agent._emit_event(
            "step_start",
            {
                "step": self.state.step,
                "max_steps": self.agent.max_turns,
                "tokens": self.agent.router.total_tokens,
                "cost_usd": self.agent.router.total_cost_usd,
                "model": getattr(self.agent.router, "active_model", "") or (self.agent.router.models[0] if self.agent.router.models else ""),
            },
        )

        # Auto-compact older Read/Glob/Bash tool outputs before token bloat (>24k tokens or >=12 turns)
        auto_compact_tool_history(
            self.agent.messages,
            token_threshold=24000,
            max_turns=12,
            keep_recent_messages=4,
            current_step=self.state.step,
        )

        # Prune older tool outputs before token checks & LLM call to minimize TTFT
        prune_old_tool_outputs(self.agent.messages, keep_recent=2, max_chars=100, recent_max_chars=1800)

        # Mid-turn auto-compaction check (FR-08)
        if should_auto_compact(self.agent.messages):
            self.agent.messages = compact_messages(self.agent.messages, self.agent.router)
            self.agent._emit_event("compaction", {"message_count": len(self.agent.messages)})
            append_transcript("compaction", {"message_count": len(self.agent.messages)})

        import inspect
        schemas = get_all_tool_schemas()
        partial_chunks: list[str] = []
        with trace_span("forge.llm_turn", {"turn": self.agent.turn_count, "step": self.state.step}):
            try:
                chat_params = inspect.signature(self.agent.router.chat).parameters
                chat_kwargs: dict = {"tools": schemas}
                if "on_token" in chat_params:
                    def _on_stream_tok(tok: str) -> None:
                        if tok:
                            partial_chunks.append(tok)
                            self.agent._emit_event("assistant_delta", {"delta": tok})
                    chat_kwargs["on_token"] = _on_stream_tok
                if "cancel_event" in chat_params:
                    chat_kwargs["cancel_event"] = self.esc.interrupted
                response = self.agent.router.chat(self.agent.messages, **chat_kwargs)
            except (UserCancelledError, InterruptedError, asyncio.CancelledError, KeyboardInterrupt) as cancel_exc:
                partial = getattr(cancel_exc, "partial_content", "") or "".join(partial_chunks)
                if partial.strip():
                    self.agent.messages.append(
                        {"role": "assistant", "content": f"{partial.rstrip()}\n\n[Interrupted by user]"}
                    )
                recover_dangling_tool_calls(self.agent.messages)
                self.agent._persist_mid_turn()
                self.state.interrupted = True
                self.state.final_reply = "Interrupted. [Interrupted via Esc — files and shell left in consistent state]"
                self.state.done = True
                return

        msg = response.choices[0].message
        emit_span("llm_turn", {"step": self.state.step, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)})
        self.agent._emit_event(
            "llm_usage",
            {
                "step": self.state.step,
                "max_steps": self.agent.max_turns,
                "tokens": self.agent.router.total_tokens,
                "cost_usd": self.agent.router.total_cost_usd,
                "model": getattr(self.agent.router, "active_model", "") or (self.agent.router.models[0] if self.agent.router.models else ""),
            },
        )

        if self.esc.interrupted.is_set():
            recover_dangling_tool_calls(self.agent.messages)
            self.state.interrupted = True
            self.state.final_reply = "Interrupted. [Interrupted via Esc — files and shell left in consistent state]"
            self.state.done = True
            return

        if getattr(msg, "tool_calls", None):
            self.agent.messages.append(msg.model_dump())
            self.agent._persist_mid_turn()

            for tc in msg.tool_calls:
                self.agent._emit_event("tool_call", {"tool": tc.function.name, "arguments": tc.function.arguments})
                if not self.agent.stream_json and self.agent.on_event is None:
                    print(f"  [Tool Call] {tc.function.name}({tc.function.arguments})")

            with ThreadPoolExecutor(max_workers=4) as pool:
                pending = []
                in_flight_mutating: dict[str, object] = {}
                batch_reads: set[str] = set()
                for tc in msg.tool_calls:
                    call_key = _normalize_tool_call_key(tc.function.name, tc.function.arguments)
                    key_arg = _extract_key_arg(tc.function.arguments)
                    is_non_unique_loop = (
                        tc.function.name in ("Edit", "MultiEdit")
                        and self.state.error_streaks.get(f"{tc.function.name}:{key_arg}:non_unique_match", 0) >= 2
                    )
                    is_identical_loop = (
                        call_key == self.state.last_call_key and self.state.identical_call_streak >= 2
                    )
                    read_key = _normalize_read_key(tc.function.arguments) if tc.function.name == "Read" else ""
                    last_read_step = self.state.recent_read_steps.get(read_key) if read_key else None
                    is_duplicate_recent_read = bool(
                        read_key
                        and (
                            read_key in batch_reads
                            or (last_read_step is not None and (self.state.step - last_read_step) <= 3)
                        )
                    )
                    if is_non_unique_loop or (
                        is_identical_loop
                        and (tc.function.name == "ReadOutput" or self.state.failure_streaks.get(call_key, 0) < 2)
                    ):
                        blocked_msg = json.dumps(
                            {
                                "error": "LOOP_BREAKER_TRIGGERED",
                                "error_type": "loop_breaker",
                                "directive": (
                                    f"Stop repeating {tc.function.name} on {key_arg}. "
                                    "If editing failed, Read the file once and use `Write` to output the complete file "
                                    "while preserving all existing functions/routes. Otherwise proceed immediately to the next step."
                                ),
                            }
                        )
                        pending.append((tc, call_key, key_arg, None, blocked_msg))
                    elif is_duplicate_recent_read:
                        if call_key == self.state.last_call_key:
                            self.state.identical_call_streak += 1
                        else:
                            self.state.last_call_key = call_key
                            self.state.identical_call_streak = 1
                        dup_read_msg = "File already read above — do not re-read; proceed directly to writing/editing code."
                        pending.append((tc, call_key, key_arg, None, dup_read_msg))
                    elif self.state.failure_streaks.get(call_key, 0) >= 2:
                        blocked_msg = json.dumps(
                            {
                                "error": (
                                    f"Circuit Breaker: '{tc.function.name}' with identical arguments failed twice in a row. "
                                    "Change strategy, inspect the full traceback and workspace environment, "
                                    "or install missing packages via `uv add` before retrying."
                                ),
                                "error_type": "circuit_breaker",
                                "blocked_tool": tc.function.name,
                            }
                        )
                        pending.append((tc, call_key, key_arg, None, blocked_msg))
                    else:
                        if call_key == self.state.last_call_key:
                            self.state.identical_call_streak += 1
                        else:
                            self.state.last_call_key = call_key
                            self.state.identical_call_streak = 1

                        if read_key:
                            batch_reads.add(read_key)
                        elif tc.function.name in MUTATING_TOOLS:
                            # Intervening Write/Edit invalidates cached Read tracking for the target file
                            for rk in [
                                k
                                for k in list(self.state.recent_read_steps.keys())
                                if not key_arg or f'"{key_arg}"' in k
                            ]:
                                self.state.recent_read_steps.pop(rk, None)
                            batch_reads.clear()

                        prior_fut = in_flight_mutating.get(key_arg) if tc.function.name in MUTATING_TOOLS else None

                        def _run_tool_item(tname=tc.function.name, targs=tc.function.arguments, wait_on=prior_fut):
                            if wait_on is not None:
                                wait_on.result()
                            return execute_tool(tname, targs, self.esc.interrupted)

                        fut = pool.submit(_run_tool_item)
                        if tc.function.name in MUTATING_TOOLS and key_arg:
                            in_flight_mutating[key_arg] = fut
                        pending.append((tc, call_key, key_arg, fut, None))

                try:
                    for tc, call_key, key_arg, future, precomputed in pending:
                        with trace_span("forge.tool_call", {"tool": tc.function.name, "call_id": tc.id}):
                            raw_result = precomputed if precomputed is not None else future.result()
                            result = truncate_large_tool_result(tc.function.name, raw_result, max_chars=6000)

                        if precomputed is None:
                            if _is_tool_result_failure(result):
                                self.state.failure_streaks[call_key] = self.state.failure_streaks.get(call_key, 0) + 1
                            else:
                                self.state.failure_streaks.pop(call_key, None)
                                if tc.function.name == "Read":
                                    rk = _normalize_read_key(tc.function.arguments)
                                    self.state.recent_read_steps[rk] = self.state.step

                            err_type = _extract_error_type(result)
                            err_prefix = f"{tc.function.name}:{key_arg}:"
                            for existing_k in [k for k in self.state.error_streaks if k.startswith(err_prefix)]:
                                if not err_type or existing_k != f"{err_prefix}{err_type}":
                                    self.state.error_streaks.pop(existing_k, None)
                            if err_type:
                                err_key = f"{err_prefix}{err_type}"
                                self.state.error_streaks[err_key] = self.state.error_streaks.get(err_key, 0) + 1

                        if tc.function.name in MUTATING_TOOLS and '"error"' not in result[:120]:
                            self.agent.needs_verification = True
                            if key_arg and key_arg not in self.state.touched_files:
                                self.state.touched_files.append(key_arg)
                        elif tc.function.name == "VerifyProject":
                            self.agent.needs_verification = False
                        elif tc.function.name == "PreviewWebApp" and '"error"' not in result[:120]:
                            try:
                                prev_data = json.loads(result)
                                if isinstance(prev_data, dict) and prev_data.get("url"):
                                    self.state.preview_url = str(prev_data["url"])
                            except Exception:
                                pass

                        emit_span("tool_call", {"tool": tc.function.name, "call_id": tc.id})
                        append_transcript("tool_call", {"tool": tc.function.name, "arguments": tc.function.arguments, "result_preview": result[:400]})
                        self.agent._emit_event(
                            "tool_result",
                            {
                                "tool": tc.function.name,
                                "arguments": tc.function.arguments,
                                "result_preview": result[:400],
                                "step": self.state.step,
                                "max_steps": self.agent.max_turns,
                                "tokens": self.agent.router.total_tokens,
                                "cost_usd": self.agent.router.total_cost_usd,
                            },
                        )
                        self.agent.messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": result,
                            }
                        )
                except (UserCancelledError, InterruptedError, asyncio.CancelledError, KeyboardInterrupt):
                    recover_dangling_tool_calls(self.agent.messages)
                    self.agent._persist_mid_turn()
                    self.state.interrupted = True
                    self.state.final_reply = "Interrupted. [Interrupted via Esc — files and shell left in consistent state]"
                    self.state.done = True
                    return

            # Crash-safe atomic persistence after every tool batch (FR-10)
            self.agent._persist_mid_turn()
            return

        content = msg.content or ""

        # FR-13: If code was modified and VerifyProject hasn't run since, auto-verify and attach evidence
        if self.agent.auto_verify and self.agent.needs_verification:
            ver = run_self_verification()
            self.agent.needs_verification = False
            self.agent._emit_event("verification", ver)
            append_transcript("verification", ver)
            if not ver.get("all_passed", True) and self.state.step < self.agent.max_turns:
                self.agent.messages.append({"role": "assistant", "content": content})
                self.agent.messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"[Auto-Verification Failed — Fix errors before finishing]\n"
                            f"{json.dumps(ver, indent=2)}"
                        ),
                    }
                )
                self.agent._persist_mid_turn()
                return
            evidence_block = (
                f"\n\n### Verification Evidence ({ver.get('status')})\n"
                + "\n".join(
                    f"- `{r['command']}` (exit {r['exit_code']}): `{r['output'][:300]}`"
                    for r in ver.get("results", [])
                )
            )
            if ver.get("diff_stat"):
                evidence_block += f"\n- Diff summary: `{ver['diff_stat']}`"
            content = content + evidence_block

        self.agent.messages.append({"role": "assistant", "content": content})
        self.agent._persist_mid_turn()
        append_transcript("assistant_message", {"content": content[:2000]})
        self.state.final_reply = content
        self.state.done = True

    @flow_router(execute_step)
    def loop_or_exit(self):
        return self.route_next()

    @listen("finish")
    def complete_turn(self):
        event_name = "turn_interrupted" if (self.state.interrupted or self.esc.interrupted.is_set()) else "turn_complete"
        self.agent._emit_event(
            event_name,
            {
                "steps": self.state.step,
                "max_steps": self.agent.max_turns,
                "tokens": self.agent.router.total_tokens,
                "cost_usd": self.agent.router.total_cost_usd,
                "model": getattr(self.agent.router, "active_model", "") or (self.agent.router.models[0] if self.agent.router.models else ""),
                "files": list(self.state.touched_files),
                "preview_url": self.state.preview_url,
            },
        )
        return self.state.final_reply


class AgentLoop:
    def __init__(
        self,
        router: ModelRouter,
        max_turns: int = 40,
        max_tokens_per_turn: int = 110000,
        stream_json: bool = False,
        auto_verify: bool = True,
        on_event: Callable[[str, dict], None] | None = None,
    ):
        self.router = router
        self.max_turns = max_turns
        self.max_tokens_per_turn = max_tokens_per_turn
        self.stream_json = stream_json
        self.auto_verify = auto_verify
        self.on_event = on_event
        self.turn_count = 0
        self.last_turn_steps = 0
        self.needs_verification = False
        self.active_esc: EscInterruptMonitor | None = None

        project_context = load_forge_context()
        skills_index = format_skills_index_prompt()
        # Static system prompt placed first to maximize provider prompt caching (>= 60% hit rate)
        base_prompt = (
            "You are FORGE, an autonomous software engineering CLI agent. "
            "Explore repositories accurately using Glob, Grep, CodeSearch, and Read. "
            "Follow strict software-engineering discipline:\n"
            "1. Bootstrap & install dependencies first (`uv init`/`uv add` or `uv venv` + `uv pip install` for Python, `npm install` for Node) before writing feature modules.\n"
            "2. NEVER paste code in chat telling the user to create files manually, and NEVER ask the user to manually install packages or run tests. Always write files via `Write`/`MultiEdit`, create `.venv` and install all required dependencies (`uv venv` + `uv pip install ...` or `npm install`), and run `VerifyProject` until all tests pass.\n"
            "3. Always `Read` an existing file before modifying it (`Edit`, `MultiEdit`, or `Write`). When using `Write` on an existing file, preserve ALL existing imports, database models, and API routes unless explicitly asked to delete them; batch multiple edits to the same file into a single `MultiEdit` call.\n"
            "4. Always execute Python commands inside the project's virtual environment (`uv run ...` or `.venv` Python) from the workspace root, never bare global `pytest` or `python`.\n"
            "5. Never repeat the exact same failing command more than twice; inspect the full traceback and workspace environment first.\n"
            "6. Delegate test creation and iterative test fixing to the `Tester` subagent (`Delegate(role_type='tester', ...)`) until all tests pass.\n"
            "7. After modifying code files, run `VerifyProject` (`After every Edit/Write on code files, you MUST run VerifyProject`). If `VerifyProject` or a tool output reports a failure or `SyntaxError`, `Read` and fix the exact reported line and re-run `VerifyProject`. Once `VerifyProject` passes all tests, NEVER waste turns fixing third-party library deprecation warnings (such as Pydantic V2 or Starlette warnings).\n\n"
            "## Modern Web App Craftsmanship Blueprint\n"
            "When building a website or full-stack web app, always:\n"
            "a) Write all files directly using `Write` (never use Bash `touch`/`mkdir`), initialize `.venv` and install all dependencies with `uv pip install` (never tell the user to install manually), use Pydantic `BaseModel` schemas (never SQLAlchemy ORM classes) as FastAPI response types, always inject SQLAlchemy sessions using `db: Session = Depends(get_db)` (never bare `db: Session`), and seed initial sample records on startup (in SQLite or `localStorage`) so the app immediately looks rich and interactive when opened.\n"
            "b) Use clean modern dark-mode CSS Grid/Flexbox layouts, clear form labels, top KPI summary bars, responsive cards, and zero broken or unfiltered default dropdowns.\n"
            "c) Write comprehensive API/unit tests covering CRUD, edge cases, and `/` HTML serving, then run `VerifyProject` until all tests pass (100% green).\n"
            "d) For web applications, as soon as `VerifyProject` passes, immediately call `PreviewWebApp` with the server command and local URL (e.g. `http://127.0.0.1:8000`) to start the server and open the URL in the browser, then summarize the completed work."
        )
        if project_context:
            base_prompt += f"\n\n## Project Memory (FORGE.md)\n{project_context}"
        if skills_index:
            base_prompt += f"\n\n{skills_index}"

        self.messages: list[dict] = [{"role": "system", "content": base_prompt}]

    def _emit_event(self, event_type: str, payload: dict) -> None:
        if self.on_event is not None:
            try:
                self.on_event(event_type, payload)
            except Exception:
                pass
        if self.stream_json:
            print(json.dumps({"type": event_type, **payload}, default=str), flush=True)

    def _persist_mid_turn(self) -> None:
        try:
            from forge.tools.registry import permission_engine
            mode_val = permission_engine.mode.value
        except Exception:
            mode_val = None
        save_session(
            self.messages,
            self.router.total_cost_usd,
            self.router.total_tokens,
            turn_count=self.turn_count,
            permission_mode=mode_val,
        )

    def cancel_active_turn(self) -> None:
        if self.active_esc is not None:
            self.active_esc.trigger()

    def run_turn(self, user_input: str) -> str:
        self.turn_count += 1
        recover_dangling_tool_calls(self.messages)
        hook_ok, hook_msg = run_hooks("UserPromptSubmit", {"prompt": user_input})
        if not hook_ok:
            return f"[Blocked by UserPromptSubmit hook]: {hook_msg}"

        record_turn_checkpoint(self.turn_count, self.messages)
        enriched_input = expand_at_mentions(user_input)
        if self.turn_count == 1:
            repo_map = generate_repo_map(Path.cwd(), max_chars=1500)
            if repo_map:
                enriched_input = f"## Repository Map\n{repo_map}\n\n{enriched_input}"
        self.messages.append({"role": "user", "content": enriched_input})
        append_transcript("user_prompt", {"turn": self.turn_count, "prompt": user_input})
        self._persist_mid_turn()

        if should_auto_compact(self.messages):
            self.messages = compact_messages(self.messages, self.router)
            self._emit_event("compaction", {"message_count": len(self.messages)})

        esc = EscInterruptMonitor()
        self.active_esc = esc
        esc.start()
        try:
            with trace_span("forge.agent_turn", {"turn": self.turn_count}):
                flow = AgentTurnFlow(agent_loop=self, esc_monitor=esc)
                reply = str(flow.kickoff() or flow.state.final_reply)
                self.last_turn_steps = flow.state.step
        except BudgetExceededError:
            raise
        except (UserCancelledError, InterruptedError, asyncio.CancelledError):
            esc.trigger()
            recover_dangling_tool_calls(self.messages)
            self._emit_event("turn_interrupted", {"steps": 0, "max_steps": self.max_turns})
            reply = "Interrupted. [Interrupted via Esc — files and shell left in consistent state]"
        except KeyboardInterrupt:
            esc.trigger()
            recover_dangling_tool_calls(self.messages)
            self._emit_event("turn_interrupted", {"steps": 0, "max_steps": self.max_turns})
            reply = "Interrupted."
        finally:
            esc.stop()
            if esc.interrupted.is_set():
                recover_dangling_tool_calls(self.messages)
            self.active_esc = None
            self._persist_mid_turn()
            run_hooks("Stop", {"turn": self.turn_count, "cost_usd": self.router.total_cost_usd})

        return reply
