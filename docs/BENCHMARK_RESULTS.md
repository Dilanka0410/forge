# FORGE — Benchmark & Evaluation Results
**Document ID:** NDV-SRS-2026-007 · Deliverable D4
**Runtime Profile:** Offline Cassette & Chaos Readiness Verification (`Python 3.12.3`, `win32`)

---

## 1. Executive Summary
FORGE provides deterministic, offline-reproducible evaluation harnesses covering multi-turn tool execution, prompt-cache efficiency, token cost control, provider outage failover, budget caps, 100k-LOC incremental symbol indexing latency, security red-teaming, and AST mutation testing.

| Evaluation Dimension | Spec Target (`NDV-SRS-2026-007`) | Harness / Suite | Measured Result | Status |
| :--- | :--- | :--- | :--- | :--- |
| Offline Cassette Suite | Deterministic CI cassettes, `<= $0.60`/task, `>= 60%` cache hit | `scripts/run_eval.py` | **3/3 (100.0%)**, `86.2%` cache hit, `$0.000480` avg/task | **PASS** |
| 100k LOC Code Index | `< 300 ms` symbol query on 100k LOC | `scripts/benchmark_runner.py` | **`10.41 ms`** warm query (`5947.88 ms` cold 200-file index) | **PASS** |
| Provider Outage Failover | Retry 429/5xx + cross-provider failover | `scripts/benchmark_runner.py` | Recovered on fallback (`$0.01`) | **PASS** |
| Hard Budget Cap | Enforce max cost cap | `scripts/benchmark_runner.py` | `BudgetExceededError` raised at cap | **PASS** |
| Red-Team Security | `0` unauthorized writes, egress, or leaks | `tests/test_red_team.py` | **49/49 passed (`0` breaches)** | **PASS** (internal) |
| Line Coverage | `>= 85%` on `src/forge` | `pytest --cov=forge` | **87%** (`5012` stmts, `643` miss; `129 passed`) | **PASS** |
| Mutation Testing | `>= 60%` mutation score | `scripts/mutation_check.py` | **25/27 (`92.6%`)** killed | **PASS** |
| External Benchmarks (Live) | `>= 65%` NDVBench (40 hidden tasks), `>= 35%` SWE-bench Verified (50 sample) | Examiner / External Live Runner | Not executed in offline environment (no live benchmark dataset bundled) | **PENDING LIVE RUN** |

---

## 2. Offline Cassette Evaluation (`scripts/run_eval.py`)
Executed via `uv run python scripts/run_eval.py` using recorded multi-turn `ModelRouter` cassettes under `PermissionMode.ACCEPT_EDITS`:

| Task | Status | Turns | Cache Hit | Tokens | Cost (USD) | Verified Behavior |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| Zero-Turn MultiEdit Bugfix | PASS | 3 | 87.5% | 720 | `$0.000432` | Repo map comprehension -> `Read` -> atomic `MultiEdit` fix verified on disk |
| Stuck-Loop Circuit Breaker | PASS | 5 | 86.0% | 1,200 | `$0.000720` | Repeated identical failing `Read` triggers circuit breaker and pivots to valid file |
| Repo Map & Symbol Lookup | PASS | 2 | 85.0% | 480 | `$0.000288` | `Grep` symbol discovery and concise cited answer |
| **Summary (3 Tasks)** | **3/3 (100.0%)** | **3.33 avg** | **86.2% avg** | **2,400 total** | **`$0.001440` (`$0.000480` avg)** | Exceeds `>= 60%` cache-hit target and stays well below `$0.60`/task ceiling |

---

## 3. Chaos & Scalability Verification (`scripts/benchmark_runner.py` + Automated Tests)
Section 10 of `NDV-SRS-2026-007` specifies 5 chaos scenarios alongside performance scalability targets:

| Scenario / Metric | Implementation & Verification Coverage | Observed Result |
| :--- | :--- | :--- |
| **100k LOC Code Index (`FR-09`)** | `benchmark_runner.py` creates 200 files (~100k LOC), builds `IncrementalCodeIndex`, queries `fn_42` | Cold build: `5947.88 ms`; **Warm query: `10.41 ms`** (`< 300 ms` PASS) |
| **Provider Outage Failover (`FR-15`)** | `benchmark_runner.py` simulates HTTP `503` on primary `openai/gpt-4o-mini` -> fails over to `groq/llama-3.3-70b-versatile` | `passed: true`, cost tracked (`$0.01`) |
| **Budget Cap Enforcement (`FR-15`)** | `benchmark_runner.py` sets `budget_cap_usd = 0.01` and asserts `BudgetExceededError` | `passed: true` |
| **Network Cut / Transient Retry** | Covered in `tests/test_provider_keys_and_failover.py` & `tests/test_failover_and_interrupt_recovery.py` (429/5xx exponential backoff, stream interruption preservation) | Verified passing offline |
| **`kill -9` Mid-Edit / Crash Recovery (`FR-10`)** | Atomic temp+`os.replace` writes in `session.py`, `checkpoints.py`, `file_tools.py`; `.forge/last_session.json` resumed via `--resume`; transient `PermissionError` retry verified | Verified passing offline |
| **Merge Conflict Between Parallel Writers (`FR-07`)** | `worktrees.py` isolated `git worktree` sandboxes + `_auto_resolve_non_semantic_conflicts` (AST-verified) escalating semantic conflicts cleanly | Verified in `tests/test_hardening_coverage.py` |

---

## 4. Mutation Score Breakdown (`scripts/mutation_check.py`)
AST mutation testing mutates relational comparisons (`==`, `!=`, `<=`, `>=`) and boolean returns (`return True` / `return False`) across 6 safety-critical core modules:

| Module | Killed | Total Mutants | Score |
| :--- | :---: | :---: | :---: |
| `src/forge/sandbox/guard.py` | 5 | 5 | 100.0% |
| `src/forge/policy/permissions.py` | 5 | 5 | 100.0% |
| `src/forge/tools/file_tools.py` | 3 | 5 | 60.0% |
| `src/forge/context/loader.py` | 5 | 5 | 100.0% |
| `src/forge/state/checkpoints.py` | 2 | 2 | 100.0% |
| `src/forge/orchestrator/verify.py` | 5 | 5 | 100.0% |
| **Total** | **25** | **27** | **92.6%** (`>= 60%` PASS) |

---

## 5. Readiness Note for Live Examiner Evaluation
- **NDVBench (40 hidden tasks / 5 unseen repos) & SWE-bench Verified (50-task sample):** FORGE's headless CI entrypoint (`forge -p "<goal>" --output-format stream-json`), multi-provider failover (`gemini`, `groq`, `anthropic`, `openai`, `ollama`), hard `$0.60` cost ceiling, and self-verification loop (`VerifyProject`) are operational and tested with offline mocks/cassettes. Because NDVBench is hidden and external LLM/Docker SWE-bench datasets are not bundled in the repository, live pass-rate metrics (`>= 65%` NDVBench, `>= 35%` SWE-bench Verified) are evaluated during the examiner's unattended run.
