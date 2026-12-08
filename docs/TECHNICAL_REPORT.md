# FORGE — Technical Report
**Document ID:** NDV-SRS-2026-007 · Deliverable D5 · Version 2.0
**Program:** Master's Capstone — Agentic AI Engineering
**Repository Stack:** Python `>= 3.12` (`uv`), CrewAI Flows / Crews, LiteLLM, Typer, Rich, Prompt-Toolkit, Pydantic, MCP SDK, OpenTelemetry SDK, Starlette/Uvicorn, NumPy

---

## 1. Executive Overview
**FORGE** (`forge`) is an autonomous, multi-agent software engineering platform engineered to operate safely on multi-language repositories of 100k+ LOC. Unlike fixed four-stage reference pipelines (`engineering_team`), FORGE provides:
1. An interactive `30 fps` Rich Live streaming terminal UI (`forge`) and a headless CI runner (`forge -p "..." --output-format stream-json`) plus JSON-RPC 2.0 stdio server (`--jsonrpc`), MCP stdio server (`--mcp-server`), and Starlette observability web dashboard (`--dashboard`).
2. A **CrewAI Flow** orchestration engine (`AgentTurnFlow`) coordinating 24 typed JSON-Schema tools, 6 specialized Markdown/YAML subagents, isolated `git worktree` parallel writers, and an automated multi-language self-verification loop.
3. Defense-in-depth runtime safety combining workspace path jails, content-hash stale-write guards, a recursive-descent `ShellASTParser`, 6-event `stdin`/exit-code-2 lifecycle hooks, pre-LLM raw+Base64 secret redaction, hop-by-hop egress allowlisting, and container-restricted `bypass` mode.

---

## 2. Eight-Layer Modular System Design
Detailed component boundaries and 8 Architecture Decision Records (`ADR-001`–`ADR-008`) are documented in [ARCHITECTURE.md](ARCHITECTURE.md):

| Layer | Package / Files | Core Responsibilities |
| :--- | :--- | :--- |
| **1. Interface** | `src/forge/interface/` (`cli.py`, `tui.py`, `jsonrpc.py`, `dashboard.py`) | Typer CLI/REPL, `StreamingTUI` (`>= 30 fps`), headless `stream-json` + exit codes `0–4`, JSON-RPC 2.0 server, local Starlette observability UI |
| **2. Orchestrator** | `src/forge/orchestrator/` (`loop.py`, `router.py`, `subagents.py`, `verify.py`) | `AgentTurnFlow` (`CrewAI Flow`), parallel tool dispatch, cooperative `Esc` interrupt cleanup, multi-provider `ModelRouter`, CrewAI subagent runner, build/lint/type/test verification |
| **3. Tool Runtime** | `src/forge/tools/` (`registry.py`, `file_tools.py`, `search_tools.py`, `shell_tool.py`, `web_and_todo_tools.py`, `mcp_bridge.py`) | 24 JSON-Schema tools, duplicate-read & circuit-breaker guards, persistent shell with process-tree cleanup, MCP client/server bridge |
| **4. Policy Engine** | `src/forge/policy/` (`permissions.py`, `plan_mode.py`, `hooks.py`) | 4 permission modes (`ask`, `accept-edits`, `plan`, `bypass`) + `autonomous`, scoped `deny > ask > allow` rules, `ShellASTParser`, Plan approve/edit/reject flow, 6 hook events |
| **5. Context Engine** | `src/forge/context/loader.py` | Provider-aware `count_exact_tokens`, configurable 80% auto-compaction (`_find_safe_split_index`), archival truncation (`.forge/outputs/`), `PromptCacheTracker` |
| **6. Memory & Index** | `src/forge/context/indexer.py`, `skills.py`, `src/forge/memory/store.py` | Hierarchical `FORGE.md` + `/remember`, lazy `UseSkill`, atomic `memory.json`, `IncrementalCodeIndex` (Python AST + regex + 128-dim embeddings) |
| **7. Execution Sandbox** | `src/forge/sandbox/guard.py`, `worktrees.py`, `Dockerfile` | Path traversal & secret jail, `redact_secrets`/`redact_structure`, `check_egress_url`, `<untrusted_data>` tagging, rootless container (`UID 10001`), `git worktree` isolation + AST-validated auto-merge |
| **8. State & Telemetry** | `src/forge/state/` (`checkpoints.py`, `session.py`, `telemetry.py`) | Atomic turn/file checkpoints (`/rewind`), crash-safe `--resume`, OpenTelemetry `JSONLSpanExporter`, replayable `.forge/transcript.jsonl` |

---

## 3. Requirements Traceability Matrix (`FR-01` to `FR-17`)

| Req | Priority | Implementation Summary | Primary Modules |
| :--- | :---: | :--- | :--- |
| **FR-01** Agentic Loop | MUST | `AgentTurnFlow` (`CrewAI Flow`) model->tool->observation loop, `ThreadPoolExecutor` parallel tool calls, turn/token/`$0.60` limits, `Esc` cooperative cancel closing active streams cleanly and preserving partial output | `orchestrator/loop.py`, `orchestrator/router.py`, `tools/shell_tool.py` |
| **FR-02** Core Toolset | MUST | 24 JSON-Schema tools: `Read` (line ranges, `.ipynb`, images), `Write`, `Edit` (exact unique match), atomic `MultiEdit`, `Glob`, ripgrep-backed `Grep`, `CodeSearch`, persistent `Bash`/`BashOutput`/`KillShell`, `WebFetch`, `TodoWrite`/`TodoRead`, plus orchestration/memory tools | `tools/registry.py`, `tools/file_tools.py`, `tools/search_tools.py`, `tools/shell_tool.py`, `tools/web_and_todo_tools.py` |
| **FR-03** Stale-Write Protection | MUST | Thread-safe `_READ_HASHES` SHA-256 verification before `Write`/`Edit`/`MultiEdit`, returning structured `unread_file` / `stale_write` refusals with `next_action` guidance | `tools/file_tools.py` (`_check_stale`) |
| **FR-04** Permission Engine | MUST | Modes: `ask`, `accept-edits`, `plan`, `bypass` (refused outside container via `is_inside_container()`). Scoped user/project/local rules (`deny > ask > allow`). Recursive-descent `ShellASTParser` inspecting `&&`, `\|\|`, `;`, `\n`, `&`, pipes, subshells, redirects, `sh -c`, `pwsh -EncodedCommand`, `eval`, `xargs`, `python -c` | `policy/permissions.py`, `sandbox/guard.py` |
| **FR-05** Plan Mode | MUST | `SubmitPlan` persists `.forge/current_plan.md`, prompts `(a)pprove / (e)dit / (r)eject`, loads live `TodoWrite` checklist, and transitions `plan` -> `accept-edits` | `policy/plan_mode.py`, `tools/web_and_todo_tools.py` |
| **FR-06** Subagents | MUST | 6 Markdown/YAML CrewAI agents shipped in `.forge/agents/*.md` (`explorer`, `architect`, `implementer`, `tester`, `reviewer`, `security_auditor`) executed in isolated contexts via `Delegate` / `DelegateParallel` | `orchestrator/subagents.py`, `.forge/agents/*.md` |
| **FR-07** Parallel Writers | MUST | `ParallelWorktreeEdit` creates isolated `git worktree` sandboxes with workdir-bound tools (`_build_workdir_tool_registry`), merges branches, and resolves non-semantic/trivial conflicts with Python AST checks before escalating semantic conflicts | `sandbox/worktrees.py`, `orchestrator/subagents.py` |
| **FR-08** Context Engineering | MUST | `count_exact_tokens`, configurable `compactThreshold` (`0.80` default) compacting cleanly on non-tool boundaries while preserving goal/plan/decisions/errors, `.forge/outputs/` archival + `ReadOutput`, static prompt prefixing (`86.2%` offline cache-hit ratio) | `context/loader.py` |
| **FR-09** Memory & Code Index | MUST | Global -> Repo -> `FORGE.local.md` -> nested `FORGE.md` hierarchy, `/remember`, and `IncrementalCodeIndex` (hybrid Python AST + multi-language regex + 128-dim L2-normalized `numpy` embeddings; `10.41 ms` warm query on 100k LOC — see `ADR-008`) | `context/loader.py`, `context/indexer.py`, `memory/store.py` |
| **FR-10** Checkpoints & Rewind | MUST | `snapshot_file` + `record_turn_checkpoint`, `/rewind [turn]` restoring both messages and files atomically, and `.forge/last_session.json` atomic `os.replace` writes for `kill -9` -> `forge --resume` | `state/checkpoints.py`, `state/session.py` |
| **FR-11** Hooks | MUST | `SessionStart`, `UserPromptSubmit`, `PreToolUse`, `PostToolUse`, `Stop`, `SubagentStop` executed via shell with JSON `stdin`; exit code `2` blocks action and returns `stderr` feedback | `policy/hooks.py` |
| **FR-12** MCP Client & Server | MUST | Client supports `stdio` and `streamable-http` transports namespaced as `mcp__<server>__<tool>` under `PermissionEngine` + `<untrusted_data>` tagging; `forge --mcp-server` exposes FORGE tools via `FastMCP` | `tools/mcp_bridge.py` |
| **FR-13** Self-Verification | MUST | Auto-detects `ruff`, `mypy`, `pytest` (preferring `.venv`), `npm` lint/typecheck/build/test, `go build/test`, `cargo check/test`; runs post-edit and embeds command output + `git diff --stat` evidence | `orchestrator/verify.py` |
| **FR-14** Headless / CI Mode | MUST | `forge -p "..." --output-format stream-json` with deterministic exit codes (`0` success, `1` error, `2` permission/budget, `3` syntax/verification, `4` interrupted), GitHub Action PR review workflow, and `git_safe_commit` / `git_draft_pr` forbidding `--force` / `-f` | `interface/cli.py`, `.github/workflows/forge-pr-review.yml`, `orchestrator/verify.py` |
| **FR-15** Model Routing | MUST | 5 configured providers (`gemini`, `groq`, `anthropic`, `ollama`, `openai`), role-based routing, error taxonomy (`user_cancelled`, `auth_error`, `rate_limit`, `transient`, `bad_request`, `model_not_found`), jittered backoff + failover, `/cost`, `$0.60` hard budget cap | `orchestrator/router.py`, `config.py` |
| **FR-16** Extensibility | SHOULD | Custom Markdown slash commands (`.forge/commands/*.md` with `$ARGUMENTS`, `$1..$N`) and lazy-loaded skills (`.forge/skills/*/SKILL.md`, frontmatter-only until `UseSkill`) | `context/skills.py`, `interface/cli.py`, `.forge/commands/`, `.forge/skills/` |
| **FR-17** Observability | SHOULD | `JSONLSpanExporter` emitting OpenTelemetry spans per turn/tool/subagent (`.forge/otel_spans.jsonl`), `.forge/transcript.jsonl` (`--replay`), and live Starlette web dashboard (`--dashboard`) | `state/telemetry.py`, `interface/dashboard.py` |

---

## 4. Non-Functional Compliance & Verification Methodology
* **Stack & Constraints Compliance (`Section 06`):** Python `>= 3.12` managed with `uv` (`pyproject.toml`, `uv.lock`), `crewai>=0.100.0` Flows & Crews backbone with `ADR-001`–`ADR-008` in [ARCHITECTURE.md](ARCHITECTURE.md), and zero forbidden coding-agent packages or SDKs.
* **Security (`Section 07`, `D3`):** Untrusted boundary tagging (`<untrusted_data>`), pre-LLM recursive + Base64 secret redaction, redirect-validated egress allowlist, container-enforced `bypass`, and `49/49` passing red-team vectors in [RED_TEAM_REPORT.md](RED_TEAM_REPORT.md).
* **Reliability & Portability:** All stateful persistence files use temporary files flushed to disk and atomically swapped via `os.replace()` (with transient `PermissionError` retry on Windows). Cross-platform execution is verified on `win32` (with Windows `taskkill /F /T` tree cleanup and path normalization) and packaged for Linux containers via rootless [Dockerfile](../Dockerfile).
* **Quality Assurance & Benchmarks:** Full offline unit/integration test suite (`87%` line coverage across `src/forge`), AST mutation suite (`92.6%` killed), clean `ruff check .` linter status, and reproducible evaluation metrics summarized in [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md).
