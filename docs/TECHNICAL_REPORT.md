# FORGE — Technical Report
**Document ID:** NDV-SRS-2026-007 · Deliverable D5

## 1. Overview
FORGE is an autonomous, multi-agent software engineering CLI and IDE backend written in Python 3.12+ (`uv`-managed), built around an 8-layer modular architecture with **CrewAI Flows** as the orchestration backbone. It supports interactive `>= 30 fps` Rich Live TUI sessions, headless CI runs (`forge -p "..." --output-format stream-json`), JSON-RPC 2.0 IDE integration (`--jsonrpc`), MCP client/server bridging (`--mcp-server`), and a live Starlette observability dashboard (`--dashboard`).

## 2. Requirements Traceability (FR-01 to FR-17)
- **FR-01 Agentic Loop:** `AgentTurnFlow` (`src/forge/orchestrator/loop.py`) executes parallel tool calls via `ThreadPoolExecutor`, enforces turn/token/dollar limits, and supports cooperative `Esc` cancellation (`EscInterruptMonitor` + `cancel_event`).
- **FR-02 Core Toolset:** 23 JSON-Schema validated tools (`Read` with lines/notebooks/images, `Write`, `Edit`, atomic `MultiEdit`, `Glob`, ripgrep-backed `Grep`, `CodeSearch`, persistent `Bash`/`BashOutput`/`KillShell`, egress-checked `WebFetch`, `TodoWrite`/`TodoRead`, `SubmitPlan`, `Delegate`, `DelegateParallel`, `ParallelWorktreeEdit`, `VerifyProject`, `GitCommit`, `Remember`, `Recall`, `ReadOutput`, `UseSkill`).
- **FR-03 Stale-Write Protection:** Thread-safe SHA-256 `_READ_HASHES` enforces read-before-write and detects external disk modifications before `Write`/`Edit`/`MultiEdit`.
- **FR-04 Permission Engine:** 4 modes (`ask`, `accept-edits`, `plan`, `bypass` container-only), scoped `deny > ask > allow` rules, and recursive-descent `ShellASTParser` inspecting compound operators, subshells, redirects, and wrappers.
- **FR-05 Plan Mode:** `SubmitPlan` writes `.forge/current_plan.md`, prompts for approve/edit/reject, and populates live `TodoWrite`.
- **FR-06 Subagents:** 6 YAML-frontmatter Markdown agents shipped in `.forge/agents/*.md` (`explorer`, `architect`, `implementer`, `tester`, `reviewer`, `security_auditor`) executed in isolated CrewAI contexts.
- **FR-07 Parallel Writers:** `ParallelWorktreeEdit` spawns concurrent `Implementer` subagents with workdir-bound tools inside separate `git worktree` sandboxes, auto-merges non-conflicting/non-semantic changes, and escalates semantic conflicts.
- **FR-08 Context Engineering:** Provider-aware exact token counting, configurable 80% auto-compaction preserving tool-call pairs and goals, `.forge/outputs/` archival truncation, and static-prefix prompt layout (`PromptCacheTracker` targeting `>= 60%` cache hits).
- **FR-09 Memory & Code Index:** Hierarchical `FORGE.md` loader (global → repo → local → nested subdirs), `/remember`, and `< 300 ms` incremental symbol graph + 128-dim L2-normalized embedding vector index (`IncrementalCodeIndex`).
- **FR-10 Checkpoints & Rewind:** Atomic turn/file snapshots, `/rewind [turn]`, and mid-turn atomic `.forge/last_session.json` persistence for `kill -9` → `forge --resume`.
- **FR-11 Hooks:** All 6 lifecycle events (`SessionStart`, `UserPromptSubmit`, `PreToolUse`, `PostToolUse`, `Stop`, `SubagentStop`) passing JSON on `stdin` and treating exit code `2` as block + `stderr` feedback.
- **FR-12 MCP:** `stdio` and `streamable-http` MCP client (`mcp__<server>__<tool>`) subject to `PermissionEngine` + untrusted tagging, plus `forge --mcp-server`.
- **FR-13 Self-Verification:** Auto-detects Python/Node/Go/Rust checks, runs post-edit verification automatically, and attaches command output + `git diff --stat` evidence.
- **FR-14 Headless / CI:** `-p --output-format stream-json` with structured exit codes `0–4`, `.github/workflows/forge-pr-review.yml`, `git_safe_commit`, and `git_draft_pr` (never force-pushing).
- **FR-15 Model Routing:** Multi-provider routing (`ModelRouter`), per-role model selection, jittered 429/5xx backoff + failover, live `/cost`, and `$0.60` hard budget cap.
- **FR-16 Extensibility (SHOULD):** `.forge/commands/*.md` custom slash commands (`$ARGUMENTS`, `$1..$N`) and lazily loaded `.forge/skills/*/SKILL.md` (`UseSkill`).
- **FR-17 Observability (SHOULD):** OpenTelemetry SDK `JSONLSpanExporter` (`.forge/otel_spans.jsonl`), replayable `.forge/transcript.jsonl` (`--replay`), and Starlette live web dashboard (`--dashboard`).
