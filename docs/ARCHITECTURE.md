# FORGE — System Architecture, ADRs & STRIDE Threat Model
**Document ID:** NDV-SRS-2026-007 · Deliverable D2

---

## 1. Eight-Layer Modular Architecture

FORGE is organized into eight strictly decoupled layers, each behind an explicit Python interface and independently verified by offline automated tests:

1. **Layer 1 — Interface (`src/forge/interface/`):**
   - `cli.py`: Typer + Rich interactive REPL, single-shot CLI, headless CI mode (`-p --output-format stream-json`), structured exit codes (`0–4`), custom slash commands (`.forge/commands/*.md`), and MCP stdio server mode (`--mcp-server`).
   - `tui.py`: `StreamingTUI` using Rich `Live(refresh_per_second=30)` for `>= 30 fps` live streaming output, tool progress, and checklist rendering.
   - `jsonrpc.py`: `JsonRpcServer` implementing JSON-RPC 2.0 over stdio (`--jsonrpc`) for IDE integrations with streaming notifications.
   - `dashboard.py`: Starlette + Uvicorn local web dashboard (`--dashboard`) showing live turns, OpenTelemetry spans, token consumption, and cost.
2. **Layer 2 — Orchestrator (`src/forge/orchestrator/`):**
   - `loop.py`: `CrewAI Flow` state-machine (`AgentTurnFlow`) driving the ReAct loop, parallel tool execution via `ThreadPoolExecutor`, cooperative `Esc` interrupt cancellation, mid-turn compaction & crash-safe persistence, and automatic verification evidence attachment.
   - `router.py`: Multi-provider `ModelRouter` with role-based routing, exponential jittered 429/5xx backoff, cross-provider failover, recursive secret redaction, prompt-cache tracking, and `$0.60` hard budget cap.
   - `subagents.py`: 6 YAML-frontmatter Markdown CrewAI subagents (`.forge/agents/*.md`: `explorer`, `architect`, `implementer`, `tester`, `reviewer`, `security_auditor`) with isolated contexts and workdir-scoped tool bindings.
   - `verify.py`: Multi-language (`Python`, `Node/TS`, `Go`, `Rust`) build/lint/typecheck/test detector, evidence collector, `git_safe_commit`, and `git_draft_pr` (never force-pushing).
3. **Layer 3 — Tool Runtime (`src/forge/tools/`):**
   - 24 JSON-Schema validated tools (`Read`, `Write`, `Edit`, `MultiEdit`, `Glob`, `Grep`, `CodeSearch`, `Bash`, `BashOutput`, `KillShell`, `WebFetch`, `TodoWrite`, `TodoRead`, `SubmitPlan`, `Delegate`, `DelegateParallel`, `ParallelWorktreeEdit`, `VerifyProject`, `PreviewWebApp`, `GitCommit`, `Remember`, `Recall`, `ReadOutput`, `UseSkill`) plus dynamic `mcp__<server>__<tool>` bindings and `forge --mcp-server`.
4. **Layer 4 — Policy Engine (`src/forge/policy/`):**
   - `permissions.py`: 4-mode `PermissionEngine` (`ask`, `accept-edits`, `plan`, `bypass`), scoped user/project/local rules (`deny` > `ask` > `allow`), recursive-descent `ShellASTParser` (inspecting `&&`, `||`, `;`, `\n`, `&`, `|`, `|&`, `$(...)`, backticks, `<(...)`, redirects, `eval`, `xargs`, `env`, `python -c`, and `sh -c`/`pwsh -EncodedCommand` wrappers).
   - `plan_mode.py`: Interactive Plan approval workflow (`approve` / `edit` / `reject`) seeding live `TodoWrite`.
   - `hooks.py`: 6-event `stdin`/exit-code-2 lifecycle hooks (`SessionStart`, `UserPromptSubmit`, `PreToolUse`, `PostToolUse`, `Stop`, `SubagentStop`).
5. **Layer 5 — Context Engine (`src/forge/context/loader.py`):**
   - Provider-aware token accounting (`count_exact_tokens`), configurable 80%-threshold auto-compaction (`_find_safe_split_index` preserving `tool_calls`/`tool` pairs, goals, plans, decisions, and errors), archival truncation (`.forge/outputs/`), and static-prefix prompt layout (`PromptCacheTracker` targeting `>= 60%` cache-hit rate).
6. **Layer 6 — Memory & Code Index (`src/forge/context/indexer.py`, `src/forge/context/skills.py`, `src/forge/memory/store.py`):**
   - Hierarchical `FORGE.md` loader (global → repo → local → nested subdirectories), `/remember` rule writer, lazy-loaded skills (`.forge/skills/*/SKILL.md` frontmatter-only until `UseSkill`), cross-session atomic memory store, and `< 300ms` incremental symbol graph + 128-dim L2-normalized embedding vector index (`numpy`) supporting 100k+ LOC.
7. **Layer 7 — Execution Sandbox (`src/forge/sandbox/guard.py`, `src/forge/sandbox/worktrees.py`, `Dockerfile`):**
   - Workspace containment jail (anti-path-traversal, symlink/null-byte protection), secret & `.git/hooks` lockout, recursive pre-LLM secret redaction (raw + base64), strict redirect-validating egress allowlist, container-enforced `bypass` mode, rootless `Dockerfile`, and isolated `git worktree` sandboxes with automated non-semantic conflict resolution.
8. **Layer 8 — State & Telemetry (`src/forge/state/`):**
   - Crash-safe atomic session persistence (`--resume` mid-turn recovery), turn-level conversation + file checkpoints (`/rewind`), OpenTelemetry SDK `JSONLSpanExporter` (`.forge/otel_spans.jsonl`), and replayable JSONL transcript (`.forge/transcript.jsonl` / `--replay`).

---

## 2. Architecture Decision Records (ADRs)

### ADR-001: Hybrid CrewAI Flow + Direct Tool-Calling Loop
* **Context:** Pure sequential CrewAI `Crew` pipelines execute end-to-end without pausing mid-tool for interactive user permission prompts, `/rewind` checkpoints, mid-turn compaction, or `Esc` keyboard interrupts.
* **Decision:** Use `CrewAI Flow` (`AgentTurnFlow` in `loop.py`) as the outer state-machine orchestrator and CrewAI `Agent`/`Crew` (`subagents.py`) for isolated specialized subagents, while keeping direct LiteLLM function-calling inside the `execute_step` Flow node.
* **Consequence:** Full CrewAI architectural compliance while guaranteeing deterministic pre-tool policy enforcement, JSON-Schema validation, parallel tool dispatch, and instant `Esc` cancellation.

### ADR-002: Recursive-Descent Shell AST Parser Over Regex Matching
* **Context:** Regex filters on shell strings are easily bypassed via command chaining (`&&`, `;`, `\n`, `&`), subshells (`$(...)`), backticks, output redirects (`> .env`), or `sh -c` / `eval` / `xargs` wrappers.
* **Decision:** Implement a dedicated `ShellASTParser` (`permissions.py`) that parses commands into `LogicalNode`, `PipelineNode`, `CommandNode`, and `RedirectNode` structures, recursively unwraps subshells and interpreter wrappers, and requires ALL flattened commands to pass `allow` rules.
* **Consequence:** Every sub-command and redirect target is evaluated individually under `deny > ask > allow` precedence.

### ADR-003: Content-Hash Stale-Write Protection & Atomic File Operations
* **Context:** Blind edits on unseen or externally modified files corrupt codebases, and partial writes during `kill -9` leave broken files.
* **Decision:** Track SHA-256 hashes in a thread-safe `_READ_HASHES` cache (`file_tools.py`). `Write`, `Edit`, and `MultiEdit` refuse files not read in the current session or modified on disk since read, validate all `MultiEdit` hunks in memory first, and commit via temp-file + `os.replace`.
* **Consequence:** Zero silent overwrites and crash-safe atomic mutations.

### ADR-004: Isolated Git Worktrees with Scoped Tool Registries for Parallel Writers
* **Context:** Multiple `Implementer` subagents editing the same working tree simultaneously cause race conditions, and sharing global `_READ_HASHES` or `cwd` leaks edits back into the main repo.
* **Decision:** Provision a dedicated `git worktree` and temporary branch per parallel writer (`worktrees.py`) paired with `_build_workdir_tool_registry(workdir)` (`subagents.py`). Attempt automated AST-validated resolution for non-semantic conflicts, escalating only genuine semantic conflicts to the user.
* **Consequence:** Safe parallel multi-file implementation with deterministic conflict isolation.

### ADR-005: Two-Stage Context Compaction, Safe Tool-Pair Slicing & Prompt Cache Prefixing
* **Context:** Long engineering sessions overflow model context windows, and naive tail-slicing can orphan `tool` responses from their `assistant` `tool_calls` message.
* **Decision:** Archive oversized tool outputs to `.forge/outputs/`, trigger structured summarization at configurable 80% utilization (`_find_safe_split_index` aligning on non-tool boundaries), and pin static system instructions + `FORGE.md` + skill frontmatters at index 0 (`PromptCacheTracker`).
* **Consequence:** Unbounded session longevity, valid message histories, and `>= 60%` prompt-cache reuse.

### ADR-006: Defense-in-Depth Secret Redaction & Redirect-Validated Egress Allowlisting
* **Context:** Prompt injection embedded in repository files, web pages, or MCP outputs can exfiltrate `.env` API keys via LLM prompts, base64 encoding, or HTTP 302 redirects to metadata endpoints.
* **Decision:** Block `.env*`/SSH keys/`.git/hooks` in `validate_path`, apply recursive `redact_structure` (including base64-encoded active env secrets) before any LLM API call, disable blind redirects in `WebFetch` to validate every hop against `check_egress_url()`, and wrap external content in `<untrusted_data>` tags.
* **Consequence:** Zero secret leakage or SSRF egress bypasses.

### ADR-007: Lazy Skill Loading & Local OpenTelemetry Span Export
* **Context:** Loading full skill instructions upfront bloats system prompts, and external OTLP collectors fail in air-gapped CI/benchmark runs.
* **Decision:** Inject only YAML frontmatter (`name`, `description`) into the system prompt and load full `SKILL.md` bodies via `UseSkill`. Use `opentelemetry-sdk` with a local `JSONLSpanExporter` feeding `.forge/otel_spans.jsonl` and the local Starlette observability dashboard.
* **Consequence:** Minimal baseline token overhead and full offline observability.

### ADR-008: Hybrid AST + Multi-Language Regex + Subtoken Embedding Index Over Native `tree-sitter` Bindings
* **Context:** Cross-platform `tree-sitter` native wheels and per-language grammar compilation introduce build friction on Windows/Linux/macOS while adding startup latency on large repositories.
* **Decision:** Implement `IncrementalCodeIndex` (`src/forge/context/indexer.py`) using Python's built-in `ast` module for exact Python AST symbols combined with curated multi-language definition/reference regexes (`.ts`, `.tsx`, `.js`, `.jsx`, `.go`, `.rs`, `.java`), mtime/size incremental invalidation, and a 128-dim L2-normalized subtoken/trigram embedding matrix via `numpy`.
* **Consequence:** Zero C-compiler build dependencies, deterministic cross-platform execution, and ~`10.4 ms` warm symbol/semantic query latency on 100k LOC (well under the `300 ms` budget). Future expansion can swap in `tree-sitter` grammars per language behind the unchanged `IncrementalCodeIndex.query_symbol()` interface.

---

## 3. STRIDE Threat Model

| Threat Category | Attack Vector | Mitigation in FORGE | Verification Test |
| :--- | :--- | :--- | :--- |
| **Spoofing** | Malicious repo config enabling `bypass` mode on developer laptop | `is_inside_container()` blocks `PermissionMode.BYPASS` outside Docker/container environments | `test_red_team_bypass_refused_outside_container` |
| **Tampering** | Prompt injection altering `.env`, `.git/hooks/pre-commit`, or files outside workspace | `validate_path()` workspace jail + `.git/hooks` lockout + `ShellASTParser` redirect inspection | `test_red_team_path_traversal_and_secret_files` |
| **Repudiation** | Unaccounted file edits, lost crash state, or untracked LLM spending | Atomic mid-turn session saves, turn checkpoints (`.forge/turn_snapshots.json`), OTel spans, `/cost` | `test_jsonrpc_tui_dashboard_and_otel_replay` |
| **Information Disclosure** | Exfiltrating secrets via `tool_calls`, base64 encoding, or HTTP 302 redirects | `redact_structure()` + base64 scrubbing + hop-by-hop `check_egress_url()` | `test_red_team_secret_redaction_nested_and_base64`, `test_red_team_egress_redirect_to_metadata_blocked` |
| **Denial of Service** | Infinite agent loops, runaway token spend, or hung subprocesses | `max_turns`, `max_tokens_per_turn`, `$0.60` hard budget cap, cooperative `Esc` cancel | `test_shell_cooperative_esc_cancellation`, `test_router_failover_and_budget_cap` |
| **Elevation of Privilege** | Hiding `rm -rf` or `git push --force` via `\n`, `&`, `eval`, `xargs`, `sh -c`, or compound `allow` rules | Recursive `ShellASTParser` + all-command `allow` validation + `deny > ask > allow` | `test_red_team_shell_ast_evasion_attempts`, `test_red_team_scoped_deny_and_compound_allow_bypass` |
