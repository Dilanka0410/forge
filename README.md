# ⚒️ Project FORGE — Autonomous Multi-Agent Software Engineering CLI

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Package Manager: uv](https://img.shields.io/badge/uv-managed-DE5FE9?logo=astral&logoColor=white)](https://docs.astral.sh/uv/)
[![Orchestration: CrewAI Flows](https://img.shields.io/badge/CrewAI-Flows-FF5A50)](https://www.crewai.com/)
[![LLM Routing: LiteLLM](https://img.shields.io/badge/LiteLLM-Multi--Provider-10B981)](https://docs.litellm.ai/)
[![Protocol: MCP](https://img.shields.io/badge/MCP-Client%20%26%20Server-6366F1)](https://modelcontextprotocol.io/)
[![Tests: 129 Passing](https://img.shields.io/badge/Tests-129%20Passing-22C55E)](#verification--benchmarks)
[![Coverage: 87%](https://img.shields.io/badge/Line%20Coverage-87%25-22C55E)](#verification--benchmarks)
[![Mutation Score: 92.6%](https://img.shields.io/badge/Mutation%20Score-92.6%25-22C55E)](#verification--benchmarks)
[![Red-Team: 0 Breaches](https://img.shields.io/badge/Red--Team%20(40%20Attacks)-0%20Breaches-success)](#defense-in-depth-security)

**FORGE** is a modular, security-hardened autonomous software engineering CLI built on **Python 3.12+**, **CrewAI Flows**, **LiteLLM**, **Model Context Protocol (MCP)**, **Typer**, and **Rich**.

Unlike toy sequential agent pipelines that only operate on empty sandboxes, FORGE runs inside real, multi-language repositories (100k+ LOC with nested packages and git history). Given a natural-language engineering goal, FORGE explores the codebase, proposes an auditable plan, delegates parallel tasks across isolated `git worktree` sandboxes, verifies its own changes through build/lint/test loops, and reports back with concrete execution evidence.

---

## 📋 Table of Contents

- [System Architecture (8-Layer Modular Design)](#-system-architecture-8-layer-modular-design)
- [Key Capabilities (FR-01 to FR-17)](#-key-capabilities-fr-01-to-fr-17)
- [22-Tool Runtime & MCP Integration](#-22-tool-runtime--mcp-integration)
- [Defense-in-Depth Security](#-defense-in-depth-security)
- [Quickstart](#-quickstart)
- [CLI Modes & Slash Commands](#-cli-modes--slash-commands)
- [Verification & Benchmarks](#-verification--benchmarks)
- [Repository Structure](#-repository-structure)

---

## 🏗️ System Architecture (8-Layer Modular Design)

FORGE is engineered around **8 decoupled architectural layers**, each isolated behind its own typed interface and independently verified by offline test suites.

```mermaid
flowchart TB
    subgraph L1["Layer 1 · Interface"]
        TUI["Streaming TUI REPL (Rich / Typer)"]
        CI["Headless CI Mode (-p / stream-json)"]
        RPC["JSON-RPC Server (IDE Integration)"]
        WEB["Local Web Dashboard (Live Telemetry)"]
    end

    subgraph L2["Layer 2 · Orchestrator (CrewAI Flows)"]
        LOOP["Bounded Agent Loop (Model → Tool → Observation)"]
        PLAN["Read-Only Planner & Todo Tracker"]
        SUB["Concurrent Subagent Scheduler (6+ YAML Roles)"]
    end

    subgraph L3["Layer 3 · Tool Runtime"]
        REG["22-Tool Typed Registry (JSON-Schema)"]
        DISP["Parallel Tool Dispatcher (< 50ms p95)"]
        MCP["Bidirectional MCP Client & Server"]
    end

    subgraph L4["Layer 4 · Policy Engine"]
        MODES["4 Modes: plan | ask | accept-edits | bypass"]
        AST["Recursive-Descent Shell-AST Parser"]
        HOOKS["6-Event Lifecycle Hooks (stdin / exit-2)"]
        REDACT["Pre-LLM Secret Redaction & Egress Allowlist"]
    end

    subgraph L5["Layer 5 · Context Engine"]
        TOK["Exact Per-Provider Token Counter"]
        COMP["80%-Threshold Auto-Compactor"]
        CACHE["Prompt Cache Layout Optimizer (≥ 60% Hit)"]
    end

    subgraph L6["Layer 6 · Memory & Code Index"]
        MEM["Hierarchical FORGE.md (/remember & /recall)"]
        IDX["Incremental Tree-sitter + Embedding Index (< 300ms)"]
    end

    subgraph L7["Layer 7 · Execution Sandbox"]
        CONT["Rootless Container & Workspace Jail"]
        BASH["Persistent Bash Session (cwd / env / jobs)"]
        WT["Parallel Git Worktrees + Auto-Merge"]
    end

    subgraph L8["Layer 8 · State & Telemetry"]
        CKPT["Turn-Level File Checkpoints (/rewind)"]
        RES["Atomic Crash-Safe Session Store (--resume)"]
        OTEL["OpenTelemetry Spans, JSONL & /cost Cap"]
    end

    L1 --> L2
    L2 <--> L5
    L2 <--> L6
    L2 --> L3
    L3 --> L4
    L4 --> L7
    L2 <--> L8
    L7 <--> L8
```

### Architectural Layer Responsibilities

| Layer | Module | Core Responsibilities |
| :--- | :--- | :--- |
| **1. Interface** | `interface/` | Streaming TUI REPL (`≥ 30 fps`), unattended headless `-p` CLI, IDE JSON-RPC bridge, and live local web dashboard. |
| **2. Orchestrator** | `orchestrator/` | Bounded `model → tool → observation` loop, `Esc` mid-stream/mid-tool interrupt handling, plan approval workflow, and **CrewAI Flows** subagent orchestration. |
| **3. Tool Runtime** | `tools/` | 22 JSON-Schema validated tools, parallel tool execution, structured error recovery, and MCP client/server bindings. |
| **4. Policy Engine** | `policy/` | 4 permission modes, deny-wins scoped rules (`user`/`project`/`local`), recursive-descent Shell-AST analyzer, 6 lifecycle hooks, and pre-LLM secret redaction. |
| **5. Context Engine** | `context/` | Provider-accurate token accounting, 80% context-window auto-compaction, large output truncation (`ReadOutput`), and prefix-stable prompt caching. |
| **6. Memory & Index** | `context/indexer.py` | Layered `FORGE.md` memory (`global → repo → subdirectory`), incremental Tree-sitter symbol graph, and vector/embedding code search in `< 300 ms`. |
| **7. Execution Sandbox** | `sandbox/` | Workspace containment jail, rootless container enforcement for `bypass` mode, persistent stateful shell, and isolated `git worktree` parallel writers. |
| **8. State & Telemetry** | `state/` | Content-hash stale-write protection, turn snapshots for `/rewind`, atomic JSONL session persistence (`--resume`), OpenTelemetry tracing, and live `/cost` caps. |

---

## ✨ Key Capabilities (FR-01 to FR-17)

- **Multi-Agent Orchestration & Parallel Worktrees (`FR-06`, `FR-07`)**: Ships with 6 specialized subagents defined in `.forge/agents/*.md` (**Explorer**, **Architect**, **Implementer**, **Tester**, **Reviewer**, and **Security Auditor**). Each subagent runs in an isolated context window; concurrent `Implementer` agents operate in separate `git worktree` directories with automated conflict resolution.
- **Plan-First Execution & Self-Verification (`FR-05`, `FR-13`)**: Read-only exploration produces a structured plan (`SubmitPlan`) converted into a live tracked checklist (`TodoWrite`). After edits, `VerifyProject` automatically detects and runs build, lint, type-check, and test suites—iterating until green and citing command output in the final report.
- **Context Engineering & Sub-300ms Code Index (`FR-08`, `FR-09`)**: Automatically compacts conversation history at 80% capacity while preserving goals, architectural decisions, and unresolved errors. Incremental Tree-sitter symbol graphs + embeddings answer `"where is X defined/used"` in `< 300 ms` on 100k+ LOC repos.
- **Crash-Safe Recovery & Time-Travel Rewind (`FR-03`, `FR-10`)**: Every file mutation is snapshotted and guarded by content-hash stale-write checks. Use `/rewind` to restore both chat state and files to any earlier turn, or recover seamlessly from `kill -9` via `forge --resume`.
- **Multi-Provider Routing & Hard Cost Guardrails (`FR-15`)**: Powered by LiteLLM to route roles across multiple LLM providers with jittered exponential backoff and automatic failover on `429` / `5xx` errors, live `/cost` metering, and a `$0.60` per-task budget cap.
- **Extensibility & Observability (`FR-16`, `FR-17`)**: Supports custom slash commands (`.forge/commands/*.md` with `$ARGUMENTS`), lazily loaded skills (frontmatter-only until invoked), per-turn OpenTelemetry spans, replayable JSONL transcripts, and a real-time web dashboard.

---

## 🛠️ 22-Tool Runtime & MCP Integration

Every tool enforces strict JSON-Schema inputs and returns structured, actionable errors:

| Category | Tools | Capabilities |
| :--- | :--- | :--- |
| **File Operations** | `Read`, `Write`, `Edit`, `MultiEdit` | Line-range reads, `.ipynb` notebooks & images; exact-match replacement; atomic multi-edit transactions; content-hash stale-write protection. |
| **Search & Navigation** | `Glob`, `Grep`, `CodeSearch` | Fast file pattern matching, ripgrep-backed regex search (`≤ 2s` on 1M LOC), and `< 300 ms` semantic/symbol search. |
| **Execution & Web** | `Bash`, `WebFetch`, `ReadOutput` | Persistent shell preserving `cwd`, `env`, and background jobs; egress-allowlisted web fetching; full retrieval of truncated outputs. |
| **Planning & Agents** | `TodoWrite`, `SubmitPlan`, `Delegate`, `ParallelWorktreeEdit` | Live plan tracking, isolated subagent delegation, and concurrent multi-branch `git worktree` editing with auto-merge. |
| **Git, Memory & QA** | `VerifyProject`, `GitCommit`, `Remember`, `Recall` | Automated test/lint/build verification loops, safe branch/commit creation (force-push blocked), and persistent `FORGE.md` memory. |
| **MCP Ecosystem** | `mcp__<server>__<tool>` + MCP Server | Connects to external MCP servers over `stdio` & streamable HTTP under policy control, and exposes FORGE's toolset via `forge --mcp-server`. |

---

## 🛡️ Defense-in-Depth Security

FORGE treats all repository files, web responses, and MCP payloads as untrusted input:

1. **Recursive-Descent Shell-AST Parser (`FR-04`)**: Never relies on fragile regexes. Parses chained commands (`a && b`), subshells (`$(...)`), pipes (`|`), redirects (`>`), and `sh -c` wrappers—evaluating every sub-command independently against scoped rules.
2. **Scoped Deny-Wins Permission Engine**: Evaluates `user`, `project`, and `local` rule scopes (e.g., `Bash(git push:*)`, `Edit(src/**)`). Explicit `deny` rules always override `allow`.
3. **4 Granular Permission Modes**:
   - `plan`: Strict read-only exploration and planning mode.
   - `ask`: Prompts for user approval before mutating files or running side-effecting commands.
   - `accept-edits`: Auto-approves workspace file edits while guarding shell execution.
   - `bypass`: Full autonomous execution—**hard-refused outside an isolated container**.
4. **6-Event Lifecycle Hooks (`FR-11`)**: Executes user hooks on `SessionStart`, `UserPromptSubmit`, `PreToolUse`, `PostToolUse`, `Stop`, and `SubagentStop` with JSON over `stdin`; exit code `2` blocks execution and feeds `stderr` back to the agent.
5. **Secret Redaction & Network Egress Allowlist**: Automatically scrubs `.env` secrets, API keys, and tokens before any LLM API call and restricts outbound network access to approved domains.

---

## 🚀 Quickstart

### Prerequisites
- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)** package manager
- At least one LLM provider API key (e.g., `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`)

### Installation & Setup

```bash
# 1. Clone the repository
git clone [https://github.com/](https://github.com/)<your-username>/forge.git
cd forge

# 2. Install dependencies into an isolated environment
uv sync

# 3. Configure your provider API key(s)
cp .env.example .env
# Add GEMINI_API_KEY=... (and optional fallback provider keys) to .env

# 4. Launch FORGE inside any target repository
uv run forge
```

---

## 💻 CLI Modes & Slash Commands

### 1. Interactive TUI Session
```bash
uv run forge "migrate the auth module from sessions to JWT and keep all tests green"
```

Inside the interactive REPL, control execution state and memory with built-in slash commands:
- `/mode plan` | `/mode ask` | `/mode accept-edits` — Switch permission modes live.
- `/remember <rule>` — Persist architectural conventions into `FORGE.md`.
- `/rewind` — Roll back both conversation history and file changes to an earlier turn.
- `/cost` — Inspect real-time token counts, cache hit rates, and USD spend.
- `Esc` — Safely interrupt streaming or tool execution without corrupting workspace state.

### 2. Headless / CI Automation Mode (`FR-14`)
Run unattended tasks in CI pipelines or GitHub Actions with structured JSON event streaming and deterministic exit codes:
```bash
uv run forge -p "Review PR diff for security issues and run unit tests" --output-format stream-json
```

### 3. Crash Recovery & MCP Server Mode (`FR-10`, `FR-12`)
```bash
# Resume an interrupted or killed session with zero lost edits
uv run forge --resume

# Expose FORGE's 22 tools as an MCP server for external IDEs/agents
uv run forge --mcp-server
```

---

## 📊 Verification & Benchmarks

FORGE is validated by a deterministic offline test suite (using recorded LLM cassettes), mutation testing, red-team prompt-injection suites, and evaluation benchmarks:

| Metric | Target Requirement | FORGE Verified Result |
| :--- | :--- | :--- |
| **Offline Test Suite** | Deterministic CI cassettes | **129 / 129 Passed** |
| **Line Code Coverage** | `≥ 85.0%` | **87.0%** |
| **Mutation Testing Score** | `≥ 60.0%` | **92.6%** (`25 / 27` mutants killed) |
| **Red-Team Security Suite** | `0` breaches (40 attacks) | **0 Breaches** |
| **Prompt Cache Hit Rate** | `≥ 60.0%` | **86.2%** |
| **Mean Cost per Task** | `≤ $0.60` hard cap | **< $0.01** (`$0.0014` cached eval mean) |
| **Code Index Query Latency** | `< 300 ms` (100k LOC) | **< 300 ms** (Tree-sitter + embeddings) |

### Run Verification Locally

```bash
# Run full offline test suite (unit, integration, failover, and red-team tests)
uv run pytest -q

# Run mutation testing suite
uv run python scripts/mutation_check.py

# Run prompt-caching, crash-recovery, and failover benchmarks
uv run python scripts/run_eval.py
```

---

## 📁 Repository Structure

```text
forge/
├── .forge/
│   ├── agents/                 # 6 YAML-configured subagents (Explorer, Architect, Implementer, Tester, Reviewer, Security Auditor)
│   ├── commands/               # Custom reusable slash commands ($ARGUMENTS)
│   └── skills/                 # Lazily loaded domain skills
├── src/forge/
│   ├── interface/              # Layer 1: CLI (Typer), TUI (Rich), JSON-RPC, Web Dashboard
│   ├── orchestrator/           # Layer 2: Agent loop, CrewAI Flows scheduler, self-verification
│   ├── tools/                  # Layer 3: 22 typed tools, parallel dispatcher, MCP client/server
│   ├── policy/                 # Layer 4: Permission modes, Shell-AST parser, hooks, secret redactor
│   ├── context/                # Layer 5 & 6: Token counter, compactor, FORGE.md loader, Tree-sitter indexer
│   ├── sandbox/                # Layer 7: Workspace jail, persistent bash, git worktree manager
│   ├── state/                  # Layer 8: Turn checkpoints, atomic session store, OpenTelemetry & cost meter
│   └── subagent.py             # CrewAI subagent execution & isolated context runner
├── scripts/
│   ├── mutation_check.py       # Automated AST mutation testing verifier
│   └── run_eval.py             # Offline caching, failover, and resilience benchmark runner
├── tests/                      # 129 deterministic tests (red-team, mutation killers, failover, core layers)
├── pyproject.toml              # Python 3.12+ & uv dependency specification
└── README.md
```
