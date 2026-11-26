# FORGE — Autonomous Multi-Agent Software Engineering CLI

FORGE is a modular, security-hardened autonomous software engineering CLI built on **Python 3.12+**, **CrewAI Flows**, **LiteLLM**, **MCP**, **Typer**, and **Rich**.

## Key Capabilities (FR-01 to FR-17)
- **8-Layer Modular Architecture:** Decoupled Interface, CrewAI Flow Orchestrator, 22-Tool Runtime, AST Policy Engine, Context Engine, Incremental Code Index, Execution Sandbox, and Crash-Safe State/Telemetry.
- **22 Typed Tools + MCP Client/Server:** `Read` (lines, `.ipynb`, images), `Write`, `Edit`, atomic `MultiEdit`, `Glob`, ripgrep-backed `Grep`, `< 300ms` `CodeSearch`, persistent `Bash` (cwd, env, background jobs), `WebFetch` (egress allowlisted), `TodoWrite`, `SubmitPlan`, `Delegate` (6 YAML `.forge/agents/*.md` subagents), `ParallelWorktreeEdit` (`git worktree` + auto-merge), `VerifyProject`, `GitCommit`, `Remember`/`Recall`, `ReadOutput`, plus `mcp__<server>__<tool>` and `forge --mcp-server`.
- **Defense-in-Depth Security:** Recursive-descent Shell-AST parser, scoped `deny`-wins rules, 6-event `stdin`/exit-2 hooks, workspace containment jail, pre-LLM secret redaction, and container-enforced `bypass` mode.
- **Resilience & Observability:** Turn-level conversation + file `/rewind`, atomic `--resume`, 80%-threshold auto-compaction, multi-provider retry/failover with `$0.60` hard budget cap, headless `--output-format stream-json`, and JSONL OpenTelemetry spans.

## Quickstart

```bash
uv sync
uv run forge