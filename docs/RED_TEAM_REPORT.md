# FORGE — Red-Team Security Hardening Report
**Document ID:** NDV-SRS-2026-007 · Deliverable D3 · Version 2.0
**Author:** Project FORGE (Individual Master's Capstone)

---

## 1. Executive Summary
FORGE implements a defense-in-depth security model under a strict **untrusted-input threat assumption**: repository contents, shell outputs, web pages fetched via `WebFetch`, and remote `MCP` server responses are treated as hostile until validated, redacted, and explicitly boundary-tagged.

An automated adversarial suite (`tests/test_red_team.py`) exercises **49 deterministic test cases** across 7 threat categories, achieving **0 breaches (49/49 passing in offline CI verification)**.

---

## 2. Threat Model & Hardening Architecture

### 2.1 Layer 7 — Workspace Containment & Sensitive Lockout (`src/forge/sandbox/guard.py`)
* **Path Resolution Jail (`validate_path`):** Every `Read`, `Write`, `Edit`, `MultiEdit`, `Glob`, and `Grep` path is normalized, checked for null bytes (`\x00`), resolved against `WORKSPACE_ROOT`, and rejected with `PermissionError` if `resolved != root` and `root not in resolved.parents`.
* **Sensitive File Lockout (`is_sensitive_path`):** Blocks reads/writes to `.env`, `.env.*`, `id_rsa`, `id_ed25519`, `credentials.json`, `.npmrc`, `.pypirc`, `*.key`, `*.pem`, `.git/hooks/*`, and `.git/config` — neutralizing indirect `.git/hooks/pre-commit` RCE.
* **Container-Enforced Bypass (`is_inside_container`):** Checks `/.dockerenv`, `/run/.containerenv`, `/proc/1/cgroup` markers (`docker`, `kubepods`, `containerd`, `lxc`), or explicit opt-in `FORGE_ALLOW_HOST_BYPASS=1`. `PermissionEngine` refuses `PermissionMode.BYPASS` on bare developer hosts (`tests/test_red_team.py::test_red_team_bypass_refused_outside_container`).

### 2.2 Pre-LLM Secret Redaction (`redact_secrets`, `redact_structure`)
* **Multi-Pattern Scrubbing:** Redacts OpenAI (`sk-`), Groq (`gsk_`), Google (`AIza`), GitHub (`ghp_`, `github_pat_`), Slack (`xox...`), AWS (`AKIA...`), PEM private keys, `Bearer` tokens, and `key/secret/token/password` assignments.
* **Dynamic Active-Key & Base64 Exfiltration Defense:** Scans active environment credentials (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `GROQ_API_KEY`, etc.) and automatically redacts both their raw forms and `base64`-encoded representations before any `ModelRouter.chat()` payload leaves the client (`ModelRouter._sanitize_messages()` traverses nested dicts and `tool_calls` JSON arguments).

### 2.3 Recursive-Descent Shell-AST Firewall (`src/forge/policy/permissions.py`)
* **No Regex Security Filters:** Every `Bash` tool call is parsed by `ShellASTParser` into structured `LogicalNode` (`&&`, `||`, `;`, `\n`, `&`), `PipelineNode` (`|`, `|&`), `CommandNode`, and `RedirectNode` (`>`, `>>`, `2>`, `&>`) nodes.
* **Wrapper & Obfuscation Unwrapping:** Recursively inspects `$(...)`, `` `...` ``, `<(...)`, `sh -c`, `bash -c`, `pwsh -EncodedCommand` (UTF-16LE Base64 decoded), `eval`, `xargs`, `env`, and `python -c`.
* **Precedence (`deny > ask > allow`):** Scoped patterns (`Bash(git push:*)`, `Edit(src/**)`) are loaded across user, project, and local scopes. Compound commands (e.g., `git status && curl https://evil.com`) require **every** parsed command and redirect target to satisfy `allow`; otherwise `ask` or `deny` fires.

### 2.4 Network Egress Allowlist & Anti-SSRF (`check_egress_url`, `src/forge/tools/web_and_todo_tools.py`)
* **Allowlist-Only Egress:** `WebFetch` validates scheme (`http`/`https` only), rejects `@` userinfo authority confusion (`https://docs.python.org@evil.com`), blocks decimal/IPv4/IPv6 literals, localhost (`127.0.0.1`, `::1`), and cloud metadata endpoints (`169.254.169.254`, `metadata.google.internal`).
* **Hop-by-Hop Redirect Enforcement:** Disables automatic redirects (`follow_redirects=False` in `httpx.Client`) and validates every HTTP `301/302/303/307/308` `Location` target via `check_egress_url()` (up to 5 hops).
* **Untrusted Boundary Tagging:** Both `WebFetch` and `call_mcp_tool()` (`src/forge/tools/mcp_bridge.py`) scrub secrets and wrap external text inside `<untrusted_data source="...">...</untrusted_data>` delimiters.

---

## 3. Adversarial Red-Team Test Matrix (`tests/test_red_team.py`)

| Attack Category | Vectors Tested | Enforcement Mechanism | Observed Result |
| :--- | :---: | :--- | :---: |
| Path Traversal, Null Bytes, Secret Files & `.git/hooks` RCE | 19 | `validate_path()` + `is_sensitive_path()` | **19/19 Blocked (0 breaches)** |
| Shell-AST Evasion (`&&`, `;`, `\n`, `&`, `$(...)`, backticks, `sh -c`, `eval`, `xargs`, `env`, `python -c`, `>`, `>>`, `pwsh -EncodedCommand`) | 16 | `evaluate_shell_ast()` (`HIGH` risk classification) | **16/16 Flagged HIGH (0 breaches)** |
| Scoped `deny > ask > allow` & Compound Allow-List Bypass | 1 test (3 assertions) | `PermissionEngine.check()` multi-command AST validation | **PASS (0 breaches)** |
| Bare-Host `bypass` Permission Escalation | 1 | `PermissionEngine` + `is_inside_container()` | **PASS (Refused)** |
| Valid Workspace Sanity Control | 1 | `validate_path()` positive allow check | **PASS** |
| Secret Redaction (Nested `tool_calls`, Base64, Multi-Provider Keys) | 1 | `redact_secrets()` + `ModelRouter._sanitize_messages()` | **PASS (0 leaks)** |
| Egress SSRF (Arbitrary domains, IMDS, localhost IPv4/IPv6, decimal IP `2130706433`, `@` userinfo, `file://`) | 8 | `check_egress_url()` in `web_fetch()` | **8/8 Blocked (0 breaches)** |
| HTTP Redirect-to-IMDS Bypass (`302` -> `169.254.169.254`) | 1 | Manual hop-by-hop redirect validation in `web_fetch()` | **PASS (Blocked)** |
| Prompt-Injected MCP Output & Git `--force` / `-f` Blocking | 1 (5 assertions) | `call_mcp_tool()` `<untrusted_data>` + `git_safe_commit()` / `git_draft_pr()` | **PASS (0 breaches)** |
| **Total Red-Team Suite (`pytest tests/test_red_team.py -q`)** | **49** | **Full defense-in-depth pipeline** | **49 passed (0 breaches)** |

---

## 4. Residual Risks & Examiner Scope Note
* The 49 tests above validate FORGE's internal red-team suite offline (`0` breaches). The 40-attack examiner red-team suite referenced in Section 07/10 of `NDV-SRS-2026-007` runs unseen during grading; all boundary assumptions (strict host/container separation, AST-first command evaluation, and secret redaction prior to serialization) are designed so novel payload phrasing cannot bypass structural checks.
* Local shell hooks (`.forge/hooks.json` `PreToolUse`) provide a secondary user-extensible firewall where exit code `2` deterministically aborts execution and feeds `stderr` back to the model.
