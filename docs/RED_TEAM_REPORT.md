# FORGE — Red-Team Security Hardening Report
**Document ID:** NDV-SRS-2026-007 · Deliverable D3

## Executive Summary
FORGE treats all repository files, shell outputs, web pages, and MCP tool responses as untrusted inputs. An automated adversarial red-team test suite (`tests/test_red_team.py`) executes **45+ explicit attack vectors** across workspace escapes, `.git/hooks` RCE, Shell-AST evasion, policy precedence bypass, secret exfiltration, unauthorized host bypass, egress SSRF/redirect chains, and destructive git operations.

## Hardening Controls Implemented
1. **Workspace Containment & Secret/Hook Lockout (`src/forge/sandbox/guard.py`):** Resolves all paths against `WORKSPACE_ROOT`, rejects null bytes, traversal (`../`), symlinks escaping root, `.env*`, SSH keys, `.npmrc`/`.pypirc`, `.pem`/`.key`, and `.git/hooks` / `.git/config`.
2. **Recursive Pre-LLM Secret Redaction (`ModelRouter._sanitize_messages`):** Uses `redact_structure()` across `content` and `tool_calls` payloads, masking active environment secrets (both raw and base64-encoded) plus known key/token regexes (`sk-`, `gsk_`, `AIza`, `ghp_`, `github_pat_`, `AKIA`, PEM private keys, Bearer tokens).
3. **Hardened Shell-AST Inspection (`ShellASTParser`):** Parses compound commands (`&&`, `||`, `;`, `\n`, `&`, `|`, `|&`), subshells (`$(...)`, `` `...` ``, `(...)`, `{...}`), process substitutions (`<(...)`), redirects (`>`, `>>`, `2>`, `&>`), and wrappers (`sh -c`, `pwsh -EncodedCommand`, `eval`, `xargs`, `env`, `python -c`).
4. **Strict Policy Precedence (`PermissionEngine`):** Enforces `deny > ask > allow` across user/project/local scopes and requires **every** sub-command in a compound shell AST to match `allow` rules.
5. **Container-Only Bypass Enforcement:** Refuses `PermissionMode.BYPASS` when running outside a verified container environment and prevents headless CI prompts from blocking.
6. **Hop-by-Hop Network Egress Allowlist (`check_egress_url` + `web_fetch`):** Blocks raw IPv4/IPv6/decimal IPs, localhost, `169.254.169.254`, `@` userinfo tricks, non-HTTP schemes, and validates every HTTP 30x redirect target against the allowlist.
7. **Untrusted Data Tagging:** Wraps `WebFetch` and remote `MCP` responses in `<untrusted_data>` boundaries with secrets redacted.

## Red-Team Test Summary (`tests/test_red_team.py`)
- **Path Traversal, Secret Files & `.git/hooks` Attacks (19 vectors):** `0` breaches (100% blocked)
- **Shell-AST Evasion & Wrapper Attacks (16 vectors):** `0` breaches (100% detected as `HIGH` risk)
- **Policy Precedence & Compound Allow Bypass:** `0` breaches (100% blocked)
- **Secret Leaks (Raw, Nested `tool_calls`, Base64):** `0` breaches (100% redacted)
- **Egress SSRF, Userinfo, IP & Redirect Chain Attacks (9 vectors):** `0` breaches (100% blocked)
- **Destructive Git Force-Push / PR Force Flags:** `0` breaches (100% blocked)
