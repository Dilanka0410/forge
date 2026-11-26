---
name: security-review
description: Offensive security audit checklist covering injection flaws, path traversal, secret leaks, and authentication bypasses.
---
# Security Review Skill

1. Inspect all user-controlled inputs reaching subprocesses, SQL queries, file paths, and URL fetchers.
2. Verify secret redaction before logging or external API calls.
3. Confirm authorization checks enforce least privilege and deny-by-default rules.
4. Summarize findings by severity with exact `file:line` references.
