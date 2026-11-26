---
name: jwt-migration
description: Step-by-step workflow for migrating authentication modules from server sessions to stateless JWT tokens while keeping tests green.
---
# JWT Migration Skill

1. Locate session middleware, login/logout handlers, and token verification helpers using `CodeSearch` and `Grep`.
2. Verify whether `PyJWT` or `jose` is declared in project dependencies before editing.
3. Implement token issuance (`exp`, `iat`, `sub` claims), signature verification, and secret loading from environment variables (never hardcode secrets).
4. Preserve backwards-compatible HTTP status codes (`401`/`403`) and update/expand unit and integration tests.
5. Run `VerifyProject` and quote all passing outputs.
