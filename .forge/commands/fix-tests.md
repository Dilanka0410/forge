---
description: Run the project test suite, inspect failing tracebacks, apply batched fixes with MultiEdit, and re-run until all tests pass.
---
Run and fix failing tests for target `$ARGUMENTS` (or the full test suite if no target is specified):

1. **Run the test suite from the workspace root**:
   - Check whether `uv.lock` or `.venv` exists in the workspace root. Run `uv run pytest -v` (when `uv.lock` exists and `uv` is available) or the `.venv` Python (`-m pytest -v`) from the root directory rather than running bare `pytest` on a subdirectory. You can also invoke `VerifyProject`.
   - If `$ARGUMENTS` is provided, scope initial diagnostics to `$ARGUMENTS`, then verify with the full test suite before finishing.
2. **Inspect tracebacks and read files**:
   - Read the full failure traceback, assertion details, and environment output before editing. Never repeat the exact same failing shell command more than twice without reading the full traceback/environment.
   - Use `Read` on every file before modifying it.
3. **Apply fixes via `MultiEdit`**:
   - Batch multiple edits to the same file into a single `MultiEdit` call.
4. **Re-run until green**:
   - Re-run the test suite from the workspace root until all tests pass, then report the exact command output and diff summary.
