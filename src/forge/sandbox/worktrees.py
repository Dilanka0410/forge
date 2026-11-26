import ast
import shutil
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable
from forge.sandbox.guard import WORKSPACE_ROOT

WORKTREE_BASE = WORKSPACE_ROOT / ".forge" / "worktrees"


def _git(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    target_cwd = cwd if cwd is not None else WORKSPACE_ROOT
    return subprocess.run(["git", *args], cwd=str(target_cwd), capture_output=True, text=True)


def _auto_resolve_non_semantic_conflicts(
    root: Path,
    conflict_resolver: Callable[[str, str], str | None] | None = None,
) -> tuple[bool, list[str]]:
    """FR-07: Attempt automated resolution of git merge conflicts before escalating.

    Resolves:
    1. Identical hunks on both sides.
    2. Purely additive conflicts (one side empty, or disjoint additions validated by AST for .py).
    3. Optional orchestrator conflict_resolver(rel_path, conflicted_text) callback.
    Returns (all_resolved, unresolved_files).
    """
    status = _git(["diff", "--name-only", "--diff-filter=U"], cwd=root)
    conflicted_files = [ln.strip() for ln in status.stdout.splitlines() if ln.strip()]
    if not conflicted_files:
        return False, []

    unresolved: list[str] = []
    for rel in conflicted_files:
        fpath = root / rel
        if not fpath.is_file():
            unresolved.append(rel)
            continue

        raw = fpath.read_text(encoding="utf-8", errors="replace")
        if conflict_resolver is not None:
            resolved_by_cb = conflict_resolver(rel, raw)
            if resolved_by_cb is not None and "<<<<<<<" not in resolved_by_cb:
                fpath.write_text(resolved_by_cb, encoding="utf-8")
                _git(["add", rel], cwd=root)
                continue

        # Parse conflict blocks: only auto-resolve trivial identical or one-sided additive hunks
        lines = raw.splitlines(keepends=True)
        out: list[str] = []
        i = 0
        file_ok = True
        while i < len(lines):
            if lines[i].startswith("<<<<<<<"):
                i += 1
                ours: list[str] = []
                theirs: list[str] = []
                while i < len(lines) and not lines[i].startswith("======="):
                    ours.append(lines[i])
                    i += 1
                if i >= len(lines):
                    file_ok = False
                    break
                i += 1  # skip =======
                while i < len(lines) and not lines[i].startswith(">>>>>>>"):
                    theirs.append(lines[i])
                    i += 1
                if i >= len(lines):
                    file_ok = False
                    break
                i += 1  # skip >>>>>>>

                if ours == theirs:
                    out.extend(ours)
                elif not ours:
                    out.extend(theirs)
                elif not theirs:
                    out.extend(ours)
                else:
                    # Semantic conflict: both sides modified the same lines differently
                    file_ok = False
                    break
            else:
                out.append(lines[i])
                i += 1

        if not file_ok:
            unresolved.append(rel)
            continue

        candidate = "".join(out)
        if fpath.suffix.lower() == ".py":
            try:
                ast.parse(candidate)
            except SyntaxError:
                unresolved.append(rel)
                continue

        fpath.write_text(candidate, encoding="utf-8")
        _git(["add", rel], cwd=root)

    if unresolved:
        return False, unresolved

    commit_res = _git(["commit", "--no-edit"], cwd=root)
    return commit_res.returncode == 0, ([] if commit_res.returncode == 0 else conflicted_files)


def run_parallel_worktree_tasks(
    tasks: list[dict],
    worker_fn: Callable,
    conflict_resolver: Callable[[str, str], str | None] | None = None,
) -> dict:
    """FR-07: Run parallel Implementer subagents in isolated git worktrees, auto-merge & resolve conflicts."""
    if not (WORKSPACE_ROOT / ".git").exists():
        return {"error": "Git repository not initialized. Parallel worktrees require a git repo."}

    WORKTREE_BASE.mkdir(parents=True, exist_ok=True)
    batch_id = uuid.uuid4().hex[:6]
    worktrees: list[tuple[str, str, Path, dict]] = []

    try:
        # 1. Create isolated git worktree per task
        for idx, task in enumerate(tasks, start=1):
            branch = f"forge-wt-{batch_id}-{idx}"
            wt_path = WORKTREE_BASE / branch
            res = _git(["worktree", "add", "-b", branch, str(wt_path), "HEAD"])
            if res.returncode != 0:
                return {"error": f"Failed to create worktree '{branch}': {res.stderr.strip()}"}
            worktrees.append((branch, task.get("id", str(idx)), wt_path, task))

        # 2. Execute Implementer subagents concurrently inside their own worktrees
        def _exec_in_wt(item):
            branch, tid, wt_path, task = item
            output = worker_fn(task_description=task["task_description"], workdir=wt_path)
            _git(["add", "-A"], cwd=wt_path)
            _git(["commit", "-m", f"forge(worktree): {tid}"], cwd=wt_path)
            return branch, tid, wt_path, output

        results = []
        with ThreadPoolExecutor(max_workers=min(4, max(1, len(worktrees)))) as pool:
            futures = [pool.submit(_exec_in_wt, item) for item in worktrees]
            for f in futures:
                results.append(f.result())

        # 3. Auto-merge each worktree branch back into current branch
        merged_branches = []
        conflicts = []
        for branch, tid, wt_path, output in results:
            merge_res = _git(["merge", "--no-ff", branch, "-m", f"Merge parallel subagent {branch}"])
            if merge_res.returncode == 0:
                merged_branches.append({"branch": branch, "task_id": tid, "report": output, "auto_resolved": False})
            else:
                resolved_ok, unresolved_files = _auto_resolve_non_semantic_conflicts(
                    WORKSPACE_ROOT, conflict_resolver=conflict_resolver
                )
                if resolved_ok:
                    merged_branches.append({"branch": branch, "task_id": tid, "report": output, "auto_resolved": True})
                else:
                    _git(["merge", "--abort"])
                    conflicts.append(
                        {
                            "branch": branch,
                            "task_id": tid,
                            "unresolved_files": unresolved_files,
                            "conflict_details": (merge_res.stdout + "\n" + merge_res.stderr).strip(),
                        }
                    )

            _git(["worktree", "remove", "--force", str(wt_path)])
            if branch not in [c["branch"] for c in conflicts]:
                _git(["branch", "-D", branch])

        return {
            "status": "conflict_escalation_required" if conflicts else "merged_cleanly",
            "merged": merged_branches,
            "conflicts": conflicts,
        }
    finally:
        for branch, _, wt_path, _ in worktrees:
            if wt_path.exists():
                _git(["worktree", "remove", "--force", str(wt_path)])
        shutil.rmtree(WORKTREE_BASE, ignore_errors=True)
