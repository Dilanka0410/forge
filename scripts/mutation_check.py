"""Offline AST mutation tester for FORGE core modules (NFR Quality: >= 60% mutation score)."""

import ast
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TARGET_MAP = {
    "src/forge/sandbox/guard.py": [
        "tests/test_red_team.py",
        "tests/test_mutation_killers.py",
        "-k",
        "not untrusted_mcp",
    ],
    "src/forge/policy/permissions.py": [
        "tests/test_red_team.py",
        "tests/test_forge_core.py",
        "tests/test_mutation_killers.py",
        "-k",
        "not untrusted_mcp",
    ],
    "src/forge/tools/file_tools.py": [
        "tests/test_forge_core.py",
        "tests/test_mutation_killers.py",
    ],
    "src/forge/context/loader.py": [
        "tests/test_forge_core.py",
        "tests/test_new_capabilities.py",
        "-k",
        "context or cache or compaction",
    ],
    "src/forge/state/checkpoints.py": [
        "tests/test_forge_core.py",
        "tests/test_mutation_killers.py",
    ],
    "src/forge/orchestrator/verify.py": [
        "tests/test_mutation_killers.py",
        "tests/test_red_team.py",
        "-k",
        "git_force_push or verify_workspace",
    ],
}


def _generate_mutations(source: str, limit_per_file: int = 5) -> list[tuple[str, str]]:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    mutants: list[tuple[str, str]] = []
    seen_lines: set[int] = set()

    for node in ast.walk(tree):
        if len(mutants) >= limit_per_file:
            break
        ln = getattr(node, "lineno", 0) - 1
        if ln < 0 or ln >= len(lines) or ln in seen_lines:
            continue
        orig = lines[ln]
        # Skip keyword config flags (exist_ok=True, capture_output=True, etc.) and module-level globals
        if any(kw in orig for kw in ("exist_ok=", "parents=", "capture_output=", "text=", "follow_symlinks=", "encoding=", "_FAILED =")):
            continue

        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            op = node.ops[0]
            if isinstance(op, ast.Eq) and "==" in orig:
                seen_lines.add(ln)
                mutants.append((f"line {ln + 1}: == -> !=", "".join(lines[:ln] + [orig.replace("==", "!=", 1)] + lines[ln + 1 :])))
            elif isinstance(op, ast.NotEq) and "!=" in orig:
                seen_lines.add(ln)
                mutants.append((f"line {ln + 1}: != -> ==", "".join(lines[:ln] + [orig.replace("!=", "==", 1)] + lines[ln + 1 :])))
            elif isinstance(op, ast.LtE) and "<=" in orig:
                seen_lines.add(ln)
                mutants.append((f"line {ln + 1}: <= -> >", "".join(lines[:ln] + [orig.replace("<=", ">", 1)] + lines[ln + 1 :])))
            elif isinstance(op, ast.GtE) and ">=" in orig:
                seen_lines.add(ln)
                mutants.append((f"line {ln + 1}: >= -> <", "".join(lines[:ln] + [orig.replace(">=", "<", 1)] + lines[ln + 1 :])))
        elif isinstance(node, ast.Return) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, bool):
            if node.value.value is True and "return True" in orig:
                seen_lines.add(ln)
                mutants.append((f"line {ln + 1}: return True -> return False", "".join(lines[:ln] + [orig.replace("return True", "return False", 1)] + lines[ln + 1 :])))
            elif node.value.value is False and "return False" in orig:
                seen_lines.add(ln)
                mutants.append((f"line {ln + 1}: return False -> return True", "".join(lines[:ln] + [orig.replace("return False", "return True", 1)] + lines[ln + 1 :])))

    return mutants


def run_mutation_suite() -> int:
    root = Path.cwd()
    killed = 0
    total = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        work = Path(tmpdir) / "repo"
        shutil.copytree(root / "src", work / "src")
        shutil.copytree(root / "tests", work / "tests")
        shutil.copy2(root / "pyproject.toml", work / "pyproject.toml")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(work / "src")

        for rel, test_args in TARGET_MAP.items():
            fpath = work / rel
            original = fpath.read_text(encoding="utf-8")
            mutants = _generate_mutations(original, limit_per_file=5)
            try:
                for desc, mutated_src in mutants:
                    total += 1
                    fpath.write_text(mutated_src, encoding="utf-8")
                    try:
                        proc = subprocess.run(
                            [sys.executable, "-m", "pytest", *test_args, "-x", "-q"],
                            cwd=str(work),
                            env=env,
                            capture_output=True,
                            text=True,
                            timeout=15,
                        )
                        is_killed = proc.returncode != 0
                    except subprocess.TimeoutExpired:
                        is_killed = True  # Timeout / infinite loop mutant caught

                    if is_killed:
                        killed += 1
                        print(f"[KILLED] {rel} ({desc})", flush=True)
                    else:
                        print(f"[SURVIVED] {rel} ({desc})", flush=True)
            finally:
                fpath.write_text(original, encoding="utf-8")

    score = (killed / total * 100.0) if total else 0.0
    print(f"\nMutation Score: {killed}/{total} ({score:.1f}%)", flush=True)
    return 0 if score >= 60.0 else 1


if __name__ == "__main__":
    raise SystemExit(run_mutation_suite())
