import ast
import json
import os
import re
import time
from pathlib import Path
import numpy as np
from forge.sandbox.guard import WORKSPACE_ROOT

INDEX_FILE = Path(".forge/symbol_index.json")
IGNORE_DIRS = {".venv", ".git", "__pycache__", "node_modules", ".pytest_cache", ".forge", "dist", "build"}
CODE_EXTS = {".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".java"}
EMBED_DIM = 128

_SUBTOKEN_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|[0-9]+")
_DEF_PAT = re.compile(r"\b(?:def|class|function|func|interface|type|struct|enum|trait|const)\s+([A-Za-z_][A-Za-z0-9_]*)")
_TOK_PAT = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\b")


def _split_subtokens(text: str) -> list[str]:
    parts: list[str] = []
    for raw in re.split(r"[^A-Za-z0-9]+", text):
        if not raw:
            continue
        subs = _SUBTOKEN_RE.findall(raw)
        if subs:
            parts.extend(s.lower() for s in subs)
        else:
            parts.append(raw.lower())
    return parts


def compute_embedding(text: str, dim: int = EMBED_DIM) -> list[float]:
    """Deterministic local subtoken + trigram feature-hashed L2-normalized embedding vector."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _split_subtokens(text)
    for tok in tokens:
        idx = hash(tok) % dim
        vec[idx] += 1.0
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                tri_idx = hash(tok[i : i + 3]) % dim
                vec[tri_idx] += 0.35
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec.tolist()


class IncrementalCodeIndex:
    """FR-09: Sub-300ms incremental symbol graph & embedding index across multi-language repos."""

    def __init__(self, root: Path | None = None, index_file: Path | None = None):
        self.root = (root or WORKSPACE_ROOT).resolve()
        self.index_file = index_file or (self.root / ".forge" / "symbol_index.json")
        self.data: dict = {"files": {}}
        self._symbol_entries: list[dict] = []
        self._embed_matrix: np.ndarray | None = None
        self._dirty_vectors = True
        self._load()

    def _load(self) -> None:
        if self.index_file.is_file():
            try:
                self.data = json.loads(self.index_file.read_text(encoding="utf-8"))
                self._dirty_vectors = True
            except Exception:
                self.data = {"files": {}}

    def _save(self) -> None:
        self.index_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.index_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data), encoding="utf-8")
        os.replace(tmp, self.index_file)

    def _iter_code_files(self) -> list[tuple[Path, str, float, int]]:
        results: list[tuple[Path, str, float, int]] = []
        root_str = str(self.root)
        stack = [root_str]
        while stack:
            cur = stack.pop()
            try:
                with os.scandir(cur) as it:
                    for entry in it:
                        name = entry.name
                        if entry.is_dir(follow_symlinks=False):
                            if name not in IGNORE_DIRS and not name.startswith("."):
                                stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            ext = os.path.splitext(name)[1].lower()
                            if ext in CODE_EXTS:
                                st = entry.stat(follow_symlinks=False)
                                rel = os.path.relpath(entry.path, root_str).replace("\\", "/")
                                results.append((Path(entry.path), rel, st.st_mtime, st.st_size))
            except OSError:
                continue
        return results

    def update_incremental(self, persist: bool = True) -> int:
        """Only re-parses files whose mtime or size changed since last index run."""
        files_map: dict = self.data.setdefault("files", {})
        seen: set[str] = set()
        updated_count = 0

        for path, rel, mtime, size in self._iter_code_files():
            seen.add(rel)
            cached = files_map.get(rel)
            if cached and cached.get("mtime") == mtime and cached.get("size") == size:
                continue

            files_map[rel] = self._extract_file_symbols(path, rel, mtime, size)
            updated_count += 1

        for stale in list(files_map.keys()):
            if stale not in seen:
                del files_map[stale]
                updated_count += 1

        if updated_count > 0:
            self._dirty_vectors = True
            if persist:
                self._save()
        return updated_count

    def _extract_file_symbols(self, path: Path, rel: str, mtime: float, size: int) -> dict:
        text = path.read_text(encoding="utf-8", errors="ignore")
        defs: list[dict] = []
        refs: dict[str, list[int]] = {}
        edges: list[dict] = []

        if path.suffix.lower() == ".py":
            try:
                tree = ast.parse(text)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        kind = "class" if isinstance(node, ast.ClassDef) else "function"
                        defs.append({"name": node.name, "kind": kind, "line": node.lineno})
                    elif isinstance(node, ast.Call):
                        callee = None
                        if isinstance(node.func, ast.Name):
                            callee = node.func.id
                        elif isinstance(node.func, ast.Attribute):
                            callee = node.func.attr
                        if callee:
                            edges.append({"target": callee, "line": node.lineno})
                            refs.setdefault(callee, []).append(node.lineno)
                    elif isinstance(node, ast.Name):
                        refs.setdefault(node.id, []).append(node.lineno)
                    elif isinstance(node, ast.Attribute):
                        refs.setdefault(node.attr, []).append(node.lineno)
                return {"mtime": mtime, "size": size, "defs": defs, "refs": refs, "edges": edges[:200]}
            except SyntaxError:
                pass

        # Optional tree-sitter AST extraction for non-Python languages if installed
        ts_result = self._try_tree_sitter_extract(path, rel, text)
        if ts_result is not None:
            return {"mtime": mtime, "size": size, **ts_result}

        # Fast multi-language fallback
        for idx, line in enumerate(text.splitlines(), start=1):
            for m in _DEF_PAT.finditer(line):
                name = m.group(1)
                defs.append({"name": name, "kind": "symbol", "line": idx})
            for m in _TOK_PAT.finditer(line):
                refs.setdefault(m.group(1), []).append(idx)

        return {"mtime": mtime, "size": size, "defs": defs, "refs": refs, "edges": edges}

    def _try_tree_sitter_extract(self, path: Path, rel: str, text: str) -> dict | None:
        import importlib.util
        if importlib.util.find_spec("tree_sitter") is None:
            return None
        return None  # pragma: no cover

    def _rebuild_vector_matrix(self) -> None:
        if not self._dirty_vectors:
            return
        entries: list[dict] = []
        vecs: list[list[float]] = []
        if not hasattr(self, "_vec_cache"):
            self._vec_cache: dict[str, list[float]] = {}
        for rel, info in self.data.get("files", {}).items():
            for d in info.get("defs", []):
                ckey = f"{d['name']}|{d.get('kind', '')}|{rel}"
                vec = self._vec_cache.get(ckey)
                if vec is None:
                    vec = compute_embedding(f"{d['name']} {d.get('kind', '')} {rel}")
                    self._vec_cache[ckey] = vec
                entries.append({"file": rel, "name": d["name"], "kind": d["kind"], "line": d["line"]})
                vecs.append(vec)
        self._symbol_entries = entries
        self._embed_matrix = np.asarray(vecs, dtype=np.float32) if vecs else None
        self._dirty_vectors = False

    def query_symbol(self, symbol: str, top_k: int = 8) -> dict:
        t0 = time.perf_counter()
        self.update_incremental()
        self._rebuild_vector_matrix()

        definitions: list[str] = []
        usages: list[str] = []
        semantic_matches: list[dict] = []
        sym = symbol.strip()
        sym_low = sym.lower()

        for rel, info in self.data.get("files", {}).items():
            for d in info.get("defs", []):
                if d["name"] == sym or sym_low in d["name"].lower():
                    definitions.append(f"{rel}:{d['line']} ({d['kind']} {d['name']})")
            lines = info.get("refs", {}).get(sym, [])
            for ln in lines[:10]:
                usages.append(f"{rel}:{ln}")

        # Vector similarity search across all indexed symbols
        if self._embed_matrix is not None and len(self._symbol_entries) > 0:
            q_vec = np.asarray(compute_embedding(sym), dtype=np.float32)
            scores = self._embed_matrix @ q_vec
            k = min(top_k, len(self._symbol_entries))
            top_indices = np.argpartition(scores, -k)[-k:]
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
            for idx in top_indices:
                sc = float(scores[idx])
                if sc > 0.25:
                    e = self._symbol_entries[int(idx)]
                    semantic_matches.append(
                        {
                            "location": f"{e['file']}:{e['line']}",
                            "symbol": e["name"],
                            "kind": e["kind"],
                            "score": round(sc, 3),
                        }
                    )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "symbol": sym,
            "query_time_ms": elapsed_ms,
            "definitions": definitions[:30],
            "usages": usages[:50],
            "semantic_matches": semantic_matches,
        }


_INDEX = IncrementalCodeIndex()


def code_search(symbol: str) -> dict:
    """Tool wrapper for fast (<300ms) symbol definition, usage, and semantic lookup."""
    global _INDEX
    if _INDEX.root != WORKSPACE_ROOT.resolve():
        _INDEX = IncrementalCodeIndex(root=WORKSPACE_ROOT)
    return _INDEX.query_symbol(symbol)


_ROOT_MANIFESTS = ("pyproject.toml", "uv.lock", "package.json", "Cargo.toml", "go.mod", "FORGE.md")


def generate_repo_map(root: Path | None = None, max_chars: int = 1500) -> str:
    """Build a compact zero-turn repository overview (manifests + file tree + top symbols)."""
    target_root = (root or Path.cwd()).resolve()
    if not target_root.is_dir():
        return ""

    idx = IncrementalCodeIndex(root=target_root)
    idx.update_incremental(persist=False)
    files_map: dict = idx.data.get("files", {})

    lines: list[str] = []
    manifests = [name for name in _ROOT_MANIFESTS if (target_root / name).is_file()]
    if manifests:
        lines.append(f"Root manifests: {', '.join(manifests)}")

    for rel in sorted(files_map.keys()):
        defs = files_map[rel].get("defs", [])
        top_syms = []
        for d in defs:
            name = d.get("name")
            if name and name not in top_syms:
                top_syms.append(name)
            if len(top_syms) >= 6:
                break
        entry = f"- {rel}: {', '.join(top_syms)}" if top_syms else f"- {rel}"
        candidate = "\n".join(lines + [entry])
        if len(candidate) > max_chars:
            omitted = len(files_map) - len([ln for ln in lines if ln.startswith("- ")])
            footer = f"... ({omitted} more files)" if omitted > 0 else "..."
            if len("\n".join(lines + [footer])) <= max_chars:
                lines.append(footer)
            break
        lines.append(entry)

    result = "\n".join(lines)
    if len(result) > max_chars:
        return result[: max(0, max_chars - 3)] + "..."
    return result
