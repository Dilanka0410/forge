from pathlib import Path
import yaml
from forge.sandbox.guard import WORKSPACE_ROOT, redact_secrets


def _skill_dirs(cwd: Path | None = None) -> list[Path]:
    base = (cwd or WORKSPACE_ROOT).resolve()
    return [
        Path.home() / ".forge" / "skills",
        base / ".forge" / "skills",
    ]


def _parse_frontmatter(raw: str) -> tuple[dict, str]:
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            meta = yaml.safe_load(parts[1]) or {}
            if isinstance(meta, dict):
                return meta, parts[2].strip()
    return {}, raw.strip()


def list_skill_frontmatters(cwd: Path | None = None) -> list[dict[str, str]]:
    """FR-16: Return ONLY skill name & description frontmatter (lazy loading)."""
    found: dict[str, dict[str, str]] = {}
    for sdir in _skill_dirs(cwd):
        if not sdir.is_dir():
            continue
        candidates = list(sdir.glob("*/SKILL.md")) + list(sdir.glob("*.md"))
        for md_path in sorted(candidates):
            try:
                raw = md_path.read_text(encoding="utf-8", errors="replace")
                meta, _ = _parse_frontmatter(raw)
                default_name = md_path.parent.name if md_path.name == "SKILL.md" else md_path.stem
                name = str(meta.get("name", default_name)).strip()
                desc = str(meta.get("description", "No description provided.")).strip()
                found[name] = {
                    "name": name,
                    "description": redact_secrets(desc),
                    "path": str(md_path),
                }
            except Exception:
                continue
    return list(found.values())


def format_skills_index_prompt(cwd: Path | None = None) -> str:
    """Render minimal frontmatter index for system prompt without loading skill bodies."""
    skills = list_skill_frontmatters(cwd)
    if not skills:
        return ""
    lines = ["## Available Skills (Lazy-loaded; call UseSkill(name=...) when relevant)"]
    for s in skills:
        lines.append(f"- `{s['name']}`: {s['description']}")
    return "\n".join(lines)


def load_skill(name: str, cwd: Path | None = None) -> dict:
    """FR-16: Lazily load the full SKILL.md body only when invoked."""
    target_name = name.strip().lower()
    for s in list_skill_frontmatters(cwd):
        if s["name"].lower() == target_name:
            raw = Path(s["path"]).read_text(encoding="utf-8", errors="replace")
            _, body = _parse_frontmatter(raw)
            return {
                "name": s["name"],
                "description": s["description"],
                "instructions": redact_secrets(body),
            }
    return {"error": f"Skill '{name}' not found.", "error_type": "not_found"}
