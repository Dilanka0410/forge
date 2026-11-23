import re
from pathlib import Path
from forge.orchestrator.router import ModelRouter


def load_forge_context(cwd: Path | None = None) -> str:
    """Global (~/.forge/FORGE.md) සහ Project (FORGE.md) instructions load කරනවා (FR-05)."""
    base = (cwd or Path.cwd()).resolve()
    candidates = [
        Path.home() / ".forge" / "FORGE.md",
        base / "FORGE.md",
        base / "FORGE.local.md",
    ]
    sections = []
    for path in candidates:
        if path.is_file():
            content = path.read_text(encoding="utf-8", errors="replace").strip()
            if content:
                sections.append(f"### Instructions from {path.name}\n{content}")

    return "\n\n".join(sections)


def expand_at_mentions(user_input: str, cwd: Path | None = None) -> str:
    """Prompt එකේ '@path/to/file' තිබ්බොත් ඒ file එකේ content එක auto-attach කරනවා."""
    base = (cwd or Path.cwd()).resolve()
    mentions = re.findall(r"@([\w./\\-]+)", user_input)
    attached = []

    for rel_path in mentions:
        target = (base / rel_path).resolve()
        if target.is_file():
            text = target.read_text(encoding="utf-8", errors="replace")
            if len(text) > 8000:
                text = text[:8000] + "\n...[truncated]..."
            attached.append(f"\n--- Attached File: {rel_path} ---\n{text}\n--- End of {rel_path} ---")

    if attached:
        return user_input + "\n" + "\n".join(attached)
    return user_input


def compact_messages(messages: list[dict], router: ModelRouter) -> list[dict]:
    """Chat history එක දිග වැඩි වුණාම පරණ messages summarize කරලා token ඉතුරු කරනවා (FR-06)."""
    if len(messages) <= 6:
        return messages

    system_msg = messages[0]
    recent_msgs = messages[-4:]
    old_msgs = messages[1:-4]

    summary_prompt = [
        {"role": "system", "content": "Summarize the following coding session concisely, keeping all file paths, decisions, and pending tasks."},
        {"role": "user", "content": str(old_msgs)[:15000]},
    ]
    resp = router.chat(summary_prompt)
    summary_text = resp.choices[0].message.content or "Previous context compacted."

    return [
        system_msg,
        {"role": "assistant", "content": f"[Compacted Session Summary]\n{summary_text}"},
        *recent_msgs,
    ]