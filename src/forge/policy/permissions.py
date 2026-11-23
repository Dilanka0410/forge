import re
import shlex
from enum import Enum
from rich.console import Console

console = Console()


class PermissionMode(str, Enum):
    ASK = "ask"
    ACCEPT_EDITS = "accept-edits"
    PLAN = "plan"
    BYPASS = "bypass"


READ_ONLY_TOOLS = {"Read", "Glob", "Grep"}
EDIT_TOOLS = {"Write", "Edit"}

DESTRUCTIVE_EXECUTABLES = {
    "rm", "rmdir", "del", "rd", "format", "mkfs", "dd",
    "shutdown", "reboot", "chmod", "chown", "remove-item", "iex",
}
SAFE_READ_COMMANDS = {
    "ls", "dir", "pwd", "echo", "cat", "type", "which", "where", "pytest",
}


def inspect_shell_command(command: str) -> tuple[str, str]:
    """Shell command එක operators (&&, |, ;) වලින් කඩලා token-level risk එක බලනවා."""
    segments = re.split(r"\s*(?:&&|\|\||;|\|)\s*", command.strip())
    highest_risk = "SAFE"
    reasons = []

    for seg in segments:
        if not seg:
            continue
        try:
            tokens = shlex.split(seg, posix=False)
        except ValueError:
            return "HIGH", "Unbalanced quotes or complex shell syntax"

        if not tokens:
            continue

        exe = tokens[0].lower()
        sub_args = " ".join(tokens[1:]).lower()

        if exe in DESTRUCTIVE_EXECUTABLES:
            return "HIGH", f"Destructive command detected: '{exe}'"

        if exe == "git" and any(flag in sub_args for flag in ("push --force", "push -f", "reset --hard", "clean -f")):
            return "HIGH", f"Destructive git operation: '{seg}'"

        is_safe_git = exe == "git" and len(tokens) > 1 and tokens[1].lower() in ("status", "diff", "log", "branch")
        if exe not in SAFE_READ_COMMANDS and not is_safe_git:
            highest_risk = "MODERATE"
            reasons.append(f"Executes '{exe}'")

    return highest_risk, (", ".join(reasons) if reasons else "Read-only command")


class PermissionEngine:
    def __init__(self, mode: PermissionMode = PermissionMode.ASK):
        self.mode = mode
        self.always_allowed_tools: set[str] = set()

    def check(self, tool_name: str, args: dict) -> tuple[bool, str]:
        """Tool එක run කරන්න අවසර තියෙනවද බලනවා. (allowed, reason)"""
        if tool_name in READ_ONLY_TOOLS:
            return True, "Read-only tool"

        if self.mode == PermissionMode.PLAN:
            return False, f"Blocked: '{tool_name}' is not allowed in 'plan' (read-only) mode."

        if self.mode == PermissionMode.BYPASS:
            return True, "Bypass mode active"

        if self.mode == PermissionMode.ACCEPT_EDITS and tool_name in EDIT_TOOLS:
            return True, "Auto-approved under 'accept-edits' mode"

        if tool_name in self.always_allowed_tools:
            return True, "Approved via session allowlist"

        if tool_name == "Bash":
            cmd = args.get("command", "")
            risk, reason = inspect_shell_command(cmd)
            color = "red" if risk == "HIGH" else ("yellow" if risk == "MODERATE" else "green")
            console.print(
                f"\n[bold {color}][Permission Required - {risk} RISK][/bold {color}] "
                f"Bash: [cyan]{cmd}[/cyan] ({reason})"
            )
        else:
            target = args.get("path", "")
            console.print(f"\n[bold yellow][Permission Required][/bold yellow] {tool_name} -> [cyan]{target}[/cyan]")

        choice = console.input("Allow? (y)es / (n)o / (a)lways for this tool: ").strip().lower()
        if choice == "y":
            return True, "Approved by user"
        if choice == "a":
            self.always_allowed_tools.add(tool_name)
            return True, "Always approved for session"

        return False, f"Permission denied by user for '{tool_name}'."