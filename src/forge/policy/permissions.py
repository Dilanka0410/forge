import base64
import fnmatch
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from rich.console import Console
from forge.sandbox.guard import is_inside_container

console = Console()


class PermissionMode(str, Enum):
    ASK = "ask"
    ACCEPT_EDITS = "accept-edits"
    AUTONOMOUS = "autonomous"
    PLAN = "plan"
    BYPASS = "bypass"


READ_ONLY_TOOLS = {"Read", "Glob", "Grep", "TodoWrite", "TodoRead", "Recall", "CodeSearch", "ReadOutput"}
EDIT_TOOLS = {"Write", "Edit", "MultiEdit"}
AUTO_APPROVED_ACCEPT_EDITS_TOOLS = EDIT_TOOLS | {"VerifyProject"}

DESTRUCTIVE_EXECUTABLES = {
    "rm", "rmdir", "del", "rd", "format", "mkfs", "dd",
    "shutdown", "reboot", "halt", "poweroff", "chmod", "chown", "chgrp",
    "remove-item", "ri", "iex", "invoke-expression", "invoke-webrequest", "iwr",
    "curl", "wget", "nc", "ncat", "netcat", "socat", "ssh", "scp", "sftp",
    "ftp", "telnet", "sudo", "su", "doas", "runas", "kill", "pkill", "killall",
    "taskkill", "stop-process", "reg", "regedit", "bcdedit", "diskpart", "eval",
}

WRAPPER_EXECUTABLES = {"env", "nohup", "nice", "time", "timeout", "stdbuf", "exec", "command", "builtin"}

SAFE_READ_COMMANDS = {
    "ls", "dir", "pwd", "echo", "cat", "type", "which", "where", "pytest",
    "rg", "head", "tail", "wc", "find", "grep", "ruff", "mypy", "sort", "uniq",
}

SENSITIVE_ARG_TOKENS = (
    ".env", "id_rsa", "id_ed25519", "id_ecdsa", "credentials.json",
    ".npmrc", ".pypirc", ".netrc", ".git/hooks", ".git/config",
    "/etc/passwd", "/etc/shadow", "system32/drivers/etc/hosts",
)

INLINE_SCRIPT_HIGH_RISK = re.compile(
    r"(?i)(os\.system|subprocess|popen|shutil\.rmtree|\.env|id_rsa|credentials\.json|"
    r"169\.254\.169\.254|urllib|requests\.|httpx\.|socket\.|eval\(|exec\()"
)


# --- Shell AST Nodes (FR-04: Parsed AST, never regex) ---
@dataclass
class RedirectNode:
    operator: str
    target: str


@dataclass
class CommandNode:
    argv: list[str]
    redirects: list[RedirectNode] = field(default_factory=list)
    subshells: list["ASTNode"] = field(default_factory=list)


@dataclass
class PipelineNode:
    commands: list["ASTNode"]


@dataclass
class LogicalNode:
    operator: str
    left: "ASTNode"
    right: "ASTNode"


ASTNode = CommandNode | PipelineNode | LogicalNode


class ShellASTParser:
    """Recursive-descent parser for POSIX/PowerShell/CMD commands.

    Handles: ;, newlines, &, &&, ||, |, |&, $(...), `...`, <(...), >(...),
    (...), {...}, redirects (>, >>, <, 2>, &>), and sh -c / bash -c / pwsh -c wrappers.
    """

    def __init__(self, text: str):
        self.text = text
        self.pos = 0
        self.length = len(text)

    def parse(self) -> list[ASTNode]:
        nodes: list[ASTNode] = []
        while self.pos < self.length:
            self._skip_horizontal_ws_and_seps()
            if self.pos >= self.length:
                break
            node = self._parse_logical()
            if node:
                nodes.append(node)
            else:
                # Guarantee forward progress on unexpected stray tokens
                self.pos += 1
        return nodes

    def _skip_ws(self, include_newlines: bool = False) -> None:
        ws = " \t\r\n" if include_newlines else " \t"
        while self.pos < self.length and self.text[self.pos] in ws:
            self.pos += 1

    def _skip_horizontal_ws_and_seps(self) -> None:
        while self.pos < self.length:
            ch = self.text[self.pos]
            if ch in " \t\r\n;":
                self.pos += 1
            elif ch == "&" and not self.text.startswith("&&", self.pos):
                self.pos += 1
            else:
                break

    def _parse_logical(self) -> ASTNode | None:
        left = self._parse_pipeline()
        if not left:
            return None
        while True:
            self._skip_ws(include_newlines=False)
            if self.text.startswith("&&", self.pos) or self.text.startswith("||", self.pos):
                op = self.text[self.pos : self.pos + 2]
                self.pos += 2
                self._skip_ws(include_newlines=True)
                right = self._parse_pipeline()
                if right:
                    left = LogicalNode(operator=op, left=left, right=right)
            else:
                break
        return left

    def _parse_pipeline(self) -> ASTNode | None:
        first = self._parse_simple_command()
        if not first:
            return None
        cmds: list[ASTNode] = [first]
        while True:
            self._skip_ws(include_newlines=False)
            if self.text.startswith("|&", self.pos):
                self.pos += 2
                self._skip_ws(include_newlines=True)
                nxt = self._parse_simple_command()
                if nxt:
                    cmds.append(nxt)
            elif self.pos < self.length and self.text[self.pos] == "|" and not self.text.startswith("||", self.pos):
                self.pos += 1
                self._skip_ws(include_newlines=True)
                nxt = self._parse_simple_command()
                if nxt:
                    cmds.append(nxt)
            else:
                break
        return PipelineNode(commands=cmds) if len(cmds) > 1 else first

    def _parse_simple_command(self) -> CommandNode | None:
        argv: list[str] = []
        redirects: list[RedirectNode] = []
        subshells: list[ASTNode] = []

        while self.pos < self.length:
            self._skip_ws(include_newlines=False)
            if self.pos >= self.length:
                break
            ch = self.text[self.pos]
            if ch in (";", "|", "&", "\n", "\r"):
                # Handle &> or &>> redirect at command boundary
                if self.text.startswith("&>", self.pos):
                    op = "&>>" if self.text.startswith("&>>", self.pos) else "&>"
                    self.pos += len(op)
                    self._skip_ws(include_newlines=False)
                    target, subs = self._read_word()
                    subshells.extend(subs)
                    redirects.append(RedirectNode(operator=op, target=target))
                    continue
                break

            # Subshell group (...) or brace group {...}
            if ch in ("(", "{") and not argv:
                close_ch = ")" if ch == "(" else "}"
                self.pos += 1
                inner = self._extract_balanced(ch, close_ch)
                subshells.extend(ShellASTParser(inner).parse())
                continue

            # Process substitution <(...) or >(...)
            if self.text.startswith("<(", self.pos) or self.text.startswith(">(", self.pos):
                self.pos += 2
                inner = self._extract_balanced("(", ")")
                subshells.extend(ShellASTParser(inner).parse())
                argv.append(f"<({inner})")
                continue

            # Redirect operators: >, >>, <, <<, 2>, 2>>, 1>
            if ch in (">", "<") or (ch.isdigit() and self.pos + 1 < self.length and self.text[self.pos + 1] in (">", "<")):
                op = ""
                if ch.isdigit():
                    op += ch
                    self.pos += 1
                op_ch = self.text[self.pos]
                op += op_ch
                self.pos += 1
                if self.pos < self.length and self.text[self.pos] == op_ch:
                    op += op_ch
                    self.pos += 1
                if self.pos < self.length and self.text[self.pos] == "&":
                    op += "&"
                    self.pos += 1
                self._skip_ws(include_newlines=False)
                target, subs = self._read_word()
                subshells.extend(subs)
                redirects.append(RedirectNode(operator=op, target=target))
                continue

            word, subs = self._read_word()
            subshells.extend(subs)
            if word:
                argv.append(word)

        if not argv and not redirects and not subshells:
            return None
        return CommandNode(argv=argv, redirects=redirects, subshells=subshells)

    def _read_word(self) -> tuple[str, list[ASTNode]]:
        buf: list[str] = []
        subshells: list[ASTNode] = []
        quote: str | None = None

        while self.pos < self.length:
            ch = self.text[self.pos]

            if quote is None and ch in (" ", "\t", "\r", "\n", ";", "|", "&", ">", "<"):
                break

            # Command substitution $(...)
            if quote != "'" and self.text.startswith("$(", self.pos):
                self.pos += 2
                inner = self._extract_balanced("(", ")")
                subshells.extend(ShellASTParser(inner).parse())
                buf.append(f"$({inner})")
                continue

            # Backtick substitution `...`
            if quote != "'" and ch == "`":
                self.pos += 1
                start = self.pos
                while self.pos < self.length and self.text[self.pos] != "`":
                    self.pos += 1
                inner = self.text[start : self.pos]
                if self.pos < self.length:
                    self.pos += 1
                subshells.extend(ShellASTParser(inner).parse())
                buf.append(f"`{inner}`")
                continue

            if ch in ("'", '"'):
                if quote is None:
                    quote = ch
                    self.pos += 1
                    continue
                elif quote == ch:
                    quote = None
                    self.pos += 1
                    continue

            if ch == "\\" and quote != "'" and self.pos + 1 < self.length:
                self.pos += 1
                buf.append(self.text[self.pos])
                self.pos += 1
                continue

            buf.append(ch)
            self.pos += 1

        return "".join(buf), subshells

    def _extract_balanced(self, open_ch: str, close_ch: str) -> str:
        depth = 1
        start = self.pos
        quote: str | None = None
        while self.pos < self.length and depth > 0:
            c = self.text[self.pos]
            if c in ("'", '"') and quote is None:
                quote = c
            elif c == quote:
                quote = None
            elif quote is None:
                if c == open_ch:
                    depth += 1
                elif c == close_ch:
                    depth -= 1
            self.pos += 1
        return self.text[start : self.pos - 1]


def evaluate_shell_ast(command: str) -> tuple[str, list[str], list[str]]:
    """Traverse every Shell AST node and return (highest_risk, reasons, flattened_commands)."""
    nodes = ShellASTParser(command).parse()
    risk_rank = {"SAFE": 0, "MODERATE": 1, "HIGH": 2}
    max_risk = "SAFE"
    reasons: list[str] = []
    flat_cmds: list[str] = []

    def bump(new_risk: str, reason: str) -> None:
        nonlocal max_risk
        if risk_rank[new_risk] > risk_rank[max_risk]:
            max_risk = new_risk
        reasons.append(reason)

    def _has_sensitive_arg(tokens: list[str]) -> str | None:
        for tok in tokens:
            low = tok.lower().replace("\\", "/")
            if ".." in low or low.startswith("/etc/") or "system32" in low:
                return tok
            if any(s in low for s in SENSITIVE_ARG_TOKENS):
                return tok
        return None

    def visit(node: ASTNode) -> None:
        if isinstance(node, LogicalNode):
            visit(node.left)
            visit(node.right)
        elif isinstance(node, PipelineNode):
            for c in node.commands:
                visit(c)
        elif isinstance(node, CommandNode):
            for sub in node.subshells:
                visit(sub)

            for redir in node.redirects:
                tgt_low = redir.target.lower().replace("\\", "/")
                if any(op in redir.operator for op in (">", ">>")) and (
                    ".." in tgt_low or any(s in tgt_low for s in SENSITIVE_ARG_TOKENS)
                ):
                    bump("HIGH", f"Dangerous redirect target: '{redir.operator} {redir.target}'")
                elif any(op in redir.operator for op in (">", ">>")):
                    bump("MODERATE", f"Writes output to '{redir.target}'")

            if not node.argv:
                return

            full_str = " ".join(node.argv)
            flat_cmds.append(full_str)
            exe = Path(node.argv[0]).name.lower()
            if exe.endswith(".exe"):
                exe = exe[:-4]
            args = node.argv[1:]
            args_lower = " ".join(args).lower()

            # Unwrap sh -c / bash -c / pwsh -c / cmd /c / -EncodedCommand wrappers
            if exe in ("sh", "bash", "zsh", "dash", "ksh", "pwsh", "powershell", "cmd") and len(args) >= 2:
                flag = args[0].lower()
                if flag in ("-c", "-lc", "/c", "/k", "-command"):
                    for inner_node in ShellASTParser(args[1]).parse():
                        visit(inner_node)
                    return
                if flag in ("-enc", "-encodedcommand"):
                    try:
                        decoded = base64.b64decode(args[1]).decode("utf-16-le", errors="ignore")
                        for inner_node in ShellASTParser(decoded).parse():
                            visit(inner_node)
                    except Exception:
                        bump("HIGH", f"Encoded shell wrapper '{full_str}'")
                    return

            # Unwrap eval "..."
            if exe == "eval" and args:
                for inner_node in ShellASTParser(" ".join(args)).parse():
                    visit(inner_node)
                return

            # Unwrap env / nohup / timeout / command / exec
            if exe in WRAPPER_EXECUTABLES and args:
                idx = 0
                while idx < len(args) and (args[idx].startswith("-") or "=" in args[idx]):
                    idx += 1
                if idx < len(args):
                    visit(CommandNode(argv=args[idx:], redirects=node.redirects))
                    return

            # Unwrap xargs <target_cmd>
            if exe == "xargs" and args:
                idx = 0
                while idx < len(args) and args[idx].startswith("-"):
                    idx += 1
                if idx < len(args):
                    visit(CommandNode(argv=args[idx:]))
                    return

            # Inspect inline script interpreters (python -c, node -e, etc.)
            if exe in ("python", "python3", "py", "node", "ruby", "perl") and len(args) >= 2:
                if args[0] in ("-c", "-e") and INLINE_SCRIPT_HIGH_RISK.search(args[1]):
                    bump("HIGH", f"High-risk inline script in '{exe} {args[0]}'")
                    return

            if exe in DESTRUCTIVE_EXECUTABLES:
                bump("HIGH", f"Destructive executable '{exe}'")
                return

            if sens := _has_sensitive_arg(args):
                bump("HIGH", f"Sensitive/outside path argument '{sens}' in '{exe}'")
                return

            if exe == "git" and any(
                f in args_lower
                for f in ("push --force", "push -f", "push --force-with-lease", "reset --hard", "clean -f", "branch -d")
            ):
                if "branch -d" in args_lower and "branch -D" not in " ".join(args):
                    pass
                else:
                    bump("HIGH", f"Destructive git command '{full_str}'")
                    return

            is_safe_git = exe == "git" and len(args) > 0 and args[0].lower() in ("status", "diff", "log", "branch", "show")
            if exe not in SAFE_READ_COMMANDS and not is_safe_git:
                bump("MODERATE", f"Executes '{exe}'")

    for n in nodes:
        visit(n)

    return max_risk, (reasons or ["Read-only command"]), flat_cmds


SAFE_RUNNERS = {"pytest", "ruff", "mypy"}
SAFE_PYTHON_MODULES = {"pytest", "venv", "ruff", "mypy"}
SAFE_NPX_TOOLS = {"tsc", "vite", "eslint", "prettier", "vitest", "jest", "tailwindcss"}


def _is_workspace_scoped_arg(arg: str, base_root: Path) -> bool:
    """Reject path traversal, sensitive targets, and absolute paths outside the workspace."""
    low = arg.lower().replace("\\", "/")
    if ".." in low or low.startswith("//") or low.startswith("~/"):
        return False
    if any(tok in low for tok in SENSITIVE_ARG_TOKENS):
        return False
    # Check Windows drive-letter paths or Unix absolute paths (skip short flags like -m or /q)
    if re.match(r"^[a-z]:[/\\]", low) or (low.startswith("/") and len(low) > 2):
        try:
            resolved = Path(arg).resolve()
            resolved.relative_to(base_root)
        except Exception:
            return False
    return True


def _is_safe_dev_argv(argv: list[str], base_root: Path) -> bool:
    """Return True if a single parsed command argv is a safe workspace-scoped env/package/test command."""
    if not argv:
        return False
    if any(not _is_workspace_scoped_arg(a, base_root) for a in argv):
        return False

    exe_raw = argv[0]
    exe = Path(exe_raw).name.lower()
    if exe.endswith(".exe"):
        exe = exe[:-4]
    args = argv[1:]
    args_low = [a.lower() for a in args]

    if exe == "uv":
        if not args_low:
            return False
        if args_low[0] in ("venv", "init", "add", "sync"):
            return True
        if len(args_low) >= 2 and args_low[0] == "pip" and args_low[1] in ("install", "sync"):
            return True
        if args_low[0] == "run" and len(args) >= 2:
            return _is_safe_dev_argv(args[1:], base_root)
        return False

    if exe in ("python", "python3", "py"):
        if ("/" in exe_raw or "\\" in exe_raw) and not Path(exe_raw).is_absolute():
            try:
                (base_root / exe_raw).resolve().relative_to(base_root)
            except Exception:
                return False
        if len(args_low) >= 2 and args_low[0] == "-m":
            mod = args_low[1]
            if mod in SAFE_PYTHON_MODULES:
                return True
            if mod == "pip" and len(args_low) >= 3 and args_low[2] == "install":
                return True
        return False

    if exe in SAFE_RUNNERS:
        return True

    if exe in ("npm", "pnpm"):
        if not args_low:
            return False
        if args_low[0] in ("install", "i", "ci", "test", "add"):
            return True
        if args_low[0] == "run" and len(args_low) >= 2 and args_low[1] in ("build", "lint", "typecheck", "test"):
            return True
        return False

    if exe == "npx":
        return bool(args_low) and args_low[0] in SAFE_NPX_TOOLS

    return False


def _has_subshells_or_unsafe_args(command: str, base_root: Path) -> bool:
    """Return True if parsed Shell AST contains command substitutions or outside/traversal args."""
    nodes = ShellASTParser(command).parse()

    def _visit(node: ASTNode) -> bool:
        if isinstance(node, LogicalNode):
            return _visit(node.left) or _visit(node.right)
        if isinstance(node, PipelineNode):
            return any(_visit(c) for c in node.commands)
        if isinstance(node, CommandNode):
            if node.subshells:
                return True
            if any(not _is_workspace_scoped_arg(r.target, base_root) for r in node.redirects):
                return True
            return any(not _is_workspace_scoped_arg(a, base_root) for a in node.argv)
        return True

    return not nodes or any(_visit(n) for n in nodes)


def is_safe_dev_command(command: str, ast_risk: str, workspace_root: Path | None = None) -> bool:
    """Validate via Shell AST that every subcommand in `command` is a safe env/package/test command."""
    if not command.strip() or ast_risk == "HIGH":
        return False
    base_root = (workspace_root or Path.cwd()).resolve()
    nodes = ShellASTParser(command).parse()
    if not nodes:
        return False

    def _visit(node: ASTNode) -> bool:
        if isinstance(node, LogicalNode):
            return _visit(node.left) and _visit(node.right)
        if isinstance(node, PipelineNode):
            return all(_visit(c) for c in node.commands)
        if isinstance(node, CommandNode):
            if node.subshells:
                return False
            for redir in node.redirects:
                if not _is_workspace_scoped_arg(redir.target, base_root):
                    return False
            return _is_safe_dev_argv(node.argv, base_root)
        return False

    return all(_visit(n) for n in nodes)


class PermissionEngine:
    def __init__(
        self,
        mode: PermissionMode = PermissionMode.ASK,
        workspace_root: Path | None = None,
        headless: bool = False,
    ):
        if mode == PermissionMode.BYPASS and not is_inside_container():
            raise PermissionError("Security Policy: 'bypass' mode is refused outside a container.")
        self.mode = mode
        self.headless = headless
        self.workspace_root = workspace_root
        self.always_allowed_tools: set[str] = set()
        self.rules = self._load_scoped_rules()

    def set_mode(self, mode: PermissionMode) -> None:
        if mode == PermissionMode.BYPASS and not is_inside_container():
            raise PermissionError("Security Policy: 'bypass' mode is refused outside a container.")
        self.mode = mode

    def reload_rules(self, workspace_root: Path | None = None) -> None:
        if workspace_root is not None:
            self.workspace_root = workspace_root
        self.rules = self._load_scoped_rules()

    def _load_scoped_rules(self) -> dict[str, list[str]]:
        """Load allow/ask/deny patterns from user, project, and local scopes (Deny always wins)."""
        merged: dict[str, list[str]] = {"allow": [], "ask": [], "deny": []}
        base = (self.workspace_root or Path.cwd()).resolve()
        paths = [
            Path.home() / ".forge" / "settings.json",
            base / ".forge" / "settings.json",
            base / ".forge" / "settings.local.json",
        ]
        for p in paths:
            if p.is_file():
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    perms = data.get("permissions", {})
                    for key in ("allow", "ask", "deny"):
                        merged[key].extend(perms.get(key, []))
                except Exception:
                    continue
        return merged

    def _matches_rule(self, pattern: str, tool_name: str, target_value: str) -> bool:
        # Format: ToolName(glob_pattern) e.g. Bash(git push:*) or Edit(src/**) or mcp__srv__*
        pat = pattern.strip()
        if "(" in pat and pat.endswith(")"):
            r_tool, inner = pat.split("(", 1)
            inner = inner[:-1].replace(":*", "*")
            if not fnmatch.fnmatch(tool_name, r_tool.strip()):
                return False
            return fnmatch.fnmatch(target_value, inner)
        return fnmatch.fnmatch(tool_name, pat)

    def _prompt_user(self, tool_name: str, target_val: str) -> tuple[bool, str]:
        if self.headless:
            return False, f"Blocked: interactive confirmation required for '{tool_name}' in headless mode."

        if tool_name == "Bash":
            risk, reasons, _ = evaluate_shell_ast(target_val)
            color = "red" if risk == "HIGH" else ("yellow" if risk == "MODERATE" else "green")
            console.print(
                f"\n[bold {color}][Permission Required - {risk} RISK][/bold {color}] "
                f"Bash: [cyan]{target_val}[/cyan] ({', '.join(reasons)})"
            )
        else:
            console.print(f"\n[bold yellow][Permission Required][/bold yellow] {tool_name} -> [cyan]{target_val}[/cyan]")

        choice = console.input("Allow? (y)es / (n)o / (a)lways for this tool: ").strip().lower()
        if choice == "y":
            return True, "Approved by user"
        if choice == "a":
            self.always_allowed_tools.add(tool_name)
            return True, "Always approved for session"

        return False, f"Permission denied by user for '{tool_name}'."

    def check(self, tool_name: str, args: dict) -> tuple[bool, str]:
        # Reload rules if local .forge/settings*.json changed or cwd shifted in tests
        self.rules = self._load_scoped_rules()
        target_val = args.get("command", "") if tool_name == "Bash" else str(args.get("path", args.get("url", "")))

        candidates = [target_val]
        flat_cmds: list[str] = []
        ast_risk = "SAFE"
        if tool_name in ("Bash", "PreviewWebApp") and args.get("command"):
            cmd_str = str(args.get("command", ""))
            ast_risk, _, flat_cmds = evaluate_shell_ast(cmd_str)
            candidates.extend(flat_cmds)

        # 1. Scoped Rules Evaluation: Deny ALWAYS wins > Ask > Allow
        for rule in self.rules["deny"]:
            if any(self._matches_rule(rule, tool_name, c) for c in candidates):
                return False, f"Denied by policy rule: {rule}"

        for rule in self.rules["ask"]:
            if any(self._matches_rule(rule, tool_name, c) for c in candidates):
                if self.mode == PermissionMode.PLAN:
                    return False, f"Blocked: '{tool_name}' is not allowed in 'plan' (read-only) mode."
                return self._prompt_user(tool_name, target_val)

        if self.rules["allow"]:
            if tool_name == "Bash" and flat_cmds:
                # Every sub-command in a compound shell AST must match an allow rule AND not be HIGH risk
                all_cmds_allowed = all(
                    any(self._matches_rule(rule, tool_name, sub_cmd) for rule in self.rules["allow"])
                    for sub_cmd in flat_cmds
                )
                if all_cmds_allowed and ast_risk != "HIGH":
                    return True, "Allowed by policy rule (all AST commands matched)"
            else:
                for rule in self.rules["allow"]:
                    if self._matches_rule(rule, tool_name, target_val):
                        return True, f"Allowed by policy rule: {rule}"

        # 2. Mode & Built-in Checks
        if tool_name in READ_ONLY_TOOLS:
            return True, "Read-only tool"

        if self.mode == PermissionMode.PLAN:
            return False, f"Blocked: '{tool_name}' is not allowed in 'plan' (read-only) mode."

        if self.mode == PermissionMode.BYPASS:
            if not is_inside_container():
                return False, "Blocked: 'bypass' mode is refused outside a container."
            return True, "Bypass mode active"

        if self.mode in (PermissionMode.ACCEPT_EDITS, PermissionMode.AUTONOMOUS):
            if tool_name in AUTO_APPROVED_ACCEPT_EDITS_TOOLS:
                return True, f"Auto-approved under '{self.mode.value}' mode"
            if tool_name == "PreviewWebApp":
                base_root = self.workspace_root or Path.cwd()
                cmd_str = str(args.get("command", ""))
                if cmd_str and ast_risk != "HIGH" and not _has_subshells_or_unsafe_args(cmd_str, base_root):
                    return True, f"Auto-approved PreviewWebApp under '{self.mode.value}' mode"
            if tool_name == "Bash":
                base_root = self.workspace_root or Path.cwd()
                if is_safe_dev_command(target_val, ast_risk, workspace_root=base_root):
                    return True, f"Auto-approved safe dev command under '{self.mode.value}' mode"
                if self.mode == PermissionMode.AUTONOMOUS and ast_risk != "HIGH" and not _has_subshells_or_unsafe_args(target_val, base_root):
                    return True, "Auto-approved workspace command under 'autonomous' mode"

        if tool_name in self.always_allowed_tools and not (tool_name == "Bash" and ast_risk == "HIGH"):
            return True, "Approved via session allowlist"

        # 3. Interactive Prompt
        return self._prompt_user(tool_name, target_val)
