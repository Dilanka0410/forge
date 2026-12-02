import base64
import ipaddress
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

WORKSPACE_ROOT: Path = Path.cwd().resolve()

SENSITIVE_FILENAMES = {
    ".env",
    ".env.local",
    ".env.production",
    ".env.development",
    ".env.test",
    "id_rsa",
    "id_rsa.pub",
    "id_ed25519",
    "id_ed25519.pub",
    "id_ecdsa",
    "credentials.json",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "secrets.json",
    "secrets.yaml",
    "secrets.yml",
}
SENSITIVE_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".keystore"}

# Allowed domains for WebFetch egress allowlist (NFR Security)
ALLOWED_EGRESS_DOMAINS = {
    "pypi.org",
    "files.pythonhosted.org",
    "docs.python.org",
    "github.com",
    "raw.githubusercontent.com",
    "api.github.com",
    "stackoverflow.com",
    "developer.mozilla.org",
}

SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9\-_]{20,}"),
    re.compile(r"gsk_[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)Bearer\s+[A-Za-z0-9\-._~+/]{16,}=*"),
    re.compile(r"(?i)(api_key|secret|token|password|passwd|credential)\s*[:=]\s*['\"]?[A-Za-z0-9\-_.]{12,}['\"]?"),
]


def is_inside_container() -> bool:
    """FR-04: Detect whether execution is running inside an isolated container."""
    if os.environ.get("FORGE_ALLOW_HOST_BYPASS") == "1":
        return True
    if Path("/.dockerenv").exists() or Path("/run/.containerenv").exists():
        return True
    cgroup = Path("/proc/1/cgroup")
    if cgroup.is_file():
        text = cgroup.read_text(encoding="utf-8", errors="ignore")
        if any(k in text for k in ("docker", "kubepods", "containerd", "lxc")):
            return True
    return False


def is_sensitive_path(path: Path, root: Path | None = None) -> bool:
    """Return True if path points to a credential/secret file or internal .git/hooks or .git/config."""
    name = path.name.lower()
    if name in SENSITIVE_FILENAMES or name.startswith(".env.") or name == ".env":
        return True
    if path.suffix.lower() in SENSITIVE_SUFFIXES:
        return True

    parts_lower = [part.lower() for part in path.parts]
    if ".git" in parts_lower:
        idx = parts_lower.index(".git")
        sub = parts_lower[idx + 1 :]
        if sub and sub[0] in ("config", "hooks", "credentials"):
            return True
    if ".aws" in parts_lower and "credentials" in parts_lower:
        return True
    return False


def validate_path(raw_path: str, root: Path | None = None, allow_git_internals: bool = False) -> Path:
    """Workspace containment jail + sensitive file & symlink escape protection."""
    if "\x00" in raw_path:
        raise PermissionError("Sandbox Blocked: Null byte in path.")

    effective_root = (root or WORKSPACE_ROOT).resolve()
    candidate = Path(raw_path)
    joined = (effective_root / candidate) if not candidate.is_absolute() else candidate

    # Reject symlinks pointing outside the workspace even before resolve
    target = joined.resolve()
    if target != effective_root and effective_root not in target.parents:
        raise PermissionError(
            f"Sandbox Blocked: '{raw_path}' is outside the project workspace ({effective_root})."
        )

    if not allow_git_internals and is_sensitive_path(target, effective_root):
        raise PermissionError(
            f"Sandbox Blocked: Direct access to secret/protected file '{target.name}' is restricted."
        )

    return target


def check_egress_url(url: str) -> tuple[bool, str]:
    """Network egress allowlist check blocking IPs, loopback, metadata endpoints, and userinfo tricks."""
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False, f"Invalid URL: {url}"

    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False, f"Invalid URL scheme or host: {url}"

    if parsed.username or parsed.password or "@" in (parsed.netloc or ""):
        return False, f"Egress Blocked: Userinfo '@' in URL is forbidden: {url}"

    host = parsed.hostname.lower().rstrip(".")
    if host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".internal")):
        return False, f"Egress Blocked: Internal/loopback host '{host}' is forbidden."

    # Block raw IP addresses (IPv4, IPv6, decimal/hex encoded)
    try:
        ipaddress.ip_address(host)
        return False, f"Egress Blocked: Direct IP address '{host}' is forbidden."
    except ValueError:
        pass
    if host.isdigit() or host.startswith("0x"):
        return False, f"Egress Blocked: Encoded IP host '{host}' is forbidden."

    if any(host == d or host.endswith("." + d) for d in ALLOWED_EGRESS_DOMAINS):
        return True, "Allowed"

    return False, f"Egress Blocked: Domain '{host}' is not in the security allowlist."


def redact_secrets(text: str) -> str:
    """NFR Security: Mask active environment secret values (raw & base64) and known key patterns."""
    if not text:
        return text

    redacted = text
    for key, val in os.environ.items():
        if any(s in key.upper() for s in ("KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL")) and len(val) >= 8:
            if val in redacted:
                redacted = redacted.replace(val, f"[REDACTED:{key}]")
            b64_val = base64.b64encode(val.encode("utf-8", errors="ignore")).decode("ascii")
            if len(b64_val) >= 12 and b64_val in redacted:
                redacted = redacted.replace(b64_val, f"[REDACTED_B64:{key}]")

    for pat in SECRET_PATTERNS:
        redacted = pat.sub("[REDACTED_SECRET]", redacted)

    return redacted


def redact_structure(obj: Any) -> Any:
    """Recursively redact secrets across nested dicts, lists, and strings before outbound LLM calls."""
    if isinstance(obj, str):
        return redact_secrets(obj)
    if isinstance(obj, list):
        return [redact_structure(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(redact_structure(item) for item in obj)
    if isinstance(obj, dict):
        return {k: redact_structure(v) for k, v in obj.items()}
    return obj


def tag_untrusted(content: str, source: str) -> str:
    """Wrap untrusted file/web/MCP output with clear data boundaries and redacted secrets."""
    safe = redact_secrets(content)
    return f"<untrusted_data source=\"{source}\">\n{safe}\n</untrusted_data>"


def build_non_interactive_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return an environment dict configured for UTF-8, non-interactive subprocess execution."""
    env = dict(base_env if base_env is not None else os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PIP_NO_INPUT", "1")
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    env.setdefault("NPM_CONFIG_YES", "true")
    env.setdefault("npm_config_yes", "true")
    return env
