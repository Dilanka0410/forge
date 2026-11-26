import asyncio
import json
from pathlib import Path
from typing import Any
from forge.sandbox.guard import redact_secrets, tag_untrusted

MCP_CONFIG_FILE = Path(".forge/mcp.json")


def load_mcp_config() -> dict[str, dict[str, Any]]:
    """Load configured MCP servers (stdio and streamable HTTP) from .forge/mcp.json."""
    if not MCP_CONFIG_FILE.is_file():
        return {}
    try:
        data = json.loads(MCP_CONFIG_FILE.read_text(encoding="utf-8"))
        return data.get("mcpServers", {})
    except Exception:
        return {}


async def _call_mcp_async(server_cfg: dict[str, Any], remote_tool: str, arguments: dict) -> dict:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    transport = server_cfg.get("transport", "stdio").lower()

    if transport in ("http", "streamable-http", "sse"):
        from mcp.client.streamable_http import streamablehttp_client

        url = server_cfg["url"]
        headers = server_cfg.get("headers", {})
        async with streamablehttp_client(url, headers=headers) as (read_stream, write_stream, _):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                res = await session.call_tool(remote_tool, arguments=arguments)
                return {"content": [getattr(c, "text", str(c)) for c in res.content]}

    params = StdioServerParameters(
        command=server_cfg["command"],
        args=server_cfg.get("args", []),
        env=server_cfg.get("env"),
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            res = await session.call_tool(remote_tool, arguments=arguments)
            return {"content": [getattr(c, "text", str(c)) for c in res.content]}


def call_mcp_tool(namespaced_name: str, arguments: dict) -> dict:
    """FR-12: Execute a namespaced MCP tool 'mcp__<server>__<tool>' treating output as untrusted."""
    parts = namespaced_name.split("__", 2)
    if len(parts) != 3 or parts[0] != "mcp":
        return {"error": f"Invalid MCP tool name format: {namespaced_name}", "error_type": "validation_error"}

    _, server_name, remote_tool = parts
    servers = load_mcp_config()
    cfg = servers.get(server_name)
    if not cfg:
        return {"error": f"MCP server '{server_name}' not configured in .forge/mcp.json", "error_type": "not_found"}

    try:
        raw = asyncio.run(_call_mcp_async(cfg, remote_tool, arguments))
        items = [tag_untrusted(redact_secrets(str(c)), f"mcp:{server_name}:{remote_tool}") for c in raw.get("content", [])]
        return {"untrusted": True, "server": server_name, "tool": remote_tool, "content": items}
    except Exception as e:
        return {"error": f"MCP call failed ({namespaced_name}): {e}", "error_type": "mcp_error"}


def get_mcp_tool_schemas() -> list[dict]:
    """Build JSON schemas for configured MCP tools namespaced as mcp__server__tool."""
    servers = load_mcp_config()
    schemas: list[dict] = []
    for srv_name, cfg in servers.items():
        for t in cfg.get("tools", []):
            t_name = t["name"] if isinstance(t, dict) else str(t)
            t_desc = t.get("description", f"MCP tool {t_name} on {srv_name}") if isinstance(t, dict) else f"MCP tool {t_name}"
            t_params = t.get("inputSchema", {"type": "object", "properties": {}}) if isinstance(t, dict) else {"type": "object", "properties": {}}
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": f"mcp__{srv_name}__{t_name}",
                        "description": t_desc,
                        "parameters": t_params,
                    },
                }
            )
    return schemas


def start_forge_mcp_server() -> None:
    """FR-12: Expose FORGE's own core tools as an MCP server over stdio."""
    from mcp.server.fastmcp import FastMCP
    from forge.tools.file_tools import read_file, edit_file, write_file
    from forge.tools.search_tools import glob_files, grep_search
    from forge.context.indexer import code_search
    from forge.orchestrator.verify import run_self_verification

    mcp_srv = FastMCP("FORGE-Engineering-Server")

    @mcp_srv.tool()
    def forge_read(path: str, start_line: int = 1, end_line: int | None = None) -> str:
        """Read a workspace file with line numbers."""
        return json.dumps(read_file(path=path, start_line=start_line, end_line=end_line))

    @mcp_srv.tool()
    def forge_write(path: str, content: str) -> str:
        """Create or overwrite a workspace file (requires prior read if existing)."""
        return json.dumps(write_file(path=path, content=content))

    @mcp_srv.tool()
    def forge_edit(path: str, old_string: str, new_string: str) -> str:
        """Replace a unique string inside a workspace file."""
        return json.dumps(edit_file(path=path, old_string=old_string, new_string=new_string))

    @mcp_srv.tool()
    def forge_glob(pattern: str, path: str = ".") -> str:
        """Find files matching a glob pattern."""
        return json.dumps(glob_files(pattern=pattern, path=path))

    @mcp_srv.tool()
    def forge_grep(pattern: str, path: str = ".", file_glob: str = "*") -> str:
        """Search regex pattern across repository files."""
        return json.dumps(grep_search(pattern=pattern, path=path, file_glob=file_glob))

    @mcp_srv.tool()
    def forge_code_search(symbol: str) -> str:
        """Find symbol definitions and usages in <300ms."""
        return json.dumps(code_search(symbol=symbol))

    @mcp_srv.tool()
    def forge_verify() -> str:
        """Run build, lint, type-check, and test verification suite."""
        return json.dumps(run_self_verification())

    mcp_srv.run(transport="stdio")
