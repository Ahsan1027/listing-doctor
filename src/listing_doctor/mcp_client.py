"""Connects LangGraph to the MCP server using langchain-mcp-adapters.

Usage:
    async with mcp_tools() as tools:
        listing = await call(tools, "get_listing", listing_id="L001")

One `mcp_tools()` block starts one MCP server process (stdio) and reuses
that session for every call inside the block.
"""

import json
import sys
from contextlib import asynccontextmanager

from langchain_core.tools import BaseTool, ToolException
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp.client.stdio import get_default_environment

from listing_doctor.config import data_dir

SERVER = "listings"


class MCPToolError(RuntimeError):
    pass


def make_client() -> MultiServerMCPClient:
    return MultiServerMCPClient(
        {
            SERVER: {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-m", "listing_doctor.mcp_server"],
                # Only what the server needs (no API keys): basic env + the data folder.
                "env": {**get_default_environment(), "LISTING_DOCTOR_DATA": str(data_dir())},
            }
        }
    )


def _first_error(group: BaseExceptionGroup) -> BaseException:
    error = group.exceptions[0]
    return _first_error(error) if isinstance(error, BaseExceptionGroup) else error


@asynccontextmanager
async def mcp_tools():
    try:
        async with make_client().session(SERVER) as session:
            # handle_tool_errors=False: a failed tool raises ToolException instead of returning text.
            tools = await load_mcp_tools(session, handle_tool_errors=False)
            yield {tool.name: tool for tool in tools}
    except BaseExceptionGroup as group:
        # The MCP session runs in a task group, which wraps errors. Raise the real one.
        raise _first_error(group) from None


def _to_python(result):
    """Our tools return one dict each, sent as a JSON text block. Turn it back into a dict."""
    if isinstance(result, list):
        result = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in result)
    return json.loads(result)


async def call(tools: dict[str, BaseTool], name: str, **args):
    if name not in tools:
        raise MCPToolError(f"MCP server has no tool named {name!r}")
    try:
        result = await tools[name].ainvoke(args)
    except ToolException as exc:
        raise MCPToolError(f"{name} failed: {exc}") from exc
    return _to_python(result)


async def call_tool(name: str, **args):
    """One-off call that opens its own session."""
    async with mcp_tools() as tools:
        return await call(tools, name, **args)
