# mcp_server.py

import asyncio
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from register_tools import register_tools_from_config

load_dotenv()

# Create an MCP server
mcp = FastMCP("AutoML Credit Risk", log_level="DEBUG")


# Simple example tools
@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two numbers"""
    return a + b


@mcp.tool()
def sub(a: int, b: int) -> int:
    """Subtract two numbers"""
    return a - b


# Register tools from YAML config (name, description, schema_path → Pydantic model + MCP tool)
config_path = Path(__file__).parent / "tools_config.yaml"
register_tools_from_config(mcp, config_path)


if __name__ == "__main__":
    asyncio.run(mcp.run_sse_async())
