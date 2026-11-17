
from mcp.server.mcpserver import MCPServer

# Initialize the SIH 26117 MCP server
mcp = MCPServer("SIH26117-Local-Server")


@mcp.tool()
def add_numbers(a: int, b: int) -> int:
    """Add two numbers and return the result."""
    return a + b


@mcp.tool()
def get_project_info() -> str:
    """Return information about the Sovereign AI Workbench."""

    return (
        "Project: SIH 26117 Sovereign AI Workbench\n"
        "Model Runtime: Ollama\n"
        "Protocol: Model Context Protocol\n"
        "Transport: STDIO\n"
        "Processing: Local"
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
