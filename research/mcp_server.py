"""Optional stdio server. Only the aggregate tool is registered."""

from mcp.server.fastmcp import FastMCP

from .xvii_agents import Agent

server = FastMCP("synthetic-aggregates")
agent = Agent(list(range(1, 65)), ["mean"])


@server.tool()
def average_first(n: int) -> float:
    """Average the first n synthetic observations."""
    return agent.call("mean", n)


if __name__ == "__main__":
    server.run(transport="stdio")
