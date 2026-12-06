"""MCP server that gives the agents access to listing data.

Run it alone with:  uv run listing-doctor-mcp
The LangGraph app starts it for you over stdio (see mcp_client.py).
"""

from mcp.server.fastmcp import FastMCP

from listing_doctor import store

mcp = FastMCP("listing-doctor", log_level="WARNING")


@mcp.tool()
def get_listing(listing_id: str) -> dict:
    """Get one product listing (title, price, bullets, description) by its id, e.g. "L001"."""
    return store.get_listing(listing_id)


@mcp.tool()
def get_competitor_prices(listing_id: str) -> dict:
    """Get competitor offers for the same product. "offers" is empty if there are none."""
    return {"listing_id": listing_id, "offers": store.get_competitor_prices(listing_id)}


@mcp.tool()
def save_listing(listing: dict) -> dict:
    """Save an approved, updated listing. Only call this after a human approved the changes."""
    path = store.save_listing(listing)
    return {"saved": True, "path": str(path)}


def main() -> None:
    mcp.run()  # stdio transport


if __name__ == "__main__":
    main()
