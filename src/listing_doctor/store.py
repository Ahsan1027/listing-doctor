"""Reads and writes the fake listing data. Only the MCP server uses this."""

import csv
import json
import math
from pathlib import Path

from listing_doctor.config import data_dir

LISTING_KEYS = {"id", "title", "category", "price", "bullets", "description"}


def _listings() -> list[dict]:
    return json.loads((data_dir() / "listings.json").read_text())


def list_listing_ids() -> list[str]:
    return [item["id"] for item in _listings()]


def get_listing(listing_id: str) -> dict:
    for item in _listings():
        if item["id"] == listing_id:
            return item
    raise ValueError(f"No listing with id {listing_id!r}")


def get_competitor_prices(listing_id: str) -> list[dict]:
    with open(data_dir() / "competitor_prices.csv", newline="") as f:
        return [
            {"competitor": row["competitor"], "price": float(row["price"])}
            for row in csv.DictReader(f)
            if row["listing_id"] == listing_id
        ]


def validate_listing(listing: dict) -> None:
    """Raise ValueError unless this is a complete, sane listing for a known id."""
    if listing.get("id") not in list_listing_ids():  # also blocks ids like "../../x"
        raise ValueError(f"Unknown listing id {listing.get('id')!r}")
    if set(listing) != LISTING_KEYS:
        raise ValueError(f"Listing must have exactly these keys: {sorted(LISTING_KEYS)}")
    if not isinstance(listing["title"], str) or not listing["title"].strip():
        raise ValueError("Title must be a non-empty string")
    price = listing["price"]
    if not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0:
        raise ValueError("Price must be a positive number")
    if not isinstance(listing["bullets"], list) or not all(isinstance(b, str) for b in listing["bullets"]):
        raise ValueError("Bullets must be a list of strings")
    if not isinstance(listing["description"], str):
        raise ValueError("Description must be a string")


def save_listing(listing: dict) -> Path:
    validate_listing(listing)
    out_dir = data_dir() / "saved"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{listing['id']}.json"
    path.write_text(json.dumps(listing, indent=2) + "\n")
    return path
