"""Settings, read from environment variables (and a local .env file)."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def data_dir() -> Path:
    """Folder with listings.json, competitor_prices.csv and policies/."""
    return Path(os.getenv("LISTING_DOCTOR_DATA", PROJECT_ROOT / "data"))


def model() -> str:
    return os.getenv("LISTING_DOCTOR_MODEL", "claude-opus-5-5")


def llm_enabled() -> bool:
    """Use Claude only when a key is set and offline mode is off."""
    if os.getenv("LISTING_DOCTOR_OFFLINE") == "1":
        return False
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))
