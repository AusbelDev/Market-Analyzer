from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_WATCHLIST: dict[str, str] = {
    "Bitcoin": "BTC-USD",
    "IVV Peso (ETF)": "IVVPESO.MX",
    "NVIDIA": "NVDA",
}

DEFAULT_WATCHLIST_PATH = Path(__file__).resolve().parent / "watchlist.json"


def load_watchlist(path: Path = DEFAULT_WATCHLIST_PATH) -> dict[str, str]:
    """Load the user's watchlist from disk, falling back to defaults if unavailable."""
    if not path.exists():
        return dict(DEFAULT_WATCHLIST)

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            cleaned = {
                str(name).strip(): str(symbol).strip().upper()
                for name, symbol in raw.items()
                if str(name).strip() and str(symbol).strip()
            }
            if cleaned:
                return cleaned
    except Exception:
        logger.warning("Failed to read watchlist from %s; falling back to defaults", path)

    return dict(DEFAULT_WATCHLIST)


def save_watchlist(watchlist: dict[str, str], path: Path = DEFAULT_WATCHLIST_PATH) -> None:
    """Persist the user's watchlist to JSON on disk."""
    try:
        path.write_text(json.dumps(watchlist, indent=2, sort_keys=False), encoding="utf-8")
    except Exception:
        logger.exception("Failed to save watchlist to %s", path)
