"""Settings and .env loading. No third-party dependency: the file format is trivial."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "warehouse" / "restaurant.duckdb"

MODEL = "claude-opus-5-5"
EFFORT = "medium"        # Opus 5.5's default, set explicitly; the evals decide whether to change it
MAX_TOKENS = 16000       # per model response; non-streaming stays well under SDK timeouts
MAX_TURNS = 20           # model calls per question before giving up (typical 4-5; the staffing analysis hit 12)

# Opus 5.5 list prices, USD per million tokens (cache write = 1.25x input).
PRICE = {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00}


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Copy KEY=VALUE lines into os.environ when the variable is missing *or empty*.

    The "or empty" matters: some shells export ANTHROPIC_API_KEY="" and a plain
    setdefault() would silently keep the empty value.
    """
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if not os.environ.get(key):
            os.environ[key] = value
