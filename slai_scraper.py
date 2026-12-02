#!/usr/bin/env python
"""SLAI v2.4 — universal corpus scraper entry point (the v2.3 Wikipedia/Gutenberg collector is kept
unchanged as ``slai_scraper_v23.py``). Usage: ``python slai_scraper.py --help``."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.training.scraper.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
