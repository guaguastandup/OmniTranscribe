#!/usr/bin/env python3
"""Fetch and verify ChillDuanSansVF.ttf for desktop packaging or local use.

Usage:
    python scripts/fetch_bundled_font.py             # writes ./ChillDuanSansVF.ttf
    python scripts/fetch_bundled_font.py --cache     # writes into user cache dir
    python scripts/fetch_bundled_font.py /path/to/font.ttf
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnitranscribe.fonts import (  # noqa: E402
    FONT_FILENAME,
    cached_font_path,
    download_default_font,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify ChillDuanSansVF.ttf from the official release."
    )
    parser.add_argument(
        "output",
        nargs="?",
        help=f"Destination path (default: {ROOT / FONT_FILENAME})",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Download into the user font cache directory instead of the repository root",
    )
    args = parser.parse_args()

    if args.cache:
        dest = cached_font_path()
    elif args.output:
        dest = Path(args.output)
    else:
        dest = ROOT / FONT_FILENAME

    result = download_default_font(dest)
    print(f"Verified font ready at: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
