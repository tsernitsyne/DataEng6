"""After extracting results/iceberg.zip, read Silver and both Gold versions."""

import argparse
import json
from pathlib import Path

from lake import GOLD, open_catalog
from verification import show_history, summarize_tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="directory containing catalog.sqlite")
    args = parser.parse_args()
    if not (args.path / "catalog.sqlite").is_file():
        parser.error(f"catalog.sqlite not found in {args.path}")
    catalog = open_catalog(args.path)
    try:
        print(show_history(catalog.load_table(GOLD)), end="")
        print(json.dumps(summarize_tables(catalog, args.path), indent=2))
    finally:
        catalog.engine.dispose()
