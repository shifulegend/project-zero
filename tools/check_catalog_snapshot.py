#!/usr/bin/env python3
"""CI gate: the catalogue snapshot compiled into pz must match catalog/catalog.json.

Fails when src/catalog/catalog_snapshot_generated.c is missing or was not regenerated after
catalog/catalog.json changed (`make catalog-snapshot` fixes it).
"""

import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parent / "gen_catalog_snapshot.py"


def main() -> int:
    """Runs the generator in --check mode; 0 when the snapshot is current."""
    return subprocess.call([sys.executable, str(TOOL), "--check"])


if __name__ == "__main__":
    sys.exit(main())
