#!/usr/bin/env python3
"""Generates the catalogue snapshot compiled into the binary (src/catalog/*_generated.c).

The snapshot is catalog/catalog.json, minified and written as one C string. Whatever produced the
JSON (a hand edit, tools/catalog_gen.py) does not matter: this tool only embeds it.

    python3 tools/gen_catalog_snapshot.py            # rewrite the generated file
    python3 tools/gen_catalog_snapshot.py --check    # exit 1 when the file is stale

Options --in and --out change the two paths (the tests use them).
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IN = ROOT / "catalog" / "catalog.json"
DEFAULT_OUT = ROOT / "src" / "catalog" / "catalog_snapshot_generated.c"
WIDTH = 92  # characters of C literal per source line, keeping lines under 100 columns
PART = 3000  # characters per part: C99 only promises string literals up to 4095 bytes

HEADER = """/*
 * GENERATED FILE - do not hand-edit.
 * Produced by tools/gen_catalog_snapshot.py from catalog/catalog.json.
 * To regenerate: make catalog-snapshot
 */

#include "catalog/catalog_store.h"

const char *const catalog_snapshot_parts[] = {
"""


def minified(source: Path) -> str:
    """The manifest as compact ASCII JSON; raises ValueError when it is not JSON."""
    doc = json.loads(source.read_text(encoding="utf-8"))
    return json.dumps(doc, separators=(",", ":"), ensure_ascii=True)


def c_tokens(text: str) -> List[str]:
    """The text as C string-literal tokens (one character, or one escape, each)."""
    tokens: List[str] = []
    for ch in text:
        tokens.append("\\" + ch if ch in '"\\' else ch)
    return tokens


def c_lines(tokens: List[str]) -> List[str]:
    """The tokens as adjacent C string literals, one per source line."""
    lines: List[str] = []
    cur = ""
    for tok in tokens:
        if len(cur) + len(tok) > WIDTH:
            lines.append('"' + cur + '"')
            cur = ""
        cur += tok
    lines.append('"' + cur + '"')
    return lines


def render(source: Path) -> str:
    """The whole generated C file for the manifest at `source`."""
    tokens = c_tokens(minified(source))
    parts = [tokens[i : i + PART] for i in range(0, len(tokens), PART)]
    body = ",\n".join("\n".join(c_lines(part)) for part in parts)
    return HEADER + body + ",\nNULL,\n};\n"


def main(argv: List[str]) -> int:
    """Command line: writes (or with --check, verifies) the generated file; the exit code."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="src", type=Path, default=DEFAULT_IN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--check", action="store_true", help="fail when --out is not up to date")
    args = ap.parse_args(argv)
    try:
        text = render(args.src)
    except (OSError, ValueError) as exc:
        print(f"gen_catalog_snapshot: {args.src}: {exc}", file=sys.stderr)
        return 1
    if args.check:
        current = args.out.read_text(encoding="utf-8") if args.out.exists() else ""
        if current != text:
            print(f"{args.out} is stale: run `make catalog-snapshot`", file=sys.stderr)
            return 1
        return 0
    args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
