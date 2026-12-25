"""benchlib_tables.py -- the pure table helpers of benchlib: sample statistics, CSV read/write
and the Markdown table / number formatting. Re-exported by benchlib, so scripts keep using
`bl.stats` etc."""

from __future__ import annotations

import csv
import pathlib
import statistics
from collections.abc import Iterable, Sequence
from typing import Any


def stats(vals: Iterable[float | None]) -> dict[str, Any]:
    """Summary of the non-None samples: count, best, mean and standard deviation (None values when
    empty).
    """
    nums = [v for v in vals if v is not None]
    if not nums:
        return {"n": 0, "best": None, "mean": None, "stdev": None}
    return {
        "n": len(nums),
        "best": max(nums),
        "mean": statistics.mean(nums),
        "stdev": statistics.stdev(nums) if len(nums) > 1 else 0.0,
    }


def write_csv(
    path: str | pathlib.Path, header: Sequence[str], rows: Iterable[Sequence[Any]]
) -> None:
    """Writes `rows` to a CSV file with `header` as the first line (UTF-8)."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def read_csv_dicts(path: str | pathlib.Path) -> list[dict[str, str]]:
    """Reads a CSV file into a list of dicts keyed by the header."""
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def md_table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """Renders a Markdown table from a header and rows."""
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def fnum(v: float | None, nd: int = 1) -> str:
    """Formats a number to `nd` decimals, or "-" for None."""
    return "-" if v is None else f"{v:.{nd}f}"
