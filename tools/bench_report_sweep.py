#!/usr/bin/env python3
"""
bench_report_sweep.py — the regression sweep tables of BENCHMARK_REPORT.md (Section 8): tok/s by
threads x SIMD mode, tok/s by threads x classifier and the best configuration.
"""

import os
import sys
from collections.abc import Callable
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_report_util import Row, fmt_tps, safe_float

Emit = Callable[..., None]


def sweep_axes(sweep: list[Row]) -> tuple[list[str], list[str], list[int], dict[Any, float]]:
    """SIMD modes, classifiers and thread counts of a sweep (first-seen order, threads sorted) and
    tok/s by (threads, simd, classifier).
    """
    simd_seen: dict[str, None] = {}  # insertion-ordered sets
    cls_seen: dict[str, None] = {}
    thread_seen: dict[int, None] = {}
    tps_map = {}
    for row in sweep:
        t = int(row.get("threads", 0))
        s = row.get("simd", "")
        c = row.get("classifier", "")
        thread_seen.setdefault(t)
        simd_seen.setdefault(s)
        cls_seen.setdefault(c)
        tps_map[(t, s, c)] = safe_float(row.get("tok_s", 0))
    return list(simd_seen), list(cls_seen), sorted(thread_seen), tps_map


def simd_table(emit: Emit, axes: tuple[list[str], list[str], list[int], dict[Any, float]]) -> None:
    """tok/s by threads and SIMD mode (best classifier per cell)."""
    simd_modes, classifiers, threads, tps_map = axes
    emit("#### tok/s by Threads × SIMD (best classifier per cell)")
    emit()
    emit("| Threads |" + "".join(f" {s:^11} |" for s in simd_modes))
    emit("|---------|" + "".join("-" * 13 + "|" for _ in simd_modes))
    for t in threads:
        best = {}
        for s in simd_modes:
            vals = [tps_map.get((t, s, c), 0) for c in classifiers]
            best[s] = max(vals) if vals else 0
        emit(f"| T={t:<5} |" + "".join(f" {fmt_tps(best[s]):^11} |" for s in simd_modes))
    emit()


def classifier_table(
    emit: Emit, axes: tuple[list[str], list[str], list[int], dict[Any, float]]
) -> None:
    """tok/s by threads and classifier (SIMD=auto)."""
    simd_modes, classifiers, threads, tps_map = axes
    emit("#### tok/s by Threads × Classifier (SIMD=auto)")
    emit()
    emit("| Threads |" + "".join(f" {c:^10} |" for c in classifiers))
    emit("|---------|" + "".join("-" * 12 + "|" for _ in classifiers))
    auto_simd_candidates = [s for s in simd_modes if s in ("auto", "vnni")]
    auto_simd = auto_simd_candidates[0] if auto_simd_candidates else simd_modes[-1]
    for t in threads:
        emit(
            f"| T={t:<5} |"
            + "".join(f" {fmt_tps(tps_map.get((t, auto_simd, c), 0)):^10} |" for c in classifiers)
        )
    emit()


def render_sweep_tables(emit: Emit, sweep: list[Row]) -> Row | None:
    """Render 1a/1b-style tables for a regression sweep; returns the best row, or None."""
    if not sweep:
        emit("*No data — run `tools/regression_bench.sh` first.*")
        emit()
        return None  # no best row
    axes = sweep_axes(sweep)
    simd_table(emit, axes)
    classifier_table(emit, axes)
    valid = [r for r in sweep if safe_float(r.get("tok_s", 0)) > 0]
    if not valid:
        emit("*All runs returned 0 tok/s (garbled or model not found).*")
        emit()
        return None
    best_row = max(valid, key=lambda r: safe_float(r["tok_s"]))
    emit(
        f"**Best config**: T={best_row['threads']}, SIMD={best_row['simd']}, "
        f"CLS={best_row['classifier']} → **{fmt_tps(best_row['tok_s'])} tok/s**  "
    )
    emit("Performance ceiling (from engine header): N/A  ")
    emit("Headroom: N/A")
    emit()
    return best_row
