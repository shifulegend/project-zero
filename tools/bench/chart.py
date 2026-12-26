#!/usr/bin/env python3
"""
chart.py -- decode tok/s vs threads chart (SVG + PNG) from a bench run folder's summary.csv.

One panel per model, one line per variant (Project Zero, Project Zero <classifier>, llama.cpp,
bitnet.cpp, ik_llama.cpp), best run per thread count, exactly the layout of the published sweeps
(it reuses tools/plot_sweep_svg.py, not a copy). h2h_bench.py calls this at the end of a run;
run it by hand to redraw an existing folder:

  python3 tools/bench/chart.py benchmark_results/h2h_20261118-051537Z_four-engines
"""

import json
import os
import pathlib
import subprocess
import sys
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import contextlib

import benchlib as bl
import gate
import plot_sweep_svg as ps


def variant_name(v: str) -> str:
    """Display name: pz variants as 'Project Zero <CLASSIFIER>', engines by their registry label, lossy-by-design
    variants (gate.json `approximate`) marked so a chart never presents them as the exact computation."""
    engines = bl.load_engines()
    name = (
        f"Project Zero {v[3:].upper()}"
        if v.startswith("pz-")
        else "Project Zero"
        if v == "pz"
        else engines.get(v, {}).get("label", v)
    )
    return name + (" (approx.)" if v in gate.load_config().get("approximate", {}) else "")


def _gate_hides_invalid(run_dir: pathlib.Path) -> bool:
    """Whether the gate mode the run was made with (strict) hides INVALID series."""
    try:
        mode = json.loads((run_dir / "gate.json").read_text())["config"]["mode"]
    except (OSError, ValueError, KeyError):
        mode = gate.load_config()["mode"]
    return bool(mode == "strict")


def _chart_rows(
    run_dir: pathlib.Path, hide_invalid: bool
) -> tuple[list[dict[str, Any]], list[str]]:
    """Rows to draw (finished runs; INVALID ones dropped in strict mode) and the dropped series."""
    rows = [
        r
        for r in bl.load_rows(run_dir / "summary.csv")
        if r["gen_tok_s"] is not None and r.get("exit", "0") == "0"
    ]
    dropped = sorted(
        {
            f"{r['model']}/{variant_name(r['variant'])}"
            for r in rows
            if hide_invalid and r.get("gate") == "INVALID"
        }
    )
    rows = [
        r for r in rows if not (hide_invalid and r.get("gate") == "INVALID")
    ]  # correctness gate, strict mode
    return rows, dropped


def _best_and_order(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[int, float]], dict[str, list[str]]]:
    """Best tok/s per suite and thread count, and the variants of each model in first-seen order."""
    best: dict[str, dict[int, float]] = {}
    order: dict[str, list[str]] = {}
    for r in rows:
        suite = f"{r['model']}__{r['variant']}"
        t = best.setdefault(suite, {})
        t[r["threads"]] = max(t.get(r["threads"], 0.0), r["gen_tok_s"])
        order.setdefault(r["model"], [])
        if r["variant"] not in order[r["model"]]:
            order[r["model"]].append(r["variant"])
    return best, order


def _panels(models: dict[str, Any], order: dict[str, list[str]]) -> list[Any]:
    """The chart panels: models grouped by the panel that hosts them, Project Zero series first."""
    # A model can be drawn inside another model's panel (chart_panel), e.g. the IQ2_BN file made for
    # ik_llama.cpp sits in the BitNet panel as published.
    host = {m: models.get(m, {}).get("chart_panel", m) for m in order}
    grouped: dict[str, list[tuple[str, str]]] = {}
    for m, vs in order.items():
        grouped.setdefault(host[m], []).extend((f"{m}__{v}", variant_name(v)) for v in vs)
    return [
        (
            models.get(h, {}).get("title", h),
            sorted(
                series,
                key=lambda s: (not s[1].startswith("Project Zero"), s[1] != "Project Zero", s[1]),
            ),
        )
        for h, series in grouped.items()
    ]


def _default_subtitle(run_dir: pathlib.Path, rounds: int | None) -> str:
    """Subtitle from the machine, the run's date and its round count."""
    meta: dict[str, Any] = {}
    with contextlib.suppress(OSError, ValueError):
        meta = json.loads((run_dir / "meta.json").read_text())
    stamp = run_dir.name.split("_")[1] if "_" in run_dir.name else ""
    when = (
        f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} {stamp[9:11]}:{stamp[11:13]} UTC"
        if len(stamp) == 16
        else stamp
    )
    return (
        f"{bl.cpu_model()}, {os.cpu_count()} vCPU | {when}, "
        f"best of {rounds or meta.get('rounds', 'N')}, pz {bl.git_info()['commit']}"
    )


def _write_chart(run_dir: pathlib.Path, svg: str) -> list[pathlib.Path]:
    """Writes the SVG and, when a browser is available, the PNG."""
    out = [run_dir / "throughput_vs_threads.svg"]
    out[0].write_text(svg)
    chrome = ps.find_chromium(None)
    if chrome:
        try:
            out.append(
                pathlib.Path(ps.svg_to_png(svg, str(run_dir / "throughput_vs_threads.png"), chrome))
            )
        except (subprocess.CalledProcessError, OSError, ImportError) as e:
            print(f"(PNG skipped: {e})")
    else:
        print("(PNG skipped: no chromium; the SVG is written)")
    return out


def make_chart(
    run_dir: str | pathlib.Path,
    title: str = "Decode tok/s vs threads",
    subtitle: str | None = None,
    rounds: int | None = None,
    hide_invalid: bool | None = None,
) -> list[pathlib.Path]:
    """Draws the decode tok/s versus threads chart for a run folder and returns the written paths (the
    SVG, plus a PNG when a browser is available), or [] when there is nothing to draw; INVALID
    series are hidden when the gate mode says so.
    """
    run_dir = pathlib.Path(run_dir)
    if hide_invalid is None:  # follow the gate mode the run was made with
        hide_invalid = _gate_hides_invalid(run_dir)
    rows, dropped = _chart_rows(run_dir, hide_invalid)
    if not rows:
        return []
    best, order = _best_and_order(rows)
    panels = _panels(bl.load_models(), order)
    if subtitle is None:
        subtitle = _default_subtitle(run_dir, rounds)
    if dropped:
        subtitle += " | Not shown (fail the correctness gate): " + ", ".join(dropped)
    return _write_chart(run_dir, ps.render(panels, best, title, subtitle))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for p in make_chart(sys.argv[1]):
        print("wrote", p)
