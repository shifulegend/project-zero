#!/usr/bin/env python3
"""
compare_tensors.py — Step-by-step tensor comparison between llama.cpp and our engine.

Usage:
    python3 compare_tensors.py llama_tensors.csv ours_tensors.csv [--layer N] [--step NAME]

Each CSV has columns:
    layer, step, n_elem, v0..v7, mean, absmax

The script matches rows by (layer, step) and reports:
  - Whether values match within tolerance
  - The first divergence point
  - A side-by-side diff for any mismatch
"""

import argparse
import csv
from typing import TypedDict

# Tolerance for float comparison (relative error threshold)
REL_TOL = 1e-3  # 0.1% relative error
ABS_TOL = 1e-5  # absolute tolerance for near-zero values

STEP_ORDER = [
    "attn_norm",
    "kv_cmpr",
    "k_pe",
    "q",
    "q_pe",
    "kv",
    "Qcur",
    "Kcur",
    "Vcur_cont",
    "ffn_inp",
    "ffn_norm",
    "ffn_moe_logits",
    "ffn_moe_probs",
    "ffn_moe_out",
    "ffn_shexp",
    "ffn_out",
    "l_out",
    "result_norm",
    "result_output",
]

ANSI_RED = "\033[91m"
ANSI_GREEN = "\033[92m"
ANSI_YELLOW = "\033[93m"
ANSI_CYAN = "\033[96m"
ANSI_RESET = "\033[0m"


class Row(TypedDict):
    """One tensor checkpoint from a dump: element count, first 8 values, mean and absolute maximum."""

    n: int
    vals: list[float]
    mean: float
    absmax: float


def load_csv(path: str) -> dict[tuple[int, str], Row]:
    """Load a tensor dump CSV into a dict keyed by (layer, step)."""
    rows: dict[tuple[int, str], Row] = {}
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            layer = int(row["layer"])
            step = row["step"].strip()
            n = int(row["n_elem"])
            vals = [float(row[f"v{i}"]) for i in range(8)]
            mean = float(row["mean"])
            abmx = float(row["absmax"])
            key = (layer, step)
            # Keep first occurrence (first token position)
            if key not in rows:
                rows[key] = {"n": n, "vals": vals, "mean": mean, "absmax": abmx}
    return rows


def rel_err(a: float, b: float) -> float:
    """Relative error of two values (denominator floored at 1e-10)."""
    denom = max(abs(a), abs(b), 1e-10)
    return abs(a - b) / denom


def check_match(a: Row, b: Row, label: str) -> tuple[bool, str]:
    """Returns (matched, details_str)."""
    errs: list[tuple[int, float, float, float]] = []
    for i in range(8):
        re = rel_err(a["vals"][i], b["vals"][i])
        if re > REL_TOL and abs(a["vals"][i] - b["vals"][i]) > ABS_TOL:
            errs.append((i, a["vals"][i], b["vals"][i], re))

    mean_re = rel_err(a["mean"], b["mean"])
    abmx_re = rel_err(a["absmax"], b["absmax"])

    matched = len(errs) == 0 and mean_re < REL_TOL and abmx_re < REL_TOL

    lines: list[str] = []
    if not matched:
        lines.append(f"  {ANSI_CYAN}n_elem:{ANSI_RESET} llama={a['n']}  ours={b['n']}")
        lines.append(f"  {'idx':>4}  {'llama':>14}  {'ours':>14}  {'rel_err':>10}")
        for i, lv, ov, re in errs[:5]:
            flag = f"{ANSI_RED}✗{ANSI_RESET}"
            lines.append(f"  {i:>4}  {lv:>14.7g}  {ov:>14.7g}  {re:>10.4%} {flag}")
        lines.append(f"  {'mean':>4}  {a['mean']:>14.7g}  {b['mean']:>14.7g}  {mean_re:>10.4%}")
        lines.append(
            f"  {'absmax':>4}  {a['absmax']:>14.7g}  {b['absmax']:>14.7g}  {abmx_re:>10.4%}"
        )
    return matched, "\n".join(lines)


def compare_checkpoint(
    layer: int, step: str, llama: dict[tuple[int, str], Row], ours: dict[tuple[int, str], Row]
) -> str:
    """Prints one checkpoint's status line (and the details of a mismatch); returns "match",
    "mismatch" or "missing".
    """
    key = (layer, step)
    if key not in ours or key not in llama:
        which = "MISSING_OURS" if key in llama else "MISSING_LLAMA"
        print(f"{layer:>6}  {step:<22}  {ANSI_YELLOW}{which}{ANSI_RESET}")
        return "missing"
    matched, details = check_match(llama[key], ours[key], step)
    if matched:
        print(f"{layer:>6}  {step:<22}  {ANSI_GREEN}  OK{ANSI_RESET}")
        return "match"
    print(f"{layer:>6}  {step:<22}  {ANSI_RED}MISMATCH{ANSI_RESET}")
    print(details)
    return "mismatch"


def compare(
    llama_csv: str,
    ours_csv: str,
    filter_layer: int | None = None,
    filter_step: str | None = None,
) -> None:
    """Compares the llama.cpp and pz tensor dumps step by step (optionally one layer or step) and prints a coloured report."""
    print(f"\n{ANSI_CYAN}Loading llama.cpp dump:{ANSI_RESET} {llama_csv}")
    llama = load_csv(llama_csv)
    print(f"{ANSI_CYAN}Loading our engine dump:{ANSI_RESET} {ours_csv}")
    ours = load_csv(ours_csv)

    print(f"\n{ANSI_CYAN}llama.cpp checkpoints: {len(llama)}{ANSI_RESET}")
    print(f"{ANSI_CYAN}Our engine checkpoints: {len(ours)}{ANSI_RESET}\n")

    # All keys that appear in either dump
    all_keys = sorted(
        set(llama.keys()) | set(ours.keys()),
        key=lambda k: (k[0], STEP_ORDER.index(k[1]) if k[1] in STEP_ORDER else 99),
    )

    first_divergence = None
    counts = {"match": 0, "mismatch": 0, "missing": 0}

    print(f"{'LAYER':>6}  {'STEP':<22}  {'STATUS':>8}  DETAILS")
    print("─" * 72)

    for layer, step in all_keys:
        if filter_layer is not None and layer != filter_layer:
            continue
        if filter_step is not None and step != filter_step:
            continue
        outcome = compare_checkpoint(layer, step, llama, ours)
        counts[outcome] += 1
        if outcome == "mismatch" and first_divergence is None:
            first_divergence = (layer, step)
    n_match, n_mismatch, n_missing = counts["match"], counts["mismatch"], counts["missing"]

    print("\n" + "═" * 72)
    print(f"  Matched:    {ANSI_GREEN}{n_match}{ANSI_RESET}")
    print(f"  Mismatched: {ANSI_RED}{n_mismatch}{ANSI_RESET}")
    print(f"  Missing:    {ANSI_YELLOW}{n_missing}{ANSI_RESET}")
    if first_divergence:
        l, s = first_divergence
        print(f"\n  {ANSI_RED}⚡ First divergence: layer={l}, step={s}{ANSI_RESET}")
    else:
        print(f"\n  {ANSI_GREEN}✓ All present checkpoints match!{ANSI_RESET}")
    print()


def main() -> None:
    """Command-line entry point for the tensor-dump comparison."""
    ap = argparse.ArgumentParser(description="Compare tensor dumps from llama.cpp and our engine")
    ap.add_argument("llama_csv", help="CSV dump from llama_dump (llama.cpp)")
    ap.add_argument("ours_csv", help="CSV dump from our engine (--dump-tensors)")
    ap.add_argument("--layer", type=int, default=None, help="Filter to specific layer")
    ap.add_argument("--step", type=str, default=None, help="Filter to specific step name")
    args = ap.parse_args()

    compare(args.llama_csv, args.ours_csv, filter_layer=args.layer, filter_step=args.step)


if __name__ == "__main__":
    main()
