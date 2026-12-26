#!/usr/bin/env python3
"""
parse_llama_log.py — Parses llama-eval-callback stderr output into a CSV
that matches the format written by our engine's --dump-tensors.

The eval-callback output looks like:
    common_debug_cb_eval:          attn_norm = (f32) RMS_NORM(...) = {2048, 1, 1, 1}
        [
            [
                [      1.234,    -0.567, ..., ],
            ],
        ]
        sum = 42.0

Usage:
    python3 parse_llama_log.py llama_raw.txt llama_tensors.csv
"""

import csv
import re
import sys

# Tensor names we care about (must match CAPTURE_PATTERNS in compare_tensors.py)
KEEP = {
    "attn_norm",
    "ffn_norm",
    "kv_cmpr",
    "kv",
    "q",
    "q_pe",
    "k_pe",
    "Qcur",
    "Kcur",
    "Vcur_cont",
    "Vcur",
    "ffn_moe_logits",
    "ffn_moe_probs",
    "ffn_moe_out",
    "ffn_shexp",
    "ffn_out",
    "l_out",
    "result_norm",
    "result_output",
}

# Matches the header line for each tensor
RE_HEADER = re.compile(r"common_debug_cb_eval:\s+(\S+)\s+=\s+\((\w+)\).*?=\s+\{([^}]+)\}")
# Matches float values in content lines
RE_FLOAT = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?")
# Matches the sum line
RE_SUM = re.compile(r"\bsum\s*=\s*([-+]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?)")


def extract_layer(name: str) -> tuple[str, int]:
    """Try to strip a trailing _<N> layer index from the tensor name."""
    m = re.search(r"_(\d+)$", name)
    if m:
        return name[: m.start()], int(m.group(1))
    return name, -1


Row = tuple[int, str, list[float]]


class _LogReader:
    """Collects (layer, step, values) rows from the lines of a raw llama.cpp tensor log."""

    def __init__(self) -> None:
        self.rows: list[Row] = []
        self.name: str | None = None
        self.layer = -1
        self.vals: list[float] = []
        self.collecting = False

    def flush(self) -> None:
        """Keeps the pending tensor, if it has values."""
        if self.name and self.vals:
            self.rows.append((self.layer, self.name, self.vals[:]))

    def feed(self, line: str) -> None:
        """Consumes one log line: a tensor header, a value line or a sum line."""
        m = RE_HEADER.search(line)
        if m:
            self.flush()
            self.name, self.layer = extract_layer(m.group(1))
            self.vals = []
            self.collecting = self.name in KEEP
            return
        if not self.collecting:
            return
        # Accumulate float values
        self.vals.extend(float(v) for v in RE_FLOAT.findall(line))
        # Sum line marks end of this tensor's value block
        if RE_SUM.search(line) and self.vals:
            self.flush()
            self.name = None
            self.vals = []
            self.collecting = False


def parse_log(raw_path: str) -> list[Row]:
    """Reads a raw llama.cpp tensor log into (layer, step, values) rows for the kept tensors."""
    reader = _LogReader()
    with open(raw_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            reader.feed(line)
    reader.flush()  # the file may end without a sum line
    return reader.rows


def write_csv(csv_path: str, rows: list[Row]) -> int:
    """Writes one summary row per non-empty tensor; returns how many rows were written."""
    written = 0
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "layer",
                "step",
                "n_elem",
                "v0",
                "v1",
                "v2",
                "v3",
                "v4",
                "v5",
                "v6",
                "v7",
                "mean",
                "absmax",
            ]
        )
        for layer, name, vals in rows:
            if not vals:
                continue
            n = len(vals)
            v8 = (vals + [0.0] * 8)[:8]
            mean = sum(vals) / n
            abmx = max(abs(v) for v in vals)
            w.writerow([layer, name, n] + v8 + [mean, abmx])
            written += 1
    return written


def main() -> None:
    """Command-line entry point: converts a raw llama.cpp tensor log into a CSV."""
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} llama_raw.txt llama_tensors.csv")
        sys.exit(1)

    raw_path = sys.argv[1]
    csv_path = sys.argv[2]
    written = write_csv(csv_path, parse_log(raw_path))

    print(f"[parse_llama_log] {written} tensor rows → {csv_path}")


if __name__ == "__main__":
    main()
