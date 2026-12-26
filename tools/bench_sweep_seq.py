#!/usr/bin/env python3
"""
bench_sweep_seq.py — strictly sequential thread sweep (Addendum AJ methodology).

One process at a time, best of N runs per thread count, fixed cooldowns, same
prompt for every run. Each run is saved verbatim with DATE/CMD/PROMPT headers
(the format tools/make_sweep_screenshots.py renders), plus wall time, max RSS
and CPU% measured with os.wait4 (no /usr/bin/time needed).

Usage:
  python3 tools/bench_sweep_seq.py --out benchmark_results/sweep_YYYY-MM-DD \\
      --suite smollm2_pz_bf16:models/SmolLM2-135M-Instruct-f16.gguf:--classifier,bf16 \\
      [--suite ...] [--threads 1-4] [--runs 3] [--tokens 500] [--cooldown 10]

A suite is NAME:MODEL[:extra,args,comma,separated] (Project Zero). Reference engines:
  --ref-suite NAME:path/to/llama-completion:MODEL[:extra]   (llama.cpp / bitnet.cpp)
  --cli-suite NAME:path/to/llama-cli:MODEL[:extra]          (ik_llama.cpp: non-interactive by
                                                             default, has no -no-cnv flag)
--fixed-length makes every engine do the same work: raw prompt, EOS ignored, exactly
--tokens generated (PZ: --raw-prompt --ignore-eos; llama.cpp: -no-cnv --ignore-eos).
"""

import argparse
import csv
import datetime
import json
import os
import re
import subprocess
import time
from typing import Any

PROMPT = (
    "Explain what machine learning is and how neural networks work. Discuss supervised "
    "learning, unsupervised learning, and reinforcement learning with real-world examples of each."
)
ENGINE = "./pz"


def host_cpu() -> str:
    """CPU model string — recorded per run because cloud containers can be moved to
    different hardware by a restart (2026-10-19: a sweep's host changed mid-way)."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            name = next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), "?")
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            model = next((l.split(":", 1)[1].strip() for l in f if l.startswith("model\t")), "?")
        return f"{name} (model {model}, {os.cpu_count()} vCPU)"
    except OSError:
        return "unknown"


HOST_CPU = host_cpu()


def parse_threads(spec: str) -> list[int]:
    """Thread counts from "N", "A-B" or "a,b,c"."""
    if "-" in spec:
        a, b = spec.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in spec.split(",")]


def run_once(cmd: list[str], log_path: str | None) -> tuple[str, float, float, float, int]:
    """Run cmd, capture stdout+stderr, return (text, wall_s, maxrss_mb, cpu_pct)."""
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL
    )
    assert proc.stdout is not None  # stdout=PIPE above
    out = proc.stdout.read()
    _, status, ru = os.wait4(proc.pid, 0)
    proc.returncode = os.waitstatus_to_exitcode(status)
    wall = time.monotonic() - t0
    cpu = (ru.ru_utime + ru.ru_stime) / wall * 100.0 if wall > 0 else 0.0
    return out.decode("utf-8", "replace"), wall, ru.ru_maxrss / 1024.0, cpu, proc.returncode


def gen_toks(text: str) -> tuple[float | None, int | None]:
    """(generation tok/s, token count) from a pz or llama.cpp/bitnet.cpp log, or (None, None)."""
    m = re.search(r"\[gen\]\s+([\d.]+)\s+tok/s\s+\((\d+) tokens\)", text)
    if m:
        return float(m.group(1)), int(m.group(2))
    # llama.cpp / bitnet.cpp (common_perf_print): "eval time = X ms / N runs (... , T tokens per
    # second)"
    m = re.search(
        r"(?<!prompt )\beval time =\s*[\d.]+ ms /\s*(\d+) (?:runs|tokens)\s*\([^,]+,\s*([\d.]+)"
        r" tokens per second",
        text,
    )
    if m:
        return float(m.group(2)), int(m.group(1)) + 1  # + the token sampled from the prompt pass
    return None, None


def prompt_toks(text: str) -> float | None:
    """Prompt-evaluation tok/s from a llama.cpp-style log, or None."""
    m = re.search(
        r"prompt eval time =\s*[\d.]+ ms /\s*\d+ tokens\s*\([^,]+,\s*([\d.]+) tokens per second",
        text,
    )
    return float(m.group(1)) if m else None


SUMMARY_HEADER = [
    "suite",
    "threads",
    "run",
    "gen_tok_s",
    "tokens",
    "wall_s",
    "max_rss_mb",
    "cpu_pct",
    "exit",
]


def parse_args() -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    """The command-line options (the parser is returned too, for its error reporting)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--suite", action="append", default=[], help="Project Zero suite NAME:MODEL[:extra,args]"
    )
    ap.add_argument(
        "--ref-suite",
        action="append",
        default=[],
        help="llama.cpp-family suite NAME:BINARY:MODEL[:extra,args] (llama-completion)",
    )
    ap.add_argument(
        "--cli-suite",
        action="append",
        default=[],
        help="llama-cli suite without -no-cnv (ik_llama.cpp) NAME:BINARY:MODEL[:extra,args]",
    )
    ap.add_argument(
        "--fixed-length",
        action="store_true",
        help="same work for every engine: raw prompt + ignore EOS (PZ --raw-prompt --ignore-eos)",
    )
    ap.add_argument("--threads", default="1-4")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=500)
    ap.add_argument("--cooldown", type=float, default=10.0)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument(
        "--resume",
        action="store_true",
        help="skip (suite, threads, run) rows already in OUT/summary.csv (after a restart)",
    )
    return ap, ap.parse_args()


def read_done(summary_path: str) -> dict[tuple[str, int, int], float]:
    """(suite, threads, run) -> tok/s of the rows already recorded in a summary.csv."""
    done = {}
    with open(summary_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("gen_tok_s"):
                done[(row["suite"], int(row["threads"]), int(row["run"]))] = float(row["gen_tok_s"])
    return done


def parse_jobs(a: argparse.Namespace) -> list[tuple[str, str, str, str, list[str]]]:
    """(name, kind, binary, model, extra args) for every --suite, --ref-suite and --cli-suite."""
    jobs = []
    for spec in a.suite:
        parts = spec.split(":", 2)
        extra = parts[2].split(",") if len(parts) > 2 and parts[2] else []
        jobs.append((parts[0], "pz", ENGINE, parts[1], extra))
    for kind, specs in (("ref", a.ref_suite), ("cli", a.cli_suite)):
        for spec in specs:
            parts = spec.split(":", 3)
            extra = parts[3].split(",") if len(parts) > 3 and parts[3] else []
            jobs.append((parts[0], kind, parts[1], parts[2], extra))
    return jobs


def build_cmd(
    a: argparse.Namespace, job: tuple[str, str, str, str, list[str]], t: int
) -> list[str]:
    """The command line of one run: Project Zero's flags for kind pz, else llama.cpp's."""
    _name, kind, binary, model, extra = job
    if kind == "pz":
        cmd = [
            binary,
            "--model",
            model,
            "--prompt",
            a.prompt,
            "--max-tokens",
            str(a.tokens),
            "--temperature",
            "0",
            "--threads",
            str(t),
            "--no-update-check",
        ] + extra
        return cmd + ["--raw-prompt", "--ignore-eos"] if a.fixed_length else cmd
    cmd = (
        [binary, "-m", model, "-p", a.prompt, "-n", str(a.tokens), "--temp", "0", "-t", str(t)]
        + (["-no-cnv"] if kind == "ref" else [])
        + extra
    )
    return cmd + ["--ignore-eos"] if a.fixed_length else cmd


def run_one(
    a: argparse.Namespace,
    sw: Any,
    sf: Any,
    where: tuple[str, str, int, int],
    cmd: list[str],
) -> float | None:
    """Runs one command, saves its output verbatim, appends its summary row and prints it."""
    name, tdir, t, r = where
    text, wall, rss, cpu, rc = run_once(cmd, None)
    tps, ntok = gen_toks(text)
    ptps = prompt_toks(text)
    stamp = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    with open(os.path.join(tdir, f"run{r}.txt"), "w", encoding="utf-8") as f:
        f.write(
            f"=== {name} t={t} run {r} ===\nDATE: {stamp}\nHOST_CPU: {HOST_CPU}\nCMD:"
            f" {' '.join(cmd)}\nPROMPT: {a.prompt}\n{'=' * 60}\n{text}\nPERF:"
            f" wall={wall:.2f}s max_rss={rss:.0f}MB cpu={cpu:.0f}% exit={rc}\n"
            + (f"PROMPT_TPS: {ptps}\n" if ptps else "")
        )
    sw.writerow(
        [
            name,
            t,
            r,
            tps if tps is not None else "",
            ntok or "",
            f"{wall:.2f}",
            f"{rss:.0f}",
            f"{cpu:.0f}",
            rc,
        ]
    )
    sf.flush()
    status = "" if rc == 0 else f"  FAILED (exit {rc}{', signal' if rc < 0 else ''})"
    print(
        f"  t={t} run {r}: {tps} tok/s ({ntok} tok)  wall {wall:.1f}s  rss {rss:.0f}MB "
        f" cpu {cpu:.0f}%{status}",
        flush=True,
    )
    return tps


def run_thread(
    a: argparse.Namespace,
    out: tuple[Any, Any],
    job: tuple[str, str, str, str, list[str]],
    t: int,
    done: dict[tuple[str, int, int], float],
) -> None:
    """All runs of one suite at one thread count, then the best figure and the cooldown."""
    name = job[0]
    tdir = os.path.join(a.out, name, f"t{t}")
    os.makedirs(tdir, exist_ok=True)
    best = None
    for r in range(1, a.runs + 1):
        if (name, t, r) in done:
            print(f"  t={t} run {r}: already recorded (resume)", flush=True)
            best = max(best or 0.0, done[(name, t, r)])
            continue
        tps = run_one(a, out[0], out[1], (name, tdir, t, r), build_cmd(a, job, t))
        if tps is not None and (best is None or tps > best):
            best = tps
        time.sleep(a.cooldown)
    print(f"  t={t} BEST {best} tok/s", flush=True)
    time.sleep(a.cooldown)


def merge_meta(mpath: str, meta: dict[str, Any], threads: list[int]) -> dict[str, Any]:
    """Resumed sweeps (same --out) merge into the existing meta.json."""
    if not os.path.exists(mpath):
        return meta
    with open(mpath, encoding="utf-8") as f:
        old = json.load(f)
    old["suites"].update(meta["suites"])
    old["threads"] = sorted(set(old.get("threads", [])) | set(threads))
    old["finished"] = meta["finished"]
    old.setdefault("resumed", []).append(meta["started"])
    result: dict[str, Any] = old
    return result


def main() -> None:
    """Command-line entry point: runs the thread sweep and writes the results."""
    ap, a = parse_args()

    os.makedirs(a.out, exist_ok=True)
    threads = parse_threads(a.threads)
    summary_path = os.path.join(a.out, "summary.csv")
    new = not os.path.exists(summary_path)
    done = read_done(summary_path) if a.resume and not new else {}
    sf = open(summary_path, "a", encoding="utf-8", newline="")
    sw = csv.writer(sf)
    if new:
        sw.writerow(SUMMARY_HEADER)

    meta: dict[str, Any] = {
        "prompt": a.prompt,
        "max_tokens": a.tokens,
        "runs": a.runs,
        "cooldown_s": a.cooldown,
        "threads": threads,
        "suites": {},
        "started": datetime.datetime.now().astimezone().isoformat(),
    }

    jobs = parse_jobs(a)
    if not jobs:
        ap.error("give at least one --suite, --ref-suite or --cli-suite")

    for job in jobs:
        name, kind, binary, model, extra = job
        meta["suites"][name] = {"engine": kind, "binary": binary, "model": model, "extra": extra}
        print(f"\n=== {name}  ({model} {' '.join(extra)}) ===", flush=True)
        for t in threads:
            run_thread(a, (sw, sf), job, t, done)

    meta["finished"] = datetime.datetime.now().astimezone().isoformat()
    meta = merge_meta(os.path.join(a.out, "meta.json"), meta, threads)
    with open(os.path.join(a.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    sf.close()


if __name__ == "__main__":
    main()
