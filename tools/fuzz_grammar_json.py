#!/usr/bin/env python3
"""
fuzz_grammar_json.py — TS-2.1: differential fuzzing of the JSON grammar PDA
(src/sampling/grammar_json.c) against Python's json.loads.

Generates candidate byte strings via three generators (uniform random,
random tokens from the JSON alphabet, valid-JSON-mutated-by-1-3-edits) plus
a prefix-truncation sweep of valid JSON documents, feeds them all through
tools/grammar_json_verdict (a batch harness driving the real production
json_grammar_step()/json_grammar_finalize()), and cross-checks each verdict
against json.loads.

    Our verdict      | json.loads | Meaning
    DONE              | parses     | agree
    DONE              | raises     | FALSE ACCEPT -- P0 bug (would emit invalid JSON)
    INVALID           | parses     | FALSE REJECT -- P0 bug (would block valid output)
    INCOMPLETE         | raises     | agree (valid prefix, incomplete)

Critical asymmetry (checked separately, see check_prefix_asymmetry): a
*prefix* our PDA rejects (INVALID) must never be a prefix of any valid JSON
-- i.e. truncating valid JSON at any offset must never produce INVALID.

Usage: tools/fuzz_grammar_json.py [--n N] [--seed S] [--harness PATH]
Builds the C harness on the fly if --harness is not given and no built copy
is found at the default cache path.
"""

import argparse
import base64
import json
import os
import random
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_HARNESS_SRC = os.path.join(REPO_ROOT, "tools", "grammar_json_verdict.c")
DEFAULT_HARNESS_BIN = os.path.join(REPO_ROOT, "build", "grammar_json_verdict_fuzz")

JSON_ALPHABET = '{}[]",:0123456789abcdefghijklmnopqrstuvwxyz \t\n-+.eE\\'

VALID_SEEDS = [
    "null",
    "true",
    "false",
    "0",
    "-0",
    "42",
    "-17",
    "3.14",
    "1e10",
    "-2.5e-3",
    '""',
    '"hello"',
    '"a\\nb\\"c"',
    '"\\u0041"',
    "[]",
    "[1,2,3]",
    "[[1],[2,[3]]]",
    "[null,true,false]",
    "{}",
    '{"a":1}',
    '{"a":1,"b":[1,2,{"c":true}]}',
    '{"nested":{"deep":{"deeper":{"deepest":[1,2,3]}}}}',
    '[1, 2, 3.5, "x", null, true, false, {"k":"v"}]',
]


def build_harness(path: str) -> str:
    """Path of the compiled fuzz harness, building it when it does not exist yet."""
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cc = os.environ.get("CC", "gcc")
    cmd = [
        cc,
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Iinclude",
        "-D_POSIX_C_SOURCE=200809L",
        "-O2",
        "-o",
        path,
        os.path.join(REPO_ROOT, "tools", "grammar_json_verdict.c"),
        os.path.join(REPO_ROOT, "src", "sampling", "grammar_json.c"),
    ]
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    return path


Result = tuple[str, int, bytes]  # (verdict, invalid offset, input bytes)
Failure = tuple[bytes, int]  # (input bytes, invalid offset)


def gen_uniform_random(rng: random.Random, n: int, maxlen: int = 40) -> list[bytes]:
    """`n` random strings of random bytes."""
    out = []
    for _ in range(n):
        length = rng.randint(0, maxlen)
        out.append(bytes(rng.randrange(256) for _ in range(length)))
    return out


def gen_alphabet_random(rng: random.Random, n: int, maxlen: int = 60) -> list[bytes]:
    """`n` random strings over a small JSON-like alphabet."""
    out = []
    for _ in range(n):
        length = rng.randint(0, maxlen)
        out.append("".join(rng.choice(JSON_ALPHABET) for _ in range(length)).encode())
    return out


def gen_mutated_valid(rng: random.Random, n: int) -> list[bytes]:
    """`n` strings made by mutating valid JSON seeds."""
    out = []
    for _ in range(n):
        s = list(rng.choice(VALID_SEEDS))
        n_edits = rng.randint(1, 3)
        for _ in range(n_edits):
            if not s:
                s = list(rng.choice(VALID_SEEDS))
            op = rng.choice(("insert", "delete", "replace"))
            pos = rng.randrange(len(s) + 1) if op == "insert" else rng.randrange(len(s))
            if op == "insert":
                s.insert(pos, rng.choice(JSON_ALPHABET))
            elif op == "delete" and s:
                del s[pos]
            elif op == "replace" and s:
                s[pos] = rng.choice(JSON_ALPHABET)
        out.append("".join(s).encode())
    return out


def gen_prefix_truncations() -> list[bytes]:
    """Every offset of every valid seed, plus the full string itself."""
    out = []
    for seed in VALID_SEEDS:
        b = seed.encode()
        for i in range(len(b) + 1):
            out.append(b[:i])
    return out


def run_harness(harness: str, candidates: list[bytes]) -> list[Result]:
    """candidates: list[bytes]. Returns list[(verdict, invalid_offset, raw_bytes)]."""
    b64_lines = "\n".join(base64.b64encode(c).decode() for c in candidates) + "\n"
    proc = subprocess.run([harness], input=b64_lines, capture_output=True, text=True, check=True)
    results: list[Result] = []
    for line, original in zip(proc.stdout.splitlines(), candidates, strict=False):
        parts = line.split("\t", 2)
        verdict, offset = parts[0], int(parts[1])
        results.append((verdict, offset, original))
    return results


def json_loads_verdict(raw: bytes) -> bool:
    """Whether Python's json module accepts the bytes (the reference verdict)."""
    try:
        json.loads(raw.decode("utf-8", errors="surrogateescape"))
        return True
    except (ValueError, RecursionError):  # invalid JSON, bad UTF-8, or nested too deeply
        return False


def check_differential(results: list[Result]) -> tuple[list[Failure], list[Failure]]:
    """Compares the grammar's verdicts with Python's and reports false accepts and false rejects."""
    false_accepts: list[Failure] = []
    false_rejects: list[Failure] = []
    for verdict, offset, raw in results:
        parses = json_loads_verdict(raw)
        if verdict == "DONE" and not parses:
            false_accepts.append((raw, offset))
        elif verdict == "INVALID" and parses:
            false_rejects.append((raw, offset))
    return false_accepts, false_rejects


def check_prefix_asymmetry(results: list[Result]) -> list[Failure]:
    """Any INVALID verdict among prefix-truncation candidates is a bug:
    a prefix of valid JSON must never be flatly invalid (it should be
    INCOMPLETE or DONE, never a sink state)."""
    bad: list[Failure] = []
    for verdict, offset, raw in results:
        if verdict == "INVALID":
            bad.append((raw, offset))
    return bad


def report_generator(harness: str, label: str, candidates: list[bytes]) -> bool:
    """Runs one generator's candidates through the harness, prints the verdict and the first
    disagreements; True when there are any.
    """
    results = run_harness(harness, candidates)
    false_accepts, false_rejects = check_differential(results)
    failed = bool(false_accepts or false_rejects)
    status = "FAIL" if failed else "PASS"
    print(
        f"  [{status}] {label}: {len(candidates)} candidates, "
        f"{len(false_accepts)} false-accepts, {len(false_rejects)} false-rejects"
    )
    for raw, _off in false_accepts[:5]:
        print(f"      FALSE ACCEPT: our=DONE json.loads=raises  bytes={raw!r}")
    for raw, off in false_rejects[:5]:
        print(f"      FALSE REJECT: our=INVALID(@{off}) json.loads=parses  bytes={raw!r}")
    return failed


def report_prefixes(harness: str, prefixes: list[bytes]) -> bool:
    """Prefix-truncation asymmetry check: prints the verdict; True when a prefix went INVALID."""
    print(
        f"--- Prefix-truncation asymmetry check ({len(prefixes)} prefixes of {len(VALID_SEEDS)} valid seeds) ---"
    )
    bad_prefixes = check_prefix_asymmetry(run_harness(harness, prefixes))
    status = "PASS" if not bad_prefixes else "FAIL"
    print(f"  [{status}] no prefix of valid JSON is ever INVALID: {len(bad_prefixes)} violations")
    for raw, off in bad_prefixes[:10]:
        print(f"      VIOLATION: prefix={raw!r} went INVALID at offset {off}")
    return bool(bad_prefixes)


def main() -> None:
    """Command-line entry point for the grammar fuzzer."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="candidates per generator (default 3000)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--harness", default=DEFAULT_HARNESS_BIN)
    args = ap.parse_args()

    harness = build_harness(args.harness)
    rng = random.Random(args.seed)

    print(f"=== TS-2.1 grammar differential fuzzing (seed={args.seed}, n={args.n}/generator) ===")

    uniform = gen_uniform_random(rng, args.n)
    alphabet = gen_alphabet_random(rng, args.n)
    mutated = gen_mutated_valid(rng, args.n)
    prefixes = gen_prefix_truncations()

    all_fail = False
    for label, candidates in (
        ("uniform random", uniform),
        ("JSON-alphabet random", alphabet),
        ("mutated valid JSON", mutated),
    ):
        all_fail |= report_generator(harness, label, candidates)
    all_fail |= report_prefixes(harness, prefixes)

    print()
    if all_fail:
        print("=== TS-2.1: FAILED -- see violations above ===")
        sys.exit(1)
    else:
        total = args.n * 3 + len(prefixes)
        print(f"=== TS-2.1: PASSED -- {total} candidates, 0 disagreements with json.loads ===")


if __name__ == "__main__":
    main()
