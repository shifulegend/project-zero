#!/usr/bin/env bash
# e2e_search_summary.sh — the end-of-generation summary starts on its own line in every decoding
# path (plain "[gen]", --best-of "[best-of]", --mcts "[mcts]"), also when stdout and stderr are
# merged: it used to run into the generated text ("Tokyo.[best-of] 2 candidates ...").
#
# Usage: tests/e2e_search_summary.sh <model.gguf>
# Requires ./pz; not part of `make test`.
set -u

MODEL="${1:?usage: e2e_search_summary.sh <model.gguf>}"
BIN="./pz"
FAIL=0
RUN=("$BIN" --model "$MODEL" --prompt "Capital of Japan is" --max-tokens 6 --temperature 0.7
    --seed 1 --no-calibrate --threads 2)

check() { # check <label> <tag> <extra args...>
    local label=$1 tag=$2
    shift 2
    local out
    out=$("${RUN[@]}" "$@" 2>&1 </dev/null)
    if echo "$out" | grep -q "^\\[$tag\\]"; then
        echo "  [PASS] $label: [$tag] starts its line"
    else
        echo "  [FAIL] $label: [$tag] runs into the reply: $(echo "$out" | grep "\[$tag\]")"
        FAIL=$((FAIL + 1))
    fi
}

echo "=== end-of-generation summary placement ==="
check "plain" gen
check "best-of" best-of --best-of 2
check "mcts" mcts --mcts 4
echo "=== $((3 - FAIL)) passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
