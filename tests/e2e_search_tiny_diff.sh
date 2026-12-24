#!/usr/bin/env bash
# e2e_search_tiny_diff.sh — differential check for the search paths (--mcts, --reasoning, best-of)
# on the tiny random native model from tests/make_tiny_native.py. Runs a fixed set of option
# combinations with fixed seeds and writes the output, minus the timing figures, to a file. Run it
# with the binary built before a change and with the one built after, then `diff` the two files:
# they must be identical. Not part of `make test` (it needs two binaries to mean anything).
#
# Usage: tests/e2e_search_tiny_diff.sh <pz binary> <out file>
set -u
BIN="${1:?usage: $0 <pz binary> <out file>}"
OUT="${2:?usage: $0 <pz binary> <out file>}"
DIR="$(mktemp -d)"
trap 'rm -rf "$DIR"' EXIT
python3 "$(dirname "$0")/make_tiny_native.py" "$DIR" >/dev/null || exit 1
: >"$OUT"

run() { # <label> <flags...>
    local label="$1"; shift
    {
        echo "== $label"
        HOME="$DIR" "$BIN" --model "$DIR/model.bin" --tokenizer "$DIR/tokenizer.bin" \
            --no-update-check --no-calibrate --threads 1 "$@" </dev/null 2>&1 |
            sed -E 's/[0-9.]+ tok\/s//; s/[0-9.]+ ?(ms|s)\b//g' |
             grep -vE '^\[perf\]|^[│╭╰├┌└#]|^Active:|^\[profile\]|^KV cache:|^Project Zero' |
             grep -vE 'Free RAM|bandwidth|RAM budget'
        echo "rc=${PIPESTATUS[0]}"
    } >>"$OUT"
}

for seed in 1 3 7; do
    for cfg in "2 2 3 4" "6 2 3 4" "9 3 4 3" "5 1 2 8" "12 4 6 2"; do
        read -r sims expand depth step <<<"$cfg"
        for temp in 0 0.8; do
            run "mcts s=$seed $cfg t=$temp" --prompt hello --max-tokens 24 --seed "$seed" \
                --temperature "$temp" --mcts "$sims" --mcts-expand "$expand" \
                --mcts-depth "$depth" --mcts-step-tokens "$step"
        done
    done
done
run "mcts tiny budget" --prompt hello --max-tokens 3 --seed 2 --mcts 4 --mcts-expand 2
run "mcts max-tokens 1" --prompt hello --max-tokens 1 --seed 2 --mcts 4 --mcts-expand 2
run "mcts zero sims" --prompt hello --max-tokens 8 --seed 2 --mcts 0
run "reasoning" --prompt hello --max-tokens 16 --seed 2 --temperature 0 --reasoning
run "reasoning hot" --prompt hello --max-tokens 16 --seed 2 --temperature 0.7 \
    --top-p 0.9 --reasoning
run "best-of" --prompt hello --max-tokens 12 --seed 2 --temperature 0.8 --best-of 3
echo "wrote $OUT ($(grep -c '^==' "$OUT") runs)"
