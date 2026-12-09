#!/usr/bin/env bash
# e2e_perplexity.sh — `pz --perplexity` end to end on the tiny random model that
# tests/make_tiny_native.py writes: how a text is cut into chunks (--ppl-ctx, --ppl-chunks, the
# --ctx-size cap), which tokens are scored (the second half of each chunk), and each way it is
# refused (a text shorter than one chunk, a chunk under 4 tokens, a negative chunk limit).
#
# Usage: tests/e2e_perplexity.sh        (needs ./pz and python3; not part of `make test`)
set -u

BIN="./pz"
DIR="$(mktemp -d)"
trap 'rm -rf "$DIR"' EXIT
FAIL=0

python3 tests/make_tiny_native.py "$DIR" || exit 1
python3 - "$DIR" <<'PY'
import random, sys
r = random.Random(7)
words = ("the of and to in a is that for it as was with be by on not he this are or his from at "
         "which but have an had they you were their one all we can her has there been if more "
         "when will would who so no").split()
def text(n):
    return " ".join(r.choice(words) for _ in range(n)) + "\n"
open(sys.argv[1] + "/short.txt", "w").write(text(6))
open(sys.argv[1] + "/mid.txt", "w").write(text(150))
PY

run() { # <text file> [extra flags...]
    local f="$1"; shift
    HOME="$DIR" "$BIN" --model "$DIR/model.bin" --tokenizer "$DIR/tokenizer.bin" \
        --perplexity "$DIR/$f" --threads 2 --temperature 0 --seed 1 --no-update-check \
        --no-calibrate "$@" </dev/null 2>&1
}

check() { # <name> <expected substring> <output>
    if grep -qF -- "$2" <<<"$3"; then
        echo "  [PASS] $1"
    else
        echo "  [FAIL] $1 (no \"$2\")"
        FAIL=1
    fi
}

out=$(run mid.txt --ppl-ctx 16)
check "the text is cut into full chunks" "n_ctx 16, 36 chunk(s)" "$out"
check "only the second half of each chunk is scored" "(252 tokens scored, 36 chunks" "$out"
check "a final estimate is printed" "Final estimate: PPL = " "$out"
out=$(run mid.txt --ppl-ctx 4)
check "the smallest chunk is 4 tokens" "n_ctx 4, 147 chunk(s)" "$out"
check "its scored tokens" "(147 tokens scored, 147 chunks" "$out"
out=$(run mid.txt --ppl-ctx 5)
check "an odd chunk size scores the longer half" "(236 tokens scored, 118 chunks" "$out"
out=$(run mid.txt --ppl-ctx 32 --ppl-chunks 2)
check "--ppl-chunks limits the chunks" "(30 tokens scored, 2 chunks" "$out"
out=$(run mid.txt --ppl-ctx 16 --ppl-chunks 0)
check "--ppl-chunks 0 means every chunk" "(252 tokens scored, 36 chunks" "$out"
out=$(run short.txt --ppl-ctx 16)
check "a chunk that fits once" "(7 tokens scored, 1 chunks" "$out"
out=$(run short.txt --ctx-size 20 --ppl-ctx 64)
check "the context size caps the chunk" "(9 tokens scored, 1 chunks" "$out"
out=$(run short.txt)
check "a text shorter than one chunk is refused" "perplexity needs at least --ppl-ctx" "$out"
out=$(run mid.txt --ppl-ctx 3)
check "a chunk under 4 tokens is refused" "--ppl-ctx must be >= 4" "$out"
out=$(run mid.txt --ppl-chunks -1)
check "a negative chunk limit is refused" "--ppl-chunks must be >= 0" "$out"

if [ "$FAIL" -ne 0 ]; then
    echo "e2e_perplexity: FAILED"
    exit 1
fi
echo "e2e_perplexity: all passed"
