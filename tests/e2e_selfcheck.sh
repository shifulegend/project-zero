#!/usr/bin/env bash
# e2e_selfcheck.sh — `pz --self-check` end to end on the tiny random model that
# tests/make_tiny_native.py writes: each verdict (PASS, FAIL, SKIPPED), the way the lossy
# classifier heads and the tolerance change it, the probe length and its clamping to the context,
# and POST /v1/selfcheck leaving the numerics as configured.
#
# Usage: tests/e2e_selfcheck.sh [dense.gguf]   (needs ./pz, python3 and curl; not part of
# `make test`). With a dense GGUF model it also checks that --act-quant is not reported for it.
set -u

BIN="./pz"
DIR="$(mktemp -d)"
trap 'rm -rf "$DIR"' EXIT
FAIL=0

python3 tests/make_tiny_native.py "$DIR" || exit 1

run() { # <extra flags...>
    HOME="$DIR" "$BIN" --model "$DIR/model.bin" --tokenizer "$DIR/tokenizer.bin" --self-check \
        --threads 2 --temperature 0 --seed 1 --no-update-check --no-calibrate "$@" </dev/null 2>&1
}

check() { # <name> <expected substring> <output>
    if grep -qF -- "$2" <<<"$3"; then
        echo "  [PASS] $1"
    else
        echo "  [FAIL] $1 (no \"$2\")"
        FAIL=1
    fi
}

out=$(run)
check "default probe passes" "self-check PASS: act-quant int8, head bf16" "$out"
check "default probe scores the passage" "47 tokens" "$out"
check "default tolerance is 1%" "tolerance 1.00%" "$out"
out=$(run --classifier int8)
check "an int8 head is named" "head int8" "$out"
out=$(run --classifier int4 --quality-tolerance 0.0001)
# A random model's int4 head may score better than the reference on some CPUs, which passes by
# design, so this checks the line's content, not the verdict.
check "int4 head under a tiny tolerance is scored" "act-quant int8, head int4" "$out"
check "the tiny tolerance is echoed" "tolerance 0.00%" "$out"
out=$(run --classifier int4 --quality-tolerance 50)
check "a generous tolerance passes the same head" \
    "self-check PASS: act-quant int8, head int4" "$out"
check "the tolerance is echoed" "tolerance 50.00%" "$out"
out=$(run --self-check-tokens 40)
check "the probe length is honoured" "19 tokens" "$out"
out=$(run --self-check-tokens 8)
check "a probe shorter than 16 tokens is refused" "--self-check-tokens: 8 is outside 16..4096" "$out"
out=$(run --ctx-size 12)
check "a context under 16 tokens skips the probe" \
    "self-check SKIPPED: context too short for the probe (12 tokens)" "$out"
out=$(run --ctx-size 20)
check "a short context clamps the probe" "9 tokens" "$out"

out=$(run --ctx-size 15)
check "15 tokens still skips" \
    "self-check SKIPPED: context too short for the probe (15 tokens)" "$out"
out=$(run --ctx-size 16)
check "16 tokens runs, and the context bounds the scored tokens" "7 tokens" "$out"

# --act-quant applies to ternary models only: a dense GGUF model's line names none (issue #130).
if [ -n "${1:-}" ]; then
    dense=$(HOME="$DIR" "$BIN" --model "$1" --self-check --threads 2 --no-update-check \
        --no-calibrate --classifier int8 </dev/null 2>&1)
    check "a dense model reports its head" "self-check PASS: head int8" "$dense"
    if grep -q "act-quant" <<<"$dense"; then
        echo "  [FAIL] a dense model's self-check names act-quant"
        FAIL=1
    else
        echo "  [PASS] a dense model's self-check names no act-quant"
    fi
fi

# The probe changes the process-wide numerics while it scores the reference: after it, the server
# must still run (and a second probe must score) as configured.
PORT=$(python3 -c 'import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])')
HOME="$DIR" "$BIN" --model "$DIR/model.bin" --tokenizer "$DIR/tokenizer.bin" --server \
    --port "$PORT" --classifier int8 --threads 2 --no-update-check --no-calibrate \
    </dev/null >"$DIR/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; rm -rf "$DIR"' EXIT
for _ in $(seq 1 50); do
    curl -s -o /dev/null "localhost:$PORT/health" && break
    sleep 0.2
done
probe() {
    curl -s -X POST "localhost:$PORT/v1/selfcheck" -H 'Content-Type: application/json' -d '{}'
}
first=$(probe)
second=$(probe)
check "the endpoint reports the configured head" '"classifier":"int8"' "$first"
check "and the configured activations (the startup check restored them)" \
    '"act_quant":"int8"' "$first"
timeless() { sed 's/"seconds":[^,}]*//' <<<"$1"; }
if [ -n "$first" ] && [ "$(timeless "$first")" = "$(timeless "$second")" ]; then
    echo "  [PASS] a second probe answers exactly as the first (numerics restored)"
else
    echo "  [FAIL] a second probe differs from the first: $first vs $second"
    FAIL=1
fi
kill $SERVER 2>/dev/null

if [ "$FAIL" -ne 0 ]; then
    echo "e2e_selfcheck: FAILED"
    exit 1
fi
echo "e2e_selfcheck: all passed"
