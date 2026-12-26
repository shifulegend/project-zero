#!/usr/bin/env bash
# e2e_kv_context.sh — the startup KV line and the context length follow the model and the memory
# budget, with no fixed window: a model with a long native context keeps all of it when the
# budget holds it, the line names what bounded it, and a --ctx-size over the budget says so.
#
# Usage: tests/e2e_kv_context.sh <model.gguf>   (any model with a context above 1024)
# Requires ./pz; not part of `make test`.
set -u

MODEL="${1:?usage: e2e_kv_context.sh <model.gguf>}"
FAIL=0
# stderr is what the checks read; stdout is dropped.
run() { { ./pz --model "$MODEL" --prompt hi --max-tokens 1 --temperature 0 --no-calibrate \
    --threads 2 "$@" >/dev/null; } 2>&1; }
check() { # check <label> <pattern> <text>
    if printf '%s' "$3" | grep -q -- "$2"; then
        echo "  [PASS] $1"
    else
        echo "  [FAIL] $1 (wanted /$2/)"
        FAIL=$((FAIL + 1))
    fi
}
absent() { # absent <label> <pattern> <text>
    if printf '%s' "$3" | grep -q -- "$2"; then
        echo "  [FAIL] $1 (found /$2/)"
        FAIL=$((FAIL + 1))
    else
        echo "  [PASS] $1"
    fi
}

out=$(run)
check "default: the model's whole context" \
    "max context: [0-9]* tokens (the model's full context" "$out"
absent "no sizing tier or window in the line" "sizing tier\|Sliding" "$out"
ctx=$(printf '%s' "$out" | sed -n 's/.*max context: \([0-9]*\) tokens.*/\1/p' | head -1)
if [ "${ctx:-0}" -gt 1024 ]; then
    echo "  [PASS] context $ctx is above the old 1024 window"
else
    echo "  [FAIL] context ${ctx:-?} is not above 1024"
    FAIL=$((FAIL + 1))
fi

out=$(run --ctx-size 700)
check "--ctx-size is reported as the limit" "max context: 700 tokens (--ctx-size" "$out"

out=$(run --kv-ram-fraction 0.0001 --ctx-size "$ctx")
check "over-budget request is cut and reported" "limited by the budget" "$out"
check "over-budget request warns" "does not fit the KV budget" "$out"

out=$(run --kv-offload /tmp)
check "disk offload names a disk budget" \
    "on disk in /tmp, max context: [0-9]* tokens.*disk budget" "$out"

echo "=== $FAIL failed ==="
[ "$FAIL" -eq 0 ]
