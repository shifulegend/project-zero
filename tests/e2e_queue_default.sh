#!/usr/bin/env bash
# e2e_queue_default.sh -- a default server (no --queue-size) queues a second chat request that
# arrives while one is generating, so it ends with 200 instead of 429 (issue #149); with
# --queue-size 0 the refusal is a 429 carrying Retry-After and a stable error code.
#
# Usage: tests/e2e_queue_default.sh <model.gguf>
# Requires a real downloaded model; not part of `make test`.
set -u

MODEL="${1:?usage: e2e_queue_default.sh <model.gguf>}"
BIN="./pz"
PORT="${E2E_PORT:-8099}"
n_fail=0
ok() { echo "  [PASS] $1"; }
bad() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
[ -x "$BIN" ] || { echo "FAIL: $BIN missing (run 'make release')" >&2; exit 1; }

LONG='{"model":"m","messages":[{"role":"user","content":"Count slowly from one to ten, one '\
'number per sentence, with a short explanation for each."}],"max_tokens":400,'\
'"temperature":0,"stream":true}'
SHORT='{"model":"m","messages":[{"role":"user","content":"The capital of France is"}],'\
'"max_tokens":8,"temperature":0}'

# run_case <label> <server flags...>: sets CODE_B, HEAD_B, BODY_B for the second request.
run_case() {
    local label="$1"; shift
    local log out
    log=$(mktemp); out=$(mktemp)
    $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-calibrate "$@" \
        > "$log" 2>&1 &
    local pid=$!
    local ready=0
    for _ in $(seq 1 120); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && { ready=1; break; }
        sleep 0.5
    done
    [ "$ready" = 1 ] || { bad "$label: server never became ready"; kill -TERM $pid; return; }
    (curl -s -N -o "$out" -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" -d "$LONG") &
    local a=$!
    for _ in $(seq 1 100); do grep -q 'data:' "$out" 2>/dev/null && break; sleep 0.1; done
    local resp
    resp=$(curl -s -i -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" -d "$SHORT")
    CODE_B=$(printf '%s' "$resp" | head -1 | awk '{print $2}')
    HEAD_B="$resp"
    wait $a
    kill -TERM $pid 2>/dev/null; wait $pid 2>/dev/null
    rm -f "$log" "$out"
}

run_case "default server"
[ "$CODE_B" = "200" ] && ok "default server: the second request waited and got 200" \
    || bad "default server: expected 200, got $CODE_B"

run_case "queue-size 0" --queue-size 0
if [ "$CODE_B" = "429" ]; then ok "--queue-size 0: the second request got 429"; else
    bad "--queue-size 0: expected 429, got $CODE_B"; fi
printf '%s' "$HEAD_B" | grep -qi '^Retry-After: 1' && ok "429 carries Retry-After" \
    || bad "429 lacks Retry-After"
printf '%s' "$HEAD_B" | grep -q '"code":"generation_in_flight"' \
    && printf '%s' "$HEAD_B" | grep -q '"type":"rate_limit_error"' \
    && ok "429 body has type rate_limit_error and code generation_in_flight" \
    || bad "429 body lacks the type or code"

[ "$n_fail" = 0 ] && { echo "=== all passed ==="; exit 0; }
echo "=== $n_fail failed ==="; exit 1
