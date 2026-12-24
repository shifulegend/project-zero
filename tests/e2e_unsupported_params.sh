#!/usr/bin/env bash
# e2e_unsupported_params.sh — OpenAI parameters the server cannot honour (tools, n > 1, logprobs,
# ...) are answered 400 invalid_request_error naming the parameter, streaming or not, instead of
# an ordinary reply that ignores them; switched-off values still work.
#
# Usage: tests/e2e_unsupported_params.sh <model.gguf>
#    or: tests/e2e_unsupported_params.sh --tiny    (tests/make_tiny_native.py's random model)
# Requires ./pz; not part of `make test`.
set -u

BIN="./pz"
PORT="${E2E_PORT:-8100}"
FAIL=0
N=0
if [ "${1:-}" = "--tiny" ]; then
    DIR=$(mktemp -d)
    python3 tests/make_tiny_native.py "$DIR" >/dev/null || exit 1
    ARGS=(--model "$DIR/model.bin" --tokenizer "$DIR/tokenizer.bin")
else
    ARGS=(--model "${1:?usage: e2e_unsupported_params.sh <model.gguf>|--tiny}")
fi
"$BIN" "${ARGS[@]}" --server --port "$PORT" --no-calibrate --threads 2 >/tmp/pz_e2e_unsup.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
for _ in $(seq 1 120); do curl -s "localhost:$PORT/health" >/dev/null && break; sleep 1; done

check() { # check <label> <wanted> <got>
    N=$((N + 1))
    if [ "$2" = "$3" ]; then
        echo "  [PASS] $1: $3"
    else
        echo "  [FAIL] $1: wanted $2, got $3"
        FAIL=$((FAIL + 1))
    fi
}
chat() { # chat <extra json members, leading comma>  -> "<body>|<status>"
    curl -s -w '|%{http_code}' "localhost:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":2$1}"
}
status() { printf '%s' "${1##*|}"; }

echo "=== unsupported parameters are refused ==="
for p in '"tools":[{"type":"function","function":{"name":"f"}}]|tools' '"n":2|n > 1' \
    '"logprobs":true|logprobs' '"top_logprobs":3|top_logprobs' \
    '"tool_choice":"required"|tool_choice'; do
    out=$(chat ",${p%%|*}")
    check "${p##*|} status" 400 "$(status "$out")"
    check "${p##*|} named" 1 "$(printf '%s' "$out" | grep -c "Unsupported parameter: '${p##*|}'")"
    check "${p##*|} type" 1 "$(printf '%s' "$out" | grep -c '"type":"invalid_request_error"')"
done
out=$(chat ',"n":2,"stream":true')
check "n > 1 while streaming" 400 "$(status "$out")"

echo "=== switched-off values still work ==="
out=$(chat ',"tools":[],"n":1,"logprobs":false,"tool_choice":"none"')
check "empty tools, n=1, logprobs false" 200 "$(status "$out")"

echo "=== $((N - FAIL)) passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
