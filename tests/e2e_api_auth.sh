#!/usr/bin/env bash
# e2e_api_auth.sh — with --api-key the web UI shell and /docs load without a key (a browser cannot
# send one on navigation) while /v1/*, /metrics and /openapi.json need the bearer token; every error
# carries the OpenAI error type for its status (401 authentication_error with WWW-Authenticate,
# 404 not_found_error, 400 invalid_request_error); with a CORS allowlist every answer, refused or
# not, carries Vary: Origin.
#
# Usage: tests/e2e_api_auth.sh <model.gguf>
#    or: tests/e2e_api_auth.sh --tiny     (writes tests/make_tiny_native.py's random model)
# Requires ./pz; not part of `make test`.
set -u

BIN="./pz"
PORT="${E2E_PORT:-8097}"
KEY="s3cret-key"
FAIL=0
ARGS=()
if [ "${1:-}" = "--tiny" ]; then
    DIR=$(mktemp -d)
    python3 tests/make_tiny_native.py "$DIR" >/dev/null || exit 1
    ARGS=(--model "$DIR/model.bin" --tokenizer "$DIR/tokenizer.bin")
else
    ARGS=(--model "${1:?usage: e2e_api_auth.sh <model.gguf>|--tiny}")
fi

"$BIN" "${ARGS[@]}" --server --port "$PORT" --api-key "$KEY" --cors \
    --cors-origin http://ok.example --no-calibrate --threads 2 >/tmp/pz_e2e_auth.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
for _ in $(seq 1 120); do curl -s "localhost:$PORT/health" >/dev/null && break; sleep 1; done

N=0
check() { # check <label> <wanted> <got>
    N=$((N + 1))
    if [ "$2" = "$3" ]; then
        echo "  [PASS] $1: $3"
    else
        echo "  [FAIL] $1: wanted $2, got $3"
        FAIL=$((FAIL + 1))
    fi
}
code() { curl -s -o /dev/null -w '%{http_code}' "$@"; }
U="localhost:$PORT"
AUTH=(-H "Authorization: Bearer $KEY")

echo "=== public shell, protected API ==="
check "GET / without a key" 200 "$(code "$U/")"
check "GET /docs without a key" 200 "$(code "$U/docs")"
check "GET /health without a key" 200 "$(code "$U/health")"
check "GET /v1/models without a key" 401 "$(code "$U/v1/models")"
check "GET /v1/models with a wrong key" 401 \
    "$(code -H 'Authorization: Bearer nope' "$U/v1/models")"
check "GET /v1/models with the key" 200 "$(code "${AUTH[@]}" "$U/v1/models")"
check "GET /metrics without a key" 401 "$(code "$U/metrics")"
check "GET /openapi.json without a key" 401 "$(code "$U/openapi.json")"
check "POST chat without a key" 401 \
    "$(code -X POST -H 'Content-Type: application/json' -d '{}' "$U/v1/chat/completions")"

echo "=== error envelope ==="
hdrs=$(curl -s -D - -o /tmp/pz_e2e_auth.body "$U/v1/models")
check "401 has WWW-Authenticate: Bearer" 1 \
    "$(printf '%s' "$hdrs" | grep -ci '^www-authenticate: bearer')"
etype() { sed -n 's/.*"type":"\([a-z_]*\)".*/\1/p' /tmp/pz_e2e_auth.body; }
check "401 type" authentication_error "$(etype)"
curl -s "${AUTH[@]}" -o /tmp/pz_e2e_auth.body "$U/v1/nope"
check "404 type" not_found_error "$(etype)"
curl -s "${AUTH[@]}" -X POST -H 'Content-Type: application/json' -d 'not json' \
    -o /tmp/pz_e2e_auth.body "$U/v1/chat/completions"
check "400 type" invalid_request_error "$(etype)"

echo "=== CORS allowlist: every answer varies on Origin ==="
hdrs() { curl -s -D - -o /dev/null "$@" | tr -d '\r'; }
ok_h=$(hdrs -H "Origin: http://ok.example" "$U/health")
bad_h=$(hdrs -H "Origin: http://evil.example" "$U/health")
none_h=$(hdrs "$U/health")
has() { printf '%s' "$1" | grep -ci "$2"; }
check "allowed origin: Allow-Origin echoed" 1 \
    "$(has "$ok_h" '^access-control-allow-origin: http://ok.example')"
check "allowed origin: Vary: Origin" 1 "$(has "$ok_h" '^vary: origin')"
check "refused origin: no Allow-Origin" 0 "$(has "$bad_h" '^access-control-allow-origin')"
check "refused origin: Vary: Origin" 1 "$(has "$bad_h" '^vary: origin')"
check "no Origin: Vary: Origin" 1 "$(has "$none_h" '^vary: origin')"

echo "=== $((N - FAIL)) passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
