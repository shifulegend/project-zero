#!/usr/bin/env bash
# e2e_chat_template_error.sh — a request's own chat_template that renders nothing (bad Jinja) is
# answered 400 invalid_request_error, streaming or not, instead of generating from an empty prompt;
# a working template still generates.
#
# Usage: tests/e2e_chat_template_error.sh <model.gguf>
#    or: tests/e2e_chat_template_error.sh --tiny   (tests/make_tiny_native.py's random model)
# Requires ./pz; not part of `make test`.
set -u

BIN="./pz"
PORT="${E2E_PORT:-8098}"
FAIL=0
N=0
if [ "${1:-}" = "--tiny" ]; then
    DIR=$(mktemp -d)
    python3 tests/make_tiny_native.py "$DIR" >/dev/null || exit 1
    ARGS=(--model "$DIR/model.bin" --tokenizer "$DIR/tokenizer.bin")
else
    ARGS=(--model "${1:?usage: e2e_chat_template_error.sh <model.gguf>|--tiny}")
fi
"$BIN" "${ARGS[@]}" --server --port "$PORT" --no-calibrate --threads 2 >/tmp/pz_e2e_tmpl.log 2>&1 &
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
chat() { # chat <template> [extra json]
    curl -s -w '|%{http_code}' "localhost:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4,$2
\"chat_template\":\"$1\"}"
}

echo "=== request chat_template errors ==="
out=$(chat '{% invalid_syntax' '')
check "bad template status" 400 "${out##*|}"
check "bad template type" 1 "$(printf '%s' "$out" | grep -c '"type":"invalid_request_error"')"
out=$(chat '{% invalid_syntax' '"stream":true,')
check "bad template, streaming" 400 "${out##*|}"
out=$(chat '{{ messages[0].content }}' '')
check "good template status" 200 "${out##*|}"
check "good template has a prompt" 0 "$(printf '%s' "$out" | grep -c '"prompt_tokens":0,')"

echo "=== $((N - FAIL)) passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
