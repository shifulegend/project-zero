#!/usr/bin/env bash
# e2e_json_schema.sh — response_format {"type":"json_schema"}: the output of a model that knows
# nothing (tests/make_tiny_native.py's random weights) still validates against the schema, on
# /v1/chat/completions (streaming and not) and /v1/completions; unsupported keywords are 400s
# naming the keyword.
#
# Usage: tests/e2e_json_schema.sh <model.gguf>
#    or: tests/e2e_json_schema.sh --tiny
# Requires ./pz; not part of `make test`.
set -u

BIN="./pz"
PORT="${E2E_PORT:-8101}"
FAIL=0
N=0
if [ "${1:-}" = "--tiny" ]; then
    DIR=$(mktemp -d)
    python3 tests/make_tiny_native.py "$DIR" >/dev/null || exit 1
    ARGS=(--model "$DIR/model.bin" --tokenizer "$DIR/tokenizer.bin")
else
    ARGS=(--model "${1:?usage: e2e_json_schema.sh <model.gguf>|--tiny}")
fi
LOG=$(mktemp)
"$BIN" "${ARGS[@]}" --server --port "$PORT" --no-calibrate --threads 2 >"$LOG" 2>&1 &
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

# validate <schema> <document>: prints ok or the first violation (the subset of the schema
# language the server documents, checked independently of the server's own grammar).
validate() {
    python3 - "$1" "$2" <<'PY'
import json, sys

def check(schema, v, path):
    if "const" in schema:
        schema = {"enum": [schema["const"]]}
    if "enum" in schema:
        if v not in schema["enum"] or isinstance(v, bool) != any(
                isinstance(e, bool) and e == v for e in schema["enum"]) and v in (0, 1):
            return path + ": not in enum"
        return None
    t = schema.get("type")
    types = t if isinstance(t, list) else [t]
    def is_type(name):
        return {"string": isinstance(v, str), "boolean": isinstance(v, bool),
                "null": v is None, "object": isinstance(v, dict), "array": isinstance(v, list),
                "integer": isinstance(v, int) and not isinstance(v, bool),
                "number": isinstance(v, (int, float)) and not isinstance(v, bool)}[name]
    if not any(is_type(x) for x in types):
        return path + ": wrong type"
    if isinstance(v, dict):
        props = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in v:
                return path + ": missing " + name
        for k, val in v.items():
            if k not in props:
                if schema.get("additionalProperties", True) is False:
                    return path + ": extra property " + k
                continue
            err = check(props[k], val, path + "." + k)
            if err:
                return err
    if isinstance(v, list):
        for i, item in enumerate(v):
            err = check(schema["items"], item, path + "[%d]" % i)
            if err:
                return err
    return None

try:
    err = check(json.loads(sys.argv[1]), json.loads(sys.argv[2]), "$")
except ValueError as e:
    err = "not JSON: %s" % e
print(err or "ok")
PY
}

# field <json> <python expression over d>: one value from a JSON response.
field() { python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(eval(sys.argv[2]))' "$1" "$2" 2>/dev/null; }

chat() { # chat <schema> <seed> [extra members]  -> response body
    curl -s "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d \
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":800,\"seed\":$2,\"temperature\":1.0,\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"t\",\"strict\":true,\"schema\":$1}}${3:-}}"
}

SCHEMAS=(
'{"type":"object","properties":{"color":{"enum":["red","green","blue"]},"n":{"type":"integer"},"ok":{"type":"boolean"}},"required":["color","n","ok"],"additionalProperties":false}'
'{"type":"object","properties":{"id":{"type":"integer"},"tags":{"type":"array","items":{"enum":["a","b","c"]}},"note":{"type":["boolean","null"]}},"required":["id","tags"]}'
'{"type":"array","items":{"type":"object","properties":{"x":{"type":"number"},"kind":{"const":"pt"}},"required":["x","kind"],"additionalProperties":false}}'
'{"type":"object","properties":{"outer":{"type":"object","properties":{"inner":{"type":"array","items":{"type":"integer"}}},"required":["inner"],"additionalProperties":false}},"required":["outer"],"additionalProperties":false}'
)

echo "=== chat: every finished output validates ==="
done_n=0
total=0
violations=0
for s in "${SCHEMAS[@]}"; do
    for seed in 1 2 3 4 5 6; do
        total=$((total + 1))
        body=$(chat "$s" "$seed")
        [ "$(field "$body" "d['choices'][0]['finish_reason']")" = "stop" ] || continue
        done_n=$((done_n + 1))
        verdict=$(validate "$s" "$(field "$body" "d['choices'][0]['message']['content']")")
        [ "$verdict" = "ok" ] || { violations=$((violations + 1)); echo "  [FAIL] seed $seed: $verdict"; }
    done
done
check "enough runs finished to mean something ($done_n of $total)" 1 "$([ "$done_n" -ge $((total / 3)) ] && echo 1 || echo 0)"
check "no finished run failed validation" 0 "$violations"

echo "=== negative control: without a schema the same model's output does not validate ==="
bad=0
for seed in 1 2 3; do
    body=$(curl -s "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d \
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":60,\"seed\":$seed,\"temperature\":1.0}")
    verdict=$(validate "${SCHEMAS[0]}" "$(field "$body" "d['choices'][0]['message']['content']")")
    [ "$verdict" = "ok" ] || bad=$((bad + 1))
done
check "unconstrained output fails the check" 3 "$bad"

echo "=== streaming equals non-streaming ==="
s="${SCHEMAS[0]}"
small='{"type":"object","properties":{"color":{"enum":["red","green","blue"]},"ok":{"type":"boolean"}},"required":["color","ok"],"additionalProperties":false}'
plain=$(field "$(chat "$s" 7)" "d['choices'][0]['message']['content']")
streamed=$(chat "$s" 7 ',"stream":true' | python3 -c '
import json, sys
out = ""
for line in sys.stdin:
    if line.startswith("data: ") and "[DONE]" not in line:
        out += json.loads(line[6:])["choices"][0]["delta"].get("content", "")
print(out)')
check "same text" "$plain" "$streamed"

echo "=== /v1/completions ==="
body=$(curl -s "localhost:$PORT/v1/completions" -H 'Content-Type: application/json' -d \
    "{\"prompt\":\"x\",\"max_tokens\":400,\"seed\":3,\"temperature\":1.0,\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"schema\":$small}}}")
if [ "$(field "$body" "d['choices'][0]['finish_reason']")" = "stop" ]; then
    check "completion validates" ok "$(validate "$small" "$(field "$body" "d['choices'][0]['text']")")"
else
    check "completion finished" stop "$(field "$body" "d['choices'][0]['finish_reason']")"
fi

echo "=== unsupported schemas are 400s naming the keyword ==="
refuse() { # refuse <label> <schema> <word>
    out=$(curl -s -w '|%{http_code}' "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d \
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4,\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"schema\":$2}}}")
    check "$1 status" 400 "${out##*|}"
    check "$1 named" 1 "$(printf '%s' "$out" | grep -c "$3")"
}
refuse pattern '{"type":"string","pattern":"^a"}' 'keyword'
refuse anyOf '{"anyOf":[{"type":"string"}]}' 'anyOf'
refuse minimum '{"type":"object","properties":{"n":{"type":"integer","minimum":1}},"required":["n"]}' 'minimum'
refuse additional '{"type":"object","additionalProperties":{"type":"string"}}' 'additionalProperties'
out=$(curl -s -w '|%{http_code}' "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d \
    '{"messages":[{"role":"user","content":"hi"}],"stream":true,"response_format":{"type":"json_schema"}}')
check "no schema while streaming" 400 "${out##*|}"

echo "=== json_object and text still work ==="
for t in json_object text; do
    out=$(curl -s -w '|%{http_code}' "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d \
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4,\"response_format\":{\"type\":\"$t\"}}")
    check "$t" 200 "${out##*|}"
done

echo "=== $((N - FAIL)) passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
