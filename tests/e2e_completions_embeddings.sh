#!/usr/bin/env bash
# e2e_completions_embeddings.sh -- POST /v1/completions and POST /v1/embeddings: the OpenAI
# envelope (text_completion object, cmpl- id, embedding list), streaming that matches the
# non-streaming text, the error envelope and refusals shared with /v1/chat/completions
# (unsupported parameters, missing prompt), the API key and CORS on both routes, base64 vectors,
# and that an embedding request leaves the chat KV cache and the next completion intact.
#
# Usage: tests/e2e_completions_embeddings.sh <model.gguf>
#    or: tests/e2e_completions_embeddings.sh --tiny     (tests/make_tiny_native.py's random model)
# Requires ./pz and python3; not part of `make test`.
set -u

BIN="./pz"
PORT="${E2E_PORT:-8101}"
KEY="s3cret-key"
TMP=$(mktemp -d)
if [ "${1:-}" = "--tiny" ]; then
    python3 tests/make_tiny_native.py "$TMP" >/dev/null || exit 1
    ARGS=(--model "$TMP/model.bin" --tokenizer "$TMP/tokenizer.bin")
else
    ARGS=(--model "${1:?usage: e2e_completions_embeddings.sh <model.gguf>|--tiny}")
fi
"$BIN" "${ARGS[@]}" --server --port "$PORT" --api-key "$KEY" --cors \
    --cors-origin http://ok.example --no-calibrate --threads 2 >"$TMP/server.log" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; rm -rf "$TMP"' EXIT
for _ in $(seq 1 120); do curl -s "localhost:$PORT/health" >/dev/null && break; sleep 1; done

post() { # post <path> <json> [extra curl args]: writes body to $TMP/out, prints the status
    local path=$1 body=$2
    shift 2
    curl -s -o "$TMP/out" -w '%{http_code}' "localhost:$PORT$path" \
        -H 'Content-Type: application/json' -H "Authorization: Bearer $KEY" "$@" -d "$body"
}

FAIL=0
check() { # check <label> <wanted> <got>
    if [ "$2" = "$3" ]; then
        echo "  [PASS] $1: $3"
    else
        echo "  [FAIL] $1: wanted $2, got $3"
        FAIL=$((FAIL + 1))
    fi
}
plain_text() {
    python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["choices"][0]["text"])' \
        "$TMP/plain.json"
}
jget() { python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' \
    "$TMP/out" "$1" 2>/dev/null || echo "(error)"; }

echo "== completions =="
BODY='"prompt":"Once upon a time","max_tokens":6,"temperature":0,"seed":7'
check "200" 200 "$(post /v1/completions "{$BODY}")"
cp "$TMP/out" "$TMP/plain.json"
check "object" text_completion "$(jget "d['object']")"
check "id prefix" cmpl- "$(jget "d['id'][:5]")"
check "created is an int" True "$(jget "isinstance(d['created'], int) and d['created'] > 0")"
check "model is a string" True "$(jget "isinstance(d['model'], str) and d['model'] != ''")"
check "choice shape" True \
    "$(jget "set(d['choices'][0]) == {'text','index','logprobs','finish_reason'}")"
check "finish_reason length" length "$(jget "d['choices'][0]['finish_reason']")"
check "usage adds up" True \
    "$(jget "d['usage']['total_tokens'] == \\
        d['usage']['prompt_tokens'] + d['usage']['completion_tokens']")"
check "same request, same text" 200 "$(post /v1/completions "{$BODY}")"
check "deterministic text" \
    "$(plain_text)" "$(jget "d['choices'][0]['text']")"
check "prompt as a one-element array" 200 \
    "$(post /v1/completions '{"prompt":["Once upon a time"],"max_tokens":2}')"

echo "== completions streaming =="
curl -sN "localhost:$PORT/v1/completions" -H 'Content-Type: application/json' \
    -H "Authorization: Bearer $KEY" -d "{$BODY,\"stream\":true}" >"$TMP/stream.sse"
python3 - "$TMP/stream.sse" "$TMP/plain.json" <<'PY' || FAIL=$((FAIL + 1))
import json, sys
fails = 0
def check(label, ok):
    global fails
    print(("  [PASS] " if ok else "  [FAIL] ") + label)
    fails += 0 if ok else 1
events = [l[6:] for l in open(sys.argv[1]).read().split('\n') if l.startswith('data: ')]
check('stream ends with [DONE]', events[-1] == '[DONE]')
chunks = [json.loads(e) for e in events[:-1]]
check('every chunk is a text_completion', all(c['object'] == 'text_completion' for c in chunks))
check('one id and created across chunks', len({(c['id'], c['created']) for c in chunks}) == 1)
check('ids are cmpl-', chunks[0]['id'].startswith('cmpl-'))
check('no role chunk', all('delta' not in c['choices'][0] for c in chunks))
check('last chunk has the finish_reason', chunks[-1]['choices'][0]['finish_reason'] == 'length')
check('last chunk has usage', chunks[-1]['usage']['completion_tokens'] > 0)
text = ''.join(c['choices'][0]['text'] for c in chunks)
check('streamed text equals the non-streamed text',
      text == json.load(open(sys.argv[2]))['choices'][0]['text'])
sys.exit(1 if fails else 0)
PY

echo "== completions refusals =="
check "no prompt" 400 "$(post /v1/completions '{"max_tokens":2}')"
check "error type" invalid_request_error "$(jget "d['error']['type']")"
check "empty prompt" 400 "$(post /v1/completions '{"prompt":""}')"
check "token-id prompt" 400 "$(post /v1/completions '{"prompt":[1,2,3]}')"
check "several prompts" 400 "$(post /v1/completions '{"prompt":["a","b"]}')"
check "echo" 400 "$(post /v1/completions '{"prompt":"a","echo":true}')"
check "the error names the parameter" True "$(jget "'echo' in d['error']['message']")"
check "suffix" 400 "$(post /v1/completions '{"prompt":"a","suffix":"z"}')"
check "logprobs" 400 "$(post /v1/completions '{"prompt":"a","logprobs":3}')"
check "n above 1" 400 "$(post /v1/completions '{"prompt":"a","n":2}')"
check "malformed JSON" 400 "$(post /v1/completions '{"prompt":')"

echo "== embeddings =="
check "200" 200 "$(post /v1/embeddings '{"input":["hello world","goodbye"],"model":"x"}')"
check "object" list "$(jget "d['object']")"
check "two items, indexed" "[0, 1]" "$(jget "[e['index'] for e in d['data']]")"
check "item object" embedding "$(jget "d['data'][0]['object']")"
check "vector is model-sized" True \
    "$(jget "len(d['data'][0]['embedding']) == len(d['data'][1]['embedding']) > 1")"
check "unit length" True "$(jget "abs(sum(x*x for x in d['data'][0]['embedding']) - 1) < 1e-3")"
check "inputs differ" True "$(jget "d['data'][0]['embedding'] != d['data'][1]['embedding']")"
check "usage" True \
    "$(jget "d['usage']['prompt_tokens'] > 0 and \\
        d['usage']['total_tokens'] == d['usage']['prompt_tokens']")"
cp "$TMP/out" "$TMP/emb1.json"
check "string input" 200 "$(post /v1/embeddings '{"input":"hello world"}')"
check "same text, same vector" True "$(python3 -c '
import json
a=json.load(open("'"$TMP"'/emb1.json"))["data"][0]["embedding"]
b=json.load(open("'"$TMP"'/out"))["data"][0]["embedding"]
print(max(abs(x-y) for x,y in zip(a,b)) < 1e-5)')"
check "base64" 200 "$(post /v1/embeddings '{"input":"hello world","encoding_format":"base64"}')"
check "base64 decodes to the float vector" True "$(python3 -c '
import base64, json, struct
a=json.load(open("'"$TMP"'/emb1.json"))["data"][0]["embedding"]
b=json.load(open("'"$TMP"'/out"))["data"][0]["embedding"]
raw=base64.b64decode(b) if isinstance(b,str) else b""
v=struct.unpack("<%df" % (len(raw)//4), raw)
print(len(v)==len(a) and max(abs(x-y) for x,y in zip(a,v)) < 1e-5)')"
check "embedding leaves completions intact" 200 "$(post /v1/completions "{$BODY}")"
check "same text after an embedding" \
    "$(plain_text)" "$(jget "d['choices'][0]['text']")"

echo "== embeddings refusals =="
check "no input" 400 "$(post /v1/embeddings '{"model":"x"}')"
check "empty input" 400 "$(post /v1/embeddings '{"input":""}')"
check "number input" 400 "$(post /v1/embeddings '{"input":5}')"
check "token arrays" 400 "$(post /v1/embeddings '{"input":[[1,2]]}')"
check "dimensions" 400 "$(post /v1/embeddings '{"input":"a","dimensions":4}')"
check "encoding_format" 400 "$(post /v1/embeddings '{"input":"a","encoding_format":"hex"}')"
LONG=$(python3 -c 'print("word " * 3000)')
check "input over the window" 400 "$(post /v1/embeddings "{\"input\":\"$LONG\"}")"
check "malformed JSON" 400 "$(post /v1/embeddings '{"input":')"

echo "== auth and CORS on both routes =="
for r in /v1/completions /v1/embeddings; do
    check "$r without a key" 401 "$(curl -s -o /dev/null -w '%{http_code}' "localhost:$PORT$r" \
        -H 'Content-Type: application/json' -d '{"prompt":"a","input":"a"}')"
    H=$(curl -s -D - -o /dev/null "localhost:$PORT$r" -H 'Content-Type: application/json' \
        -H "Authorization: Bearer $KEY" -H 'Origin: http://ok.example' \
        -d '{"prompt":"a","input":"a","max_tokens":1}' | tr -d '\r')
    check "$r allowed origin echoed" http://ok.example \
        "$(echo "$H" | sed -n 's/^[Aa]ccess-[Cc]ontrol-[Aa]llow-[Oo]rigin: //p')"
    check "$r cross-site POST refused" 403 "$(curl -s -o /dev/null -w '%{http_code}' \
        "localhost:$PORT$r" -H 'Content-Type: application/json' -H "Authorization: Bearer $KEY" \
        -H 'Origin: http://evil.example' -d '{"prompt":"a","input":"a"}')"
done

echo "== openapi lists both =="
check "openapi" True "$(curl -s -H "Authorization: Bearer $KEY" "localhost:$PORT/openapi.json" |
    python3 -c 'import json,sys; p=json.load(sys.stdin)["paths"]
print("/v1/completions" in p and "/v1/embeddings" in p)')"

echo "=== $FAIL failed ==="
exit $((FAIL > 0))
