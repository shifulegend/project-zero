#!/usr/bin/env bash
# e2e_openai_shape.sh — chat completions carry the OpenAI envelope: `created` and `model` on the
# response and on every streamed chunk, and the stream opens with a delta of {"role":"assistant"}.
#
# Usage: tests/e2e_openai_shape.sh <model.gguf>
#    or: tests/e2e_openai_shape.sh --tiny      (tests/make_tiny_native.py's random model)
# Requires ./pz and python3; not part of `make test`.
set -u

BIN="./pz"
PORT="${E2E_PORT:-8099}"
if [ "${1:-}" = "--tiny" ]; then
    DIR=$(mktemp -d)
    python3 tests/make_tiny_native.py "$DIR" >/dev/null || exit 1
    ARGS=(--model "$DIR/model.bin" --tokenizer "$DIR/tokenizer.bin")
else
    ARGS=(--model "${1:?usage: e2e_openai_shape.sh <model.gguf>|--tiny}")
fi
"$BIN" "${ARGS[@]}" --server --port "$PORT" --no-calibrate --threads 2 >/tmp/pz_e2e_shape.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
for _ in $(seq 1 120); do curl -s "localhost:$PORT/health" >/dev/null && break; sleep 1; done

BODY='{"messages":[{"role":"user","content":"hi"}],"max_tokens":3'
curl -s "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "$BODY}" >/tmp/pz_e2e_shape.json
curl -sN "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "$BODY,\"stream\":true}" >/tmp/pz_e2e_shape.sse

python3 - <<'PY'
import json, sys
fails = 0
def check(label, ok):
    global fails
    print(("  [PASS] " if ok else "  [FAIL] ") + label)
    fails += 0 if ok else 1

r = json.load(open('/tmp/pz_e2e_shape.json'))
check('response object is chat.completion', r.get('object') == 'chat.completion')
check('response has an integer created', isinstance(r.get('created'), int) and r['created'] > 0)
check('response has a model string', isinstance(r.get('model'), str) and r['model'] != '')
check('message role is assistant', r['choices'][0]['message']['role'] == 'assistant')

events = [l[6:] for l in open('/tmp/pz_e2e_shape.sse').read().split('\n') if l.startswith('data: ')]
check('stream ends with [DONE]', events[-1] == '[DONE]')
chunks = [json.loads(e) for e in events[:-1]]
check('stream has chunks', len(chunks) >= 3)
first = chunks[0]['choices'][0]['delta']
check('first chunk delta is the assistant role', first.get('role') == 'assistant')
check('every chunk has created and model',
      all(isinstance(c.get('created'), int) and c.get('model') for c in chunks))
check('every chunk shares one id and created', len({(c['id'], c['created']) for c in chunks}) == 1)
check('last chunk has a finish_reason', chunks[-1]['choices'][0]['finish_reason'] is not None)
print('=== %d failed ===' % fails)
sys.exit(1 if fails else 0)
PY
