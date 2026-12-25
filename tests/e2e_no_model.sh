#!/usr/bin/env bash
# e2e_no_model.sh — pz started without --model (issue #153): the server refuses generation with
# no_model_loaded, loads a downloaded catalogue model on POST /v1/models/load and answers; the
# prompt does the same with /use; `pz run <catalogue id>` uses the downloaded file; a run that
# needs a model at once still asks for --model.
#
# Usage: PZ_E2E_MODEL=path/to/SmolLM2-135M-Instruct-Q8_0.gguf tests/e2e_no_model.sh
#   (run `make release` first; needs curl and python3). Not part of `make test`: needs a model.
#   The file is copied into a scratch models folder under the catalogue's name for it, so nothing
#   is downloaded and nothing of the user's is touched.
set -u

PZ="$(realpath "${PZ:-./pz}")"
MODEL="${PZ_E2E_MODEL:-models/SmolLM2-135M-Instruct-Q8_0.gguf}"
PORT="${PZ_PORT:-18533}"
BASE="http://127.0.0.1:$PORT"
FAIL=0
check() { # check <label> <text> <pattern>
    if printf '%s' "$2" | grep -q -- "$3"; then
        echo "  [PASS] $1"
    else
        echo "  [FAIL] $1: no '$3' in: $(printf '%s' "$2" | tail -c 400)"
        FAIL=$((FAIL + 1))
    fi
}

[ -f "$MODEL" ] || { echo "no model at $MODEL (set PZ_E2E_MODEL)"; exit 2; }
SCRATCH=$(mktemp -d)
SERVER=
trap '[ -n "$SERVER" ] && kill "$SERVER" 2>/dev/null; rm -rf "$SCRATCH"' EXIT
unset PZ_MODEL # pz reads PZ_* as settings: it must start with none
export HOME="$SCRATCH/home" XDG_DATA_HOME="$SCRATCH/data" XDG_CONFIG_HOME="$SCRATCH/config"
REPO="$XDG_DATA_HOME/project-zero/models/bartowski/SmolLM2-135M-Instruct-GGUF"
mkdir -p "$HOME" "$REPO"
cp "$MODEL" "$REPO/SmolLM2-135M-Instruct-Q8_0.gguf"

post() { # post <path> <json>: status line and body
    curl -s -i -H 'Content-Type: application/json' -H "Origin: $BASE" -d "$2" "$BASE$1"
}
phase() { curl -s "$BASE/v1/config" | grep -o '"model_state":{[^}]*}'; }
CHAT='{"messages":[{"role":"user","content":"What is the capital of France?"}],'
CHAT+='"max_tokens":16,"temperature":0}'

echo "== server"
"$PZ" --server --port "$PORT" --no-calibrate >"$SCRATCH/server.log" 2>&1 &
SERVER=$!
for _ in $(seq 100); do curl -s "$BASE/health" >/dev/null && break; sleep 0.1; done
check "says no model is loaded" "$(cat "$SCRATCH/server.log")" 'No model loaded'
check "lists no model" "$(curl -s "$BASE/v1/models")" '"data":\[\]'
check "config: none" "$(phase)" '"phase":"none"'
r=$(post /v1/chat/completions "$CHAT")
check "chat is 503" "$r" '503'
check "with a code" "$r" 'no_model_loaded'
check "a model that is not downloaded" "$(post /v1/models/load '{"model":"smollm2-360m"}')" \
    'not_downloaded'
check "no Origin and no key: refused" \
    "$(curl -s -H 'Content-Type: application/json' -d '{"model":"smollm2-135m"}' \
        "$BASE/v1/models/load")" 'Load refused'
check "load is accepted" "$(post /v1/models/load '{"model":"smollm2-135m"}')" '"state":"loading"'
for _ in $(seq 300); do phase | grep -q '"ready"' && break; sleep 0.2; done
check "config: ready, with the file picked" "$(phase)" '"name":"smollm2-135m:Q8_0"'
check "chat answers" "$(post /v1/chat/completions "$CHAT")" 'Paris'
check "asking again is fine" "$(post /v1/models/load '{"model":"smollm2-135m"}')" '"state":"ready"'
check "one model per server" "$(post /v1/models/load '{"model":"smollm2-1.7b"}')" \
    'not_downloaded\|model_already_loaded'
kill -INT "$SERVER" && wait "$SERVER"
check "Ctrl+C ends it cleanly" "exit $?" 'exit 0'
SERVER=

echo "== stop while loading"
"$PZ" --server --port "$PORT" --no-calibrate >"$SCRATCH/server2.log" 2>&1 &
SERVER=$!
for _ in $(seq 100); do curl -s "$BASE/health" >/dev/null && break; sleep 0.1; done
post /v1/models/load '{"model":"smollm2-135m"}' >/dev/null
kill -INT "$SERVER" && wait "$SERVER"
check "exit while a load is running" "exit $?" 'exit 0'
SERVER=

echo "== prompt"
out=$(python3 - "$PZ" <<'PY'
import os, pty, select, sys, time
pid, fd = pty.fork()
if pid == 0:
    flags = ['--no-calibrate', '--temperature', '0', '--max-tokens', '16']
    os.execv(sys.argv[1], [sys.argv[1]] + flags)
out = b''
def prompt():
    global out
    start, end = len(out), time.time() + 120
    while time.time() < end:
        if select.select([fd], [], [], 0.2)[0]:
            try:
                data = os.read(fd, 4096)
            except OSError:
                return
            out += data
            if not data or out[start:].endswith(b'\n> '):
                return
prompt()
for line in ('hello', '/use smollm2-135m', 'What is the capital of France?', '/quit'):
    os.write(fd, line.encode() + b'\n')
    prompt()
os.waitpid(pid, 0)
sys.stdout.write(out.decode(errors='replace'))
PY
)
check "starts with no model" "$out" 'No model loaded ---'
check "text before a model is not sent" "$out" 'No model loaded yet'
check "/use loads it" "$out" 'Interactive REPL'
check "then chats" "$out" 'Par'

echo "== pz run and --model"
check "pz run takes a catalogue id" \
    "$("$PZ" run smollm2-135m --no-calibrate --prompt 'The capital of France is' \
        --max-tokens 8 --temperature 0 2>&1)" 'Paris'
check "a one-shot run still needs a model" \
    "$("$PZ" --prompt hi </dev/null 2>&1)" '\-\-model <path> is required'
check "so does a pipe" "$(echo hi | "$PZ" 2>&1)" '\-\-model <path> is required'

if [ "$FAIL" -ne 0 ]; then
    echo "e2e_no_model: $FAIL check(s) failed"
    exit 1
fi
echo "e2e_no_model: OK"
