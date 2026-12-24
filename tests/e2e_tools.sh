#!/usr/bin/env bash
# e2e_tools.sh — OpenAI "tools" / "tool_choice" on /v1/chat/completions. A model that knows nothing
# (tests/make_tiny_native.py's random weights) is forced to call a tool by tool_choice, so the call
# in the reply is checked: finish_reason "tool_calls", the function name, and arguments that
# validate against the function's parameters. Streaming carries the same call as deltas; auto mode
# answers with text; tool turns in the history, tool_choice "none" and the 400s are checked too,
# on the text layout (no chat template) and on a chat template that renders `tools` itself.
#
# Usage: tests/e2e_tools.sh <model.gguf>
#    or: tests/e2e_tools.sh --tiny     (writes the random model with a 2048-token context)
# Requires ./pz; not part of `make test`.
set -u

BIN="./pz"
PORT="${E2E_PORT:-8102}"
FAIL=0
N=0
if [ "${1:-}" = "--tiny" ]; then
    DIR=$(mktemp -d)
    python3 tests/make_tiny_native.py "$DIR" 2048 >/dev/null || exit 1
    ARGS=(--model "$DIR/model.bin" --tokenizer "$DIR/tokenizer.bin")
else
    ARGS=(--model "${1:?usage: e2e_tools.sh <model.gguf>|--tiny}")
fi
SRV=""
LOG=$(mktemp)
trap '[ -n "$SRV" ] && kill $SRV 2>/dev/null' EXIT

start() { # start [extra server flags]: (re)starts the server
    [ -n "$SRV" ] && kill $SRV 2>/dev/null && wait $SRV 2>/dev/null
    "$BIN" "${ARGS[@]}" --server --port "$PORT" --no-calibrate --threads 2 "$@" >"$LOG" 2>&1 &
    SRV=$!
    for _ in $(seq 1 120); do curl -s "localhost:$PORT/health" >/dev/null && break; sleep 1; done
}

check() { # check <label> <wanted> <got>
    N=$((N + 1))
    if [ "$2" = "$3" ]; then
        echo "  [PASS] $1: $3"
    else
        echo "  [FAIL] $1: wanted $2, got $3"
        FAIL=$((FAIL + 1))
    fi
}
post() { # post <path> <json>  -> "<body>|<status>"
    curl -s -w '|%{http_code}' "localhost:$PORT$1" -H 'Content-Type: application/json' -d "$2"
}
body() { printf '%s' "${1%|*}"; }
status() { printf '%s' "${1##*|}"; }

# Small enum-only parameters keep the random model's calls short and finite.
WEATHER='{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"enum":["Paris","Oslo","Rome"]},"unit":{"enum":["c","f"]},"days":{"type":"integer","enum":[1,2,3]}},"required":["city","unit"]}}}'
TIME='{"type":"function","function":{"name":"get_time"}}'
MSG='[{"role":"user","content":"What is the weather in Paris?"}]'

# call_check <response-json> <function name>: prints ok or the first problem with the reply.
call_check() {
    python3 - "$1" "$2" <<'PY'
import json, sys
r = json.loads(sys.argv[1]); want = sys.argv[2]
c = r["choices"][0]
m = c["message"]
if c["finish_reason"] != "tool_calls": print("finish_reason " + c["finish_reason"]); sys.exit()
if m.get("content") is not None: print("content is not null"); sys.exit()
calls = m["tool_calls"]
if len(calls) != 1: print("calls: %d" % len(calls)); sys.exit()
t = calls[0]
if t["type"] != "function" or not t["id"].startswith("call_"): print("bad id/type"); sys.exit()
if t["function"]["name"] != want: print("name " + t["function"]["name"]); sys.exit()
a = json.loads(t["function"]["arguments"])
if want == "get_weather":
    if set(a) - {"city", "unit", "days"} or "city" not in a or "unit" not in a:
        print("argument names " + str(sorted(a))); sys.exit()
    if a["city"] not in ("Paris", "Oslo", "Rome") or a["unit"] not in ("c", "f"): print("values"); sys.exit()
    if "days" in a and a["days"] not in (1, 2, 3): print("days"); sys.exit()
elif a != {}: print("get_time takes no arguments"); sys.exit()
print("ok")
PY
}

# stream_check <SSE text> <function name>: the deltas reassemble into the same kind of call.
stream_check() {
    SSE="$1" python3 - "$2" <<'PY'
import json, os, sys
want = sys.argv[1]
text = os.environ["SSE"]
events = [json.loads(l[6:]) for l in text.splitlines() if l.startswith("data: {")]
if not text.rstrip().endswith("data: [DONE]"): print("no [DONE]"); sys.exit()
name = args = cid = ""; finish = None
for e in events:
    ch = e["choices"][0]
    for tc in ch["delta"].get("tool_calls", []):
        if "id" in tc: cid = tc["id"]; name = tc["function"]["name"]
        args += tc["function"].get("arguments", "")
    finish = ch["finish_reason"] or finish
if finish != "tool_calls": print("finish " + str(finish)); sys.exit()
if name != want or not cid.startswith("call_"): print("name/id " + name + " " + cid); sys.exit()
try: json.loads(args)
except Exception: print("arguments are not JSON: " + args); sys.exit()
print("ok")
PY
}

run_suite() { # run_suite <label>
    echo "=== $1: forced calls validate ==="
    bad=0
    for seed in 1 2 3 4 5 6; do
        out=$(post /v1/chat/completions "{\"messages\":$MSG,\"tools\":[$WEATHER],\"tool_choice\":\"required\",\"max_tokens\":400,\"seed\":$seed,\"temperature\":1.5}")
        res=$(call_check "$(body "$out")" get_weather 2>&1)
        [ "$res" = ok ] || { bad=$((bad + 1)); echo "    seed $seed: $res"; }
    done
    check "6 forced runs, invalid replies" 0 "$bad"
    out=$(post /v1/chat/completions "{\"messages\":$MSG,\"tools\":[$WEATHER,$TIME],\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_time\"}},\"max_tokens\":100,\"seed\":2}")
    check "named choice among two" ok "$(call_check "$(body "$out")" get_time 2>&1)"

    echo "=== $1: streaming ==="
    sse=$(curl -sN "localhost:$PORT/v1/chat/completions" -d "{\"stream\":true,\"messages\":$MSG,\"tools\":[$WEATHER],\"tool_choice\":\"required\",\"max_tokens\":400,\"seed\":3}")
    check "streamed call" ok "$(stream_check "$sse" get_weather 2>&1)"
    check "role chunk first" 1 "$(printf '%s' "$sse" | head -n 1 | grep -c '"role":"assistant"')"

    echo "=== $1: auto and none ==="
    out=$(post /v1/chat/completions "{\"messages\":$MSG,\"tools\":[$WEATHER],\"max_tokens\":8,\"seed\":1}")
    with=$(printf '%s' "$(body "$out")" | python3 -c 'import json,sys; r=json.load(sys.stdin); print(r["usage"]["prompt_tokens"], "tool_calls" in r["choices"][0]["message"], r["choices"][0]["finish_reason"])')
    check "auto: status" 200 "$(status "$out")"
    check "auto: gibberish is text, not a call" "False" "$(echo "$with" | cut -d' ' -f2)"
    sse=$(curl -sN "localhost:$PORT/v1/chat/completions" -d "{\"stream\":true,\"messages\":$MSG,\"tools\":[$WEATHER],\"max_tokens\":8,\"seed\":1}")
    check "auto: streamed text ends [DONE]" 1 "$(printf '%s' "$sse" | grep -c 'data: \[DONE\]')"
    check "auto: streamed text has content" 1 "$(printf '%s' "$sse" | grep -c '"delta":{"content":"')"
    out=$(post /v1/chat/completions "{\"messages\":$MSG,\"tools\":[$WEATHER],\"tool_choice\":\"none\",\"max_tokens\":8,\"seed\":1}")
    none=$(printf '%s' "$(body "$out")" | python3 -c 'import json,sys; print(json.load(sys.stdin)["usage"]["prompt_tokens"])')
    out=$(post /v1/chat/completions "{\"messages\":$MSG,\"max_tokens\":8,\"seed\":1}")
    plain=$(printf '%s' "$(body "$out")" | python3 -c 'import json,sys; print(json.load(sys.stdin)["usage"]["prompt_tokens"])')
    check "tool_choice none shows the model no tools" "$plain" "$none"
    check "auto shows the tools (longer prompt)" 1 "$([ "$(echo "$with" | cut -d' ' -f1)" -gt "$plain" ] && echo 1 || echo 0)"

    echo "=== $1: tool turns in the history ==="
    hist='[{"role":"user","content":"Weather in Paris?"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"unit\":\"c\"}"}}]},{"role":"tool","tool_call_id":"call_1","content":"18C and sunny"}]'
    out=$(post /v1/chat/completions "{\"messages\":$hist,\"tools\":[$WEATHER],\"max_tokens\":8,\"seed\":1}")
    check "history with a tool result" 200 "$(status "$out")"
    out=$(post /v1/chat/completions "{\"messages\":$hist,\"max_tokens\":8,\"seed\":1}")
    check "history without tools offered" 200 "$(status "$out")"
    out=$(post /v1/chat/completions "{\"messages\":$hist,\"tools\":[$WEATHER],\"tool_choice\":\"required\",\"max_tokens\":400,\"seed\":4}")
    check "a forced call after a tool result" ok "$(call_check "$(body "$out")" get_weather 2>&1)"
}

echo "=== 400s ==="
start
refuse() { # refuse <label> <extra members> <text the message must contain> [path]
    out=$(post "${4:-/v1/chat/completions}" "{\"messages\":$MSG$2}")
    check "$1: status" 400 "$(status "$out")"
    check "$1: names it" 1 "$(body "$out" | grep -c -F "$3")"
}
refuse "required with two tools" ",\"tools\":[$WEATHER,$TIME],\"tool_choice\":\"required\"" "exactly one tool"
refuse "unknown function" ",\"tools\":[$WEATHER],\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"nope\"}}" "nope"
refuse "choice without tools" ",\"tool_choice\":\"required\"" "tools"
refuse "bad tool name" ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"a b\"}}]" "function.name"
refuse "unsupported keyword in parameters" ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"pattern\":\"x\"}}}}}],\"tool_choice\":\"required\"" "pattern"
refuse "tools with response_format" ",\"tools\":[$WEATHER],\"response_format\":{\"type\":\"json_object\"}" "response_format"
refuse "functions (legacy)" ",\"functions\":[{\"name\":\"f\"}]" "functions"
out=$(post /v1/completions "{\"prompt\":\"hi\",\"tools\":[$WEATHER]}")
check "tools on /v1/completions" 400 "$(status "$out")"
out=$(post /v1/chat/completions "{\"messages\":$MSG,\"tools\":[],\"tool_choice\":\"none\",\"max_tokens\":2}")
check "empty tools and tool_choice none still work" 200 "$(status "$out")"

run_suite "text layout (no chat template)"

echo "=== chat template that renders tools ==="
start --chat-template-file tests/fixtures/qwen25_tools.jinja
run_suite "template path"

echo "=== $((N - FAIL)) passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
