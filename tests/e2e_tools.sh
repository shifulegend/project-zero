#!/usr/bin/env bash
# e2e_tools.sh — OpenAI "tools" / "tool_choice" on /v1/chat/completions. A model that knows
# nothing (tests/make_tiny_native.py's random weights) is forced to call a tool by tool_choice,
# so the call in the reply is checked: finish_reason "tool_calls", the function name, and
# arguments that validate against the function's parameters. Streaming carries the same call as
# deltas; auto mode answers with text; tool turns in the history, tool_choice "none" and the
# 400s are checked too, on the text layout (no chat template) and on a chat template that
# renders `tools` itself.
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
WEATHER_PROPS='{"city":{"enum":["Paris","Oslo","Rome"]},"unit":{"enum":["c","f"]},'
WEATHER_PROPS+='"days":{"type":"integer","enum":[1,2,3]}}'
WEATHER='{"type":"function","function":{"name":"get_weather","description":"Weather",'
WEATHER+='"parameters":{"type":"object","properties":'"$WEATHER_PROPS"
WEATHER+=',"required":["city","unit"]}}}'
TIME='{"type":"function","function":{"name":"get_time"}}'
MSG='[{"role":"user","content":"What is the weather in Paris?"}]'
TOOLS_TWO=",\"tools\":[$WEATHER,$TIME]" # the weather and the time tool
TOOLS_ONE=",\"tools\":[$WEATHER]" # request members that offer the weather tool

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
got = t["function"]["name"]
if got != want and not (want == "any" and got in ("get_weather", "get_time")):
    print("name " + got); sys.exit()
a = json.loads(t["function"]["arguments"])
if got == "get_weather":
    if set(a) - {"city", "unit", "days"} or "city" not in a or "unit" not in a:
        print("argument names " + str(sorted(a))); sys.exit()
    if a["city"] not in ("Paris", "Oslo", "Rome"): print("city"); sys.exit()
    if a["unit"] not in ("c", "f"): print("unit"); sys.exit()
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
bad_name = name != want and want != "any"
if bad_name or not cid.startswith("call_"): print("name/id " + name + " " + cid); sys.exit()
try: json.loads(args)
except Exception: print("arguments are not JSON: " + args); sys.exit()
print("ok")
PY
}

chat() { post /v1/chat/completions "{\"messages\":$1$2}"; } # chat <messages> <extra members>
chat_sse() { # chat_sse <messages> <extra members>
    curl -sN "localhost:$PORT/v1/chat/completions" -d "{\"stream\":true,\"messages\":$1$2}"
}
# prompt_tokens <post output>: the prompt length the server reports.
prompt_tokens() {
    body "$1" | python3 -c 'import json,sys; print(json.load(sys.stdin)["usage"]["prompt_tokens"])'
}
# has_calls <post output>: "True" when the reply carries tool_calls.
has_calls() {
    body "$1" | python3 -c \
        'import json,sys; r=json.load(sys.stdin); print("tool_calls" in r["choices"][0]["message"])'
}
greater() { [ "$1" -gt "$2" ] && echo 1 || echo 0; }
REQUIRED=',"tool_choice":"required","max_tokens":400'

run_suite() { # run_suite <label>
    echo "=== $1: forced calls validate ==="
    bad=0
    for seed in 1 2 3 4 5 6; do
        out=$(chat "$MSG" ",\"tools\":[$WEATHER]$REQUIRED,\"seed\":$seed,\"temperature\":1.5")
        res=$(call_check "$(body "$out")" get_weather 2>&1)
        [ "$res" = ok ] || { bad=$((bad + 1)); echo "    seed $seed: $res"; }
    done
    check "6 forced runs, invalid replies" 0 "$bad"
    bad=0
    for seed in 1 2 3 4 5 6; do
        out=$(chat "$MSG" "$TOOLS_TWO$REQUIRED,\"seed\":$seed,\"temperature\":1.5")
        res=$(call_check "$(body "$out")" any 2>&1)
        [ "$res" = ok ] || { bad=$((bad + 1)); echo "    seed $seed: $res"; }
    done
    check "required among two tools: 6 runs, invalid replies" 0 "$bad"
    named="\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_time\"}}"
    out=$(chat "$MSG" ",\"tools\":[$WEATHER,$TIME],$named,\"max_tokens\":100,\"seed\":2")
    check "named choice among two" ok "$(call_check "$(body "$out")" get_time 2>&1)"

    echo "=== $1: streaming ==="
    sse=$(chat_sse "$MSG" ",\"tools\":[$WEATHER]$REQUIRED,\"seed\":3")
    check "streamed call" ok "$(stream_check "$sse" get_weather 2>&1)"
    sse=$(chat_sse "$MSG" ",\"tools\":[$WEATHER,$TIME]$REQUIRED,\"seed\":3")
    check "streamed call, required among two" ok "$(stream_check "$sse" any 2>&1)"
    check "role chunk first" 1 "$(printf '%s' "$sse" | head -n 1 | grep -c '"role":"assistant"')"

    echo "=== $1: auto and none ==="
    out=$(chat "$MSG" ",\"tools\":[$WEATHER],\"max_tokens\":8,\"seed\":1")
    with=$(prompt_tokens "$out")
    check "auto: status" 200 "$(status "$out")"
    check "auto: gibberish is text, not a call" "False" "$(has_calls "$out")"
    sse=$(chat_sse "$MSG" ",\"tools\":[$WEATHER],\"max_tokens\":8,\"seed\":1")
    check "auto: streamed text ends [DONE]" 1 "$(printf '%s' "$sse" | grep -c 'data: \[DONE\]')"
    streamed=$(printf '%s' "$sse" | grep -c '"delta":{"content":"')
    check "auto: streamed text has content" 1 "$streamed"
    out=$(chat "$MSG" "$TOOLS_ONE,\"tool_choice\":\"none\",\"max_tokens\":8,\"seed\":1")
    none=$(prompt_tokens "$out")
    plain=$(prompt_tokens "$(chat "$MSG" ',"max_tokens":8,"seed":1')")
    check "tool_choice none shows the model no tools" "$plain" "$none"
    check "auto shows the tools (longer prompt)" 1 "$(greater "$with" "$plain")"

    echo "=== $1: tool turns in the history ==="
    hist='[{"role":"user","content":"Weather in Paris?"},{"role":"assistant","content":null,'
    hist+='"tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather",'
    hist+='"arguments":"{\"city\":\"Paris\",\"unit\":\"c\"}"}}]},'
    hist+='{"role":"tool","tool_call_id":"call_1","content":"18C and sunny"}]'
    out=$(chat "$hist" ",\"tools\":[$WEATHER],\"max_tokens\":8,\"seed\":1")
    check "history with a tool result" 200 "$(status "$out")"
    out=$(chat "$hist" ',"max_tokens":8,"seed":1')
    check "history without tools offered" 200 "$(status "$out")"
    out=$(chat "$hist" ",\"tools\":[$WEATHER]$REQUIRED,\"seed\":4")
    check "a forced call after a tool result" ok "$(call_check "$(body "$out")" get_weather 2>&1)"
}

echo "=== 400s ==="
start
refuse() { # refuse <label> <extra members> <text the message must contain> [path]
    out=$(post "${4:-/v1/chat/completions}" "{\"messages\":$MSG$2}")
    check "$1: status" 400 "$(status "$out")"
    check "$1: names it" 1 "$(body "$out" | grep -c -F "$3")"
}
out=$(chat "$MSG" "$TOOLS_TWO,\"tool_choice\":\"required\",\"max_tokens\":100")
check "required with two tools is accepted" 200 "$(status "$out")"
BAD_TOOL2='{"type":"function","function":{"name":"g","parameters":{"type":"object","properties":'
BAD_TOOL2+='{"a":{"$ref":"#/x"}}}}}'
refuse "tool whose schema is refused names it" \
    ",\"tools\":[$WEATHER,$BAD_TOOL2],\"tool_choice\":\"required\"" '\"g\"'
NOPE='"tool_choice":{"type":"function","function":{"name":"nope"}}'
refuse "unknown function" "$TOOLS_ONE,$NOPE" "nope"
refuse "choice without tools" ',"tool_choice":"required"' "tools"
refuse "bad tool name" ',"tools":[{"type":"function","function":{"name":"a b"}}]' "function.name"
BAD_KEYWORD='{"type":"object","properties":{"a":{"type":"string","pattern":"x"}}}'
BAD_TOOL="{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":$BAD_KEYWORD}}"
refuse "unsupported keyword in parameters" ",\"tools\":[$BAD_TOOL],\"tool_choice\":\"required\"" \
    "pattern"
REF_SCHEMA='{"type":"object","properties":{"a":{"$ref":"#/x"}}}'
refuse "nested \$ref in response_format" \
    ",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"schema\":$REF_SCHEMA}}" \
    '$ref'
refuse "tools with response_format" "$TOOLS_ONE,\"response_format\":{\"type\":\"json_object\"}" \
    "response_format"
refuse "functions (legacy)" ",\"functions\":[{\"name\":\"f\"}]" "functions"
out=$(post /v1/completions "{\"prompt\":\"hi\",\"tools\":[$WEATHER]}")
check "tools on /v1/completions" 400 "$(status "$out")"
out=$(chat "$MSG" ',"tools":[],"tool_choice":"none","max_tokens":2')
check "empty tools and tool_choice none still work" 200 "$(status "$out")"

run_suite "text layout (no chat template)"

echo "=== chat template that renders tools ==="
start --chat-template-file tests/fixtures/qwen25_tools.jinja
run_suite "template path"

echo "=== $((N - FAIL)) passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
