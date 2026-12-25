#!/usr/bin/env bash
# e2e_repl_commands.sh — the REPL treats a line starting with "/" as a command: an unknown one is
# refused with a message and never reaches the model; "//text" sends "/text" as a prompt; and the
# "[gen] N tok/s" line comes after the reply's last byte, not in the middle of it. /agent answers
# without printing the end-of-turn token, and /context counts the last reply.
#
# Usage: tests/e2e_repl_commands.sh <model.gguf>
# Requires ./pz and a real model (a reply that ends mid-word at --max-tokens); not in `make test`.
set -u

MODEL="${1:?usage: e2e_repl_commands.sh <model.gguf>}"
FAIL=0
repl() { printf '%b' "$1" | ./pz --model "$MODEL" --no-calibrate --threads 4 --temperature 0 \
    --max-tokens "${2:-6}" 2>&1; }
check() { # check <label> <wanted> <got>
    if [ "$2" = "$3" ]; then
        echo "  [PASS] $1: $3"
    else
        echo "  [FAIL] $1: wanted $2, got $3"
        FAIL=$((FAIL + 1))
    fi
}

out=$(repl '/unknowncmd with args\n/quit\n')
check "unknown command is refused" 1 \
    "$(printf '%s' "$out" | grep -c 'Unknown command: /unknowncmd\.')"
check "no generation ran for it" 0 "$(printf '%s' "$out" | grep -c '\[gen\]')"
check "the message points at /help" 1 "$(printf '%s' "$out" | grep -c 'Type /help for commands')"

out=$(repl '/help\n/quit\n')
check "/help still works" 1 "$(printf '%s' "$out" | grep -c 'Commands:')"

out=$(repl '//say hello\n/quit\n')
check "//text is sent as a prompt" 1 "$(printf '%s' "$out" | grep -c '\[gen\]')"
check "//text is not an unknown command" 0 "$(printf '%s' "$out" | grep -c 'Unknown command')"

out=$(repl 'Say **hello** in markdown bold\n/quit\n' 6)
# Lines after the [gen] line may only be blank or the next prompt.
after=$(printf '%s\n' "$out" | awk '/^\[gen\]/{f=1;next} f && NF && !/^>/{print}' | head -1)
check "nothing of the reply follows the [gen] line" "" "$after"

# #137: /agent answers (the prompt goes through the chat template, max_tokens counts reply tokens)
# and never prints the end-of-turn token; /context counts the last reply, not a dead counter.
out=$(repl '/agent What is 2 + 2?\n/quit\n' 40)
check "/agent does not print the end-of-turn token" 0 "$(printf '%s' "$out" | grep -c '<|im_end|>')"
reply=$(printf '%s' "$out" | sed -n 's/^> \(.*\)$/\1/p' | head -1)
if [ "${#reply}" -gt 10 ]; then reply=ok; else reply=empty; fi
check "/agent produces an answer" ok "$reply"
out=$(repl '/context\nSay hi\n/context\n/quit\n' 8)
check "/context before a reply" 1 "$(printf '%s' "$out" | grep -c 'No reply yet')"
used=$(printf '%s' "$out" | sed -n 's/.*Last reply used \([0-9]*\) \/.*/\1/p' | head -1)
if [ "${used:-0}" -gt 8 ]; then used=ok; else used="${used:-none}"; fi
check "/context after a reply counts tokens" ok "$used"

# Model catalogue: /models, /catalog [family], /pull <number|id> (a fake file:// hub: no network).
has() { printf '%s' "$1" | grep -c -- "$2"; }
out=$(repl '/help\n/quit\n')
check "/help lists /models, /catalog and /pull" 3 "$(has "$out" '^  /\(models\|catalog\|pull\) ')"
out=$(repl '/catalog nosuch\n/pull\n/pull 1\n/pull 99\n/quit\n')
check "/catalog with an unknown family says so" 1 "$(has "$out" "No family named 'nosuch'")"
check "/pull alone prints its usage" 1 "$(has "$out" 'usage: /pull <number|id>')"
check "/pull <n> before /catalog asks for /catalog" 2 "$(has "$out" 'Run /catalog first')"

# shellcheck source=tests/lib_fake_hub.sh
. "$(dirname "$0")/lib_fake_hub.sh"
SCRATCH=$(mktemp -d)
trap 'rm -rf "$SCRATCH"' EXIT
fake_hub_setup "$SCRATCH"
out=$(repl '/models\n/catalog\n/catalog tiny --all\n/pull 7\n/quit\n')
check "/models lists the families" 1 "$(has "$out" 'tiny .*1 model ')"
check "/catalog numbers the models" 2 "$(has "$out" '1) tiny-1b Tiny 1B')"
check "/pull rejects a number outside the listing" 1 "$(has "$out" 'Pick a number from 1 to 1')"
out=$(repl '/catalog\n/catalog 1\n/catalog tiny-1b\n/catalog fake\n/quit\n')
check "/catalog <n> shows the card of a listed model" 2 "$(has "$out" '^\(> \)\?Tiny 1B (tiny-1b)')"
check "/catalog <words> lists the matching models, count first" 1 \
    "$(has "$out" "1 of 1 models match 'fake'")"
out=$(repl '/catalog\n/pull 1\nSay hi\n/models\n/quit\n' 8)
check "/pull downloads the numbered model" 60000 \
    "$(stat -c %s "$XDG_DATA_HOME/project-zero/models/acme/tiny-GGUF/tiny-Q4_K_M.gguf")"
check "/pull says the running model cannot be swapped" 1 "$(has "$out" 'cannot be swapped here')"
check "/pull prints the pz --model command" 1 "$(has "$out" 'pz --model .*tiny-Q4_K_M.gguf')"
check "the chat still answers after /pull" 1 "$(has "$out" '\[gen\]')"
listed=$([ "$(has "$out" 'tiny-Q4_K_M.gguf')" -ge 2 ] && echo yes || echo no)
check "/models then lists the downloaded file" yes "$listed"
out=$(repl '/pull tiny-1b:Q8_0\n/pull nosuch-id\n/quit\n')
check "/pull takes an id and a quant" 70000 \
    "$(stat -c %s "$XDG_DATA_HOME/project-zero/models/acme/tiny-GGUF/tiny-Q8_0.gguf")"
check "/pull refuses what is not in the catalogue" 1 \
    "$(has "$out" "'nosuch-id' is not a catalogue id")"

echo "=== $FAIL failed ==="
[ "$FAIL" -eq 0 ]
