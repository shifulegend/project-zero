#!/usr/bin/env bash
# e2e_repl_commands.sh — the REPL treats a line starting with "/" as a command: an unknown one is
# refused with a message and never reaches the model; "//text" sends "/text" as a prompt; and the
# "[gen] N tok/s" line comes after the reply's last byte, not in the middle of it.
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

echo "=== $FAIL failed ==="
[ "$FAIL" -eq 0 ]
