#!/usr/bin/env bash
# e2e_stdout_contract.sh — stdout carries only the program's output when it is not a terminal:
# a one-shot --prompt (plain or --json) piped through `2>/dev/null` holds the reply and none of the
# banner, hardware box, model summary or KV line, which go to stderr instead. On a terminal the
# chrome is still printed to the terminal.
#
# Usage: tests/e2e_stdout_contract.sh <model.gguf>
#    or: tests/e2e_stdout_contract.sh --tiny    (tests/make_tiny_native.py's random model)
# Requires ./pz and python3; not part of `make test`.
set -u

BIN="./pz"
FAIL=0
N=0
if [ "${1:-}" = "--tiny" ]; then
    DIR=$(mktemp -d)
    python3 tests/make_tiny_native.py "$DIR" >/dev/null || exit 1
    ARGS=(--model "$DIR/model.bin" --tokenizer "$DIR/tokenizer.bin")
else
    ARGS=(--model "${1:?usage: e2e_stdout_contract.sh <model.gguf>|--tiny}")
fi
RUN=("$BIN" "${ARGS[@]}" --prompt hi --max-tokens 3 --temperature 0 --seed 1 --no-calibrate
    --threads 2)

check() { # check <label> <wanted> <got>
    N=$((N + 1))
    if [ "$2" = "$3" ]; then
        echo "  [PASS] $1: $3"
    else
        echo "  [FAIL] $1: wanted $2, got $3"
        FAIL=$((FAIL + 1))
    fi
}
CHROME='Project Zero Engine\|Hardware Profile\|Model Configuration\|KV cache:\|Free RAM'
CHROME="$CHROME\\|SIMD backend"

echo "=== piped stdout holds only the reply ==="
"${RUN[@]}" >/tmp/pz_out1.txt 2>/tmp/pz_err1.txt
"${RUN[@]}" >/tmp/pz_out2.txt 2>/dev/null
check "plain: chrome lines on stdout" 0 "$(grep -c "$CHROME" /tmp/pz_out1.txt)"
check "plain: chrome lines on stderr" 6 "$(grep -c "$CHROME" /tmp/pz_err1.txt)"
check "plain: stdout is the same with stderr discarded" 1 \
    "$(cmp -s /tmp/pz_out1.txt /tmp/pz_out2.txt && echo 1 || echo 0)"
check "plain: stdout is one non-empty line" 1 "$(grep -c . /tmp/pz_out1.txt)"
check "plain: no volatile RAM figure on stdout" 0 "$(grep -c 'MiB' /tmp/pz_out1.txt)"
"${RUN[@]}" --json >/tmp/pz_out3.txt 2>/dev/null
python3 -c 'import json; json.load(open("/tmp/pz_out3.txt"))' >/dev/null 2>&1
check "json: stdout parses as JSON" 0 "$?"
check "json: no chrome on stdout" 0 "$(grep -c "$CHROME" /tmp/pz_out3.txt)"

echo "=== a terminal still shows the chrome ==="
tty_out=$(python3 - "${RUN[@]}" <<'PY'
import os, pty, sys
pid, fd = pty.fork()
if pid == 0:
    os.execv(sys.argv[1], sys.argv[1:])
out = b''
while True:
    try:
        d = os.read(fd, 4096)
    except OSError:
        break
    if not d:
        break
    out += d
print(out.decode('utf8', 'replace'))
PY
)
check "tty: banner and hardware box on the terminal" 1 \
    "$(printf '%s' "$tty_out" | grep -c 'Hardware Profile')"

# A terminal progress line ("\r[2/4] Loading weights...") must end before the next status line.
next_lines='Model format\|KV cache'
joined=$(printf '%s' "$tty_out" | tr -d '\r' | grep -c "Loading weights.*\($next_lines\)")
check "tty: progress line does not run into the next line" 0 "$joined"

echo "=== $((N - FAIL)) passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
