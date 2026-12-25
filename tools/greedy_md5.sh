#!/bin/sh
# Greedy-output hash of the golden prompt, the same on every platform (issue #92).
#
# Runs one temperature-0 generation and prints the md5 of stdout. Windows writes text-mode
# stdout, so every line ends in CRLF there; that is kept for people reading the output, and
# this check removes the CR bytes before hashing, so Linux, macOS, wine and native Windows give
# the same hash for the same tokens.
#
# usage: tools/greedy_md5.sh <pz binary> <model.gguf> [expected md5]
#   With an expected md5 it exits 1 on a mismatch. PZ_RUNNER (e.g. "wine") is put in front of
#   the binary when set. The reference for SmolLM2-135M-Instruct Q8_0 (sha256 5a139571...bba83)
#   is 8df3190965f9b7971384a65605eddf3a.
set -eu
BIN=${1:?usage: greedy_md5.sh <pz binary> <model.gguf> [expected md5]}
MODEL=${2:?usage: greedy_md5.sh <pz binary> <model.gguf> [expected md5]}
WANT=${3:-}

md5_of_stdin() {
    if command -v md5sum >/dev/null 2>&1; then md5sum | cut -d' ' -f1; else md5 -q; fi
}

# shellcheck disable=SC2086
GOT=$(${PZ_RUNNER:-} "$BIN" --model "$MODEL" --prompt "List three colors." --max-tokens 30 \
    --temperature 0 --threads 4 --no-calibrate 2>/dev/null | tr -d '\r' | md5_of_stdin)
echo "greedy md5 (line endings normalised): $GOT"
if [ -n "$WANT" ] && [ "$GOT" != "$WANT" ]; then
    echo "greedy_md5: expected $WANT" >&2
    exit 1
fi
