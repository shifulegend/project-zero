#!/usr/bin/env bash
# e2e_native_load.sh — the native ternary .bin loader (load_native in src/cli/session_model.c)
# and the legacy .bin tokenizer, on a tiny random model that tests/make_tiny_native.py writes: a
# normal load and generation, and each way a file can be refused (bad magic, too short, truncated
# weights, a MoE file that is too small or has no valid MoE header, a missing file).
#
# Usage: tests/e2e_native_load.sh        (needs ./pz and python3; not part of `make test`)
set -u

BIN="./pz"
DIR="$(mktemp -d)"
trap 'rm -rf "$DIR"' EXIT
FAIL=0

python3 tests/make_tiny_native.py "$DIR" || exit 1
python3 - "$DIR" <<'PY'
import struct, sys
d = sys.argv[1]
m = open(d + "/model.bin", "rb").read()
def w(name, data): open(d + "/" + name, "wb").write(data)
w("truncated.bin", m[:-100])
w("badmagic.bin", b"XXXX" + m[4:])
moe = bytearray(m)
struct.pack_into("<i", moe, 8 + 36, 2)  # scale_mode = 2 (MoE) without a MoE header
w("moe_small.bin", bytes(moe[:100]))
w("moe_zero_hdr.bin", bytes(moe))
w("tiny.bin", m[:40])
w("header_only.bin", m[:92])  # 8 + sizeof(Config): the header and no weights
PY

run() { # <model file> [extra flags...]
    local model="$1"; shift
    HOME="$DIR" "$BIN" --model "$DIR/$model" --tokenizer "$DIR/tokenizer.bin" \
        --prompt hello --max-tokens 8 --temperature 0 --seed 1 --no-update-check \
        --no-calibrate "$@" </dev/null 2>&1
}

check() { # <name> <expected substring> <output>
    if grep -qF -- "$2" <<<"$3"; then
        echo "  [PASS] $1"
    else
        echo "  [FAIL] $1 (no \"$2\")"
        FAIL=1
    fi
}

out=$(run model.bin)
check "dense native model loads" "Model format: native ternary" "$out"
check "its configuration is printed" "kv_dim:     32" "$out"
check "generation runs to the end" "[gen]" "$out"
out=$(run model.bin --kv-type i8 --classifier int8 --threads 2 --ctx-size 64)
check "quantised KV and INT8 classifier load too" \
    "Classifier: INT8 (user-selected)" "$out"
check "bad magic is refused" "Invalid model file (not GGUF or native ternary)" "$(run badmagic.bin)"
check "a file shorter than the header is refused" \
    "Invalid model configuration." "$(run tiny.bin)"
check "truncated weights are refused" \
    "Failed to map weight structures from file." "$(run truncated.bin)"
check "a MoE file that is too small is refused" \
    "MoE model file too small." "$(run moe_small.bin)"
check "a MoE file without a MoE header is refused" \
    "Failed to read MoE config header." "$(run moe_zero_hdr.bin)"
check "a missing file is refused" "cannot use model file" "$(run does_not_exist.bin)"

# Issue #125: a contradictory line fails before any model I/O, with exit status 1.
out=$(run model.bin --image "$DIR/model.bin"); rc=$?
check "--image without --vision/--proj is refused" "--image requires --vision" "$out"
[ "$rc" = 1 ] || { echo "  [FAIL] exit status $rc, want 1"; FAIL=1; }
if grep -qF -e "Model format" -e "Weights loaded" <<<"$out"; then
    echo "  [FAIL] the model was loaded before the check"
    FAIL=1
fi
# Issue #126: --plan-layers and --watermark-detect read only the header and the tokenizer, so
# they work on a file with no weights at all, and never print the engine start-up lines.
out=$(run header_only.bin --plan-layers 4,4); rc=$?
check "--plan-layers needs only the header" "Layer plan for 2 layers over 2 node(s)" "$out"
[ "$rc" = 0 ] || { echo "  [FAIL] --plan-layers exit status $rc, want 0"; FAIL=1; }
if grep -qF -e "Loading weights" -e "Model format" -e "Auto-Tuned" <<<"$out"; then
    echo "  [FAIL] --plan-layers started the engine"; FAIL=1
fi
out=$(run header_only.bin --watermark-detect "hello world hello"); rc=$?
check "--watermark-detect needs only the tokenizer" "watermark: tokens_scored=" "$out"
[ "$rc" = 0 ] || { echo "  [FAIL] --watermark-detect exit status $rc, want 0"; FAIL=1; }
out=$(run model.bin --plan-layers 4,x)
check "--plan-layers refuses a node size that is no number" "--plan-layers expects" "$out"
out=$(run model.bin --lora "$DIR/no_such_adapter.gguf")
check "a missing --lora file is refused up front" "--lora: cannot use" "$out"

if [ "$FAIL" = 0 ]; then
    echo "=== native load: passed ==="
else
    echo "=== native load: FAILED ==="
fi
exit "$FAIL"
