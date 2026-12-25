#!/usr/bin/env bash
# e2e_vision_chat.sh — image input through the model's chat template, with a real vision model.
#
# The rendered chat prompt is cut at the image, so the KV cache reads [text before][image][text
# after]. Checks, on SmolVLM-256M (Idefics3 projector, 64 image tokens):
#   * CLI templated path (`--image`, no --raw-prompt): a red square is called red;
#   * HTTP /v1/chat/completions with an image_url part, non-streaming and streaming: red / blue;
#   * a follow-up text turn after an image turn, and an image turn after text turns, work and leave
#     a text-only request's greedy reply unchanged (no cache pollution);
#   * only the newest image counts when two are sent; a bad image_url is a 400, not a crash.
#
# Needs models/SmolVLM-256M-Instruct-Q8_0.gguf and models/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf
# (https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF), python3 and ./pz; skips with a
# message when they are missing. About four minutes: the image encoder runs ~40 s per image.
#
# Usage: tests/e2e_vision_chat.sh            (E2E_PORT overrides the port, default 18099)
set -u

MODEL="models/SmolVLM-256M-Instruct-Q8_0.gguf"
MMPROJ="models/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf"
BIN="./pz"
PORT="${E2E_PORT:-18099}"

if [ ! -f "$MODEL" ] || [ ! -f "$MMPROJ" ]; then
    echo "SKIP: e2e_vision_chat needs $MODEL and $MMPROJ"
    echo "      (download both from huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF)"
    exit 0
fi
[ -x "$BIN" ] || { echo "SKIP: $BIN is not built (make release)"; exit 0; }
command -v python3 >/dev/null || { echo "SKIP: python3 not found"; exit 0; }

TMP="$(mktemp -d)"
SRV=""
trap '[ -n "$SRV" ] && kill "$SRV" 2>/dev/null; rm -rf "$TMP"' EXIT

# Two 64x64 PNGs, a coloured square on white (pure python: no PIL needed).
python3 - "$TMP" <<'PY'
import struct, sys, zlib

def png(path, rgb):
    rows = b""
    for y in range(64):
        rows += b"\x00" + b"".join(bytes(rgb) if 16 <= x < 48 and 16 <= y < 48 else b"\xff\xff\xff"
                                   for x in range(64))
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    head = chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0))
    open(path, "wb").write(
        b"\x89PNG\r\n\x1a\n" + head + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    )

png(sys.argv[1] + "/red.png", (220, 20, 20))
png(sys.argv[1] + "/blue.png", (20, 40, 220))
PY

FAIL=0
check() { # check <name> <ok 0|1>
    if [ "$2" = 1 ]; then echo "  [PASS] $1"; else echo "  [FAIL] $1"; FAIL=1; fi
}

COMMON=(--model "$MODEL" --vision "$MMPROJ" --proj "$MMPROJ" --no-calibrate --no-update-check
        --threads 4)

echo "== CLI, chat template (no --raw-prompt)"
OUT="$("$BIN" "${COMMON[@]}" --image "$TMP/red.png" --prompt "What color is the square?" \
    --max-tokens 24 --temperature 0 2>/dev/null)"
case "$(echo "$OUT" | tr 'A-Z' 'a-z')" in *red*) ok=1 ;; *) ok=0; echo "$OUT" | tail -3 ;; esac
check "CLI --image answers red for the red square" "$ok"

echo "== HTTP /v1/chat/completions"
"$BIN" "${COMMON[@]}" --server --port "$PORT" --web-ui off >"$TMP/server.log" 2>&1 &
SRV=$!
for _ in $(seq 1 120); do curl -s "localhost:$PORT/health" >/dev/null && break; sleep 1; done

python3 - "$PORT" "$TMP" <<'PY'
import base64, json, sys, urllib.error, urllib.request

port, tmp = sys.argv[1], sys.argv[2]
fail = 0


def check(name, ok, detail=""):
    global fail
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + ("" if ok else f"  -> {detail!r}"))
    fail += not ok


def ask(messages, stream=False):
    body = {"messages": messages, "max_tokens": 24, "temperature": 0, "stream": stream}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        raw = urllib.request.urlopen(req, timeout=900).read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
    if not stream:
        return 200, json.loads(raw)["choices"][0]["message"]["content"]
    text = ""
    for line in raw.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            text += json.loads(line[6:])["choices"][0].get("delta", {}).get("content") or ""
    return 200, text


def url(name):
    raw = open(f"{tmp}/{name}.png", "rb").read()
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def user(text, name):
    return {"role": "user", "content": [{"type": "text", "text": text},
                                        {"type": "image_url", "image_url": {"url": url(name)}}]}


Q = "What color is the square?"
text_only = [{"role": "user", "content": "List three colors."}]
_, before = ask(text_only)

st, red = ask([user(Q, "red")])
check("red square is called red", st == 200 and "red" in red.lower(), red)
st, blue = ask([user(Q, "blue")])
ok = st == 200 and "blue" in blue.lower() and "red" not in blue.lower()
check("blue square is called blue, not red", ok, blue)
st, streamed = ask([user(Q, "red")], stream=True)
check("streaming reply says red", st == 200 and "red" in streamed.lower(), streamed)

st, follow = ask([user(Q, "red"), {"role": "assistant", "content": red},
                  {"role": "user", "content": "Thanks. Name a fruit."}])
check("a text follow-up after an image turn answers (old image replaced by a note)",
      st == 200 and follow.strip() != "", follow)
turns = [user(Q, "red"), {"role": "assistant", "content": red}, user("And this one?", "blue")]
st, two = ask(turns)
check("with two images only the newest counts", st == 200 and "red" not in two.lower(), two)

_, after = ask(text_only)
check("a text-only request is unchanged by the image requests before it",
      after == before, (before, after))
st, again = ask([user(Q, "blue")])
check("an image turn after text turns still sees its image",
      st == 200 and "blue" in again.lower(), again)

st, bad = ask([{"role": "user", "content": [{"type": "text", "text": "x"},
               {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}])
check("an undecodable image is a 400", st == 400, (st, bad))
_, still = ask(text_only)
check("the server still answers text after that", still == before, still)
sys.exit(1 if fail else 0)
PY
[ $? -eq 0 ] || FAIL=1

if [ "$FAIL" -eq 0 ]; then echo "e2e_vision_chat: PASS"; else echo "e2e_vision_chat: FAIL"; fi
exit "$FAIL"
