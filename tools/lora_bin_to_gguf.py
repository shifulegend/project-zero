#!/usr/bin/env python3
"""Rewrite a project-zero .lora.bin adapter as a standard GGUF LoRA adapter file.

The output is what llama.cpp's convert_lora_to_gguf.py produces (general.type = adapter,
adapter.type = lora, adapter.lora.alpha, blk.N.<proj>.weight.lora_a / lora_b tensors), so it
doubles as a fixture generator for the native GGUF adapter loader (src/runtime/lora_gguf.c)
and as a way to hand a .lora.bin to another GGUF tool. Standard library only; no network.

usage: tools/lora_bin_to_gguf.py IN.lora.bin OUT.gguf [--dtype f16|f32]

.lora.bin stores A [rank x n] and B [d x rank] row-major in F16; GGUF lists dims innermost
first, so lora_a is {n, rank} and lora_b is {rank, d} over the very same bytes.
"""

import argparse
import struct
import sys
from typing import Any

LORA_BIN_MAGIC = 0x41524F4C
GGUF_ALIGN = 32
TYPE_F32, TYPE_F16 = 0, 1
STEMS = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]


def target_dims(t: int, h: dict[str, Any]) -> tuple[int, int]:
    """(n, d) of target t: A's row width and B's row count, as in src/runtime/lora_load.c."""
    dim, q, kv, hid = h["dim"], h["q_dim"], h["kv_dim"], h["hidden_dim"]
    return [(dim, q), (dim, kv), (dim, kv), (q, dim), (dim, hid), (dim, hid), (hid, dim)][t]


def read_header(buf: bytes) -> dict[str, Any]:
    """Decodes and checks the 64-byte .lora.bin header."""
    if len(buf) < 64:
        raise ValueError("file too small for a .lora.bin header")
    magic, _ver, n_layers, rank, alpha, dim, hidden, mask, kv, q = struct.unpack_from(
        "<IIiifiiiii", buf, 0
    )
    if magic != LORA_BIN_MAGIC:
        raise ValueError("not a .lora.bin file (bad magic)")
    return {
        "n_layers": n_layers,
        "rank": rank,
        "alpha": alpha,
        "dim": dim,
        "hidden_dim": hidden,
        "mask": mask,
        "kv_dim": kv,
        "q_dim": q or dim,
    }


def gguf_str(s: str) -> bytes:
    """A GGUF string: u64 length then the bytes."""
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def kv_string(key: str, val: str) -> bytes:
    """A string metadata entry."""
    return gguf_str(key) + struct.pack("<I", 8) + gguf_str(val)


def kv_float(key: str, val: float) -> bytes:
    """A float32 metadata entry."""
    return gguf_str(key) + struct.pack("<If", 6, val)


def f16_to_f32(raw: bytes) -> bytes:
    """Widens packed little-endian F16 values to F32 (exact)."""
    n = len(raw) // 2
    return struct.pack(f"<{n}f", *struct.unpack(f"<{n}e", raw))


Tensor = tuple[str, tuple[int, int], bytes]


def tensors_of(buf: bytes, h: dict[str, Any], dtype: str) -> list[Tensor]:
    """(name, dims innermost-first, payload) of every A/B tensor in file order."""
    out = []
    off = 64
    conv = f16_to_f32 if dtype == "f32" else (lambda b: b)
    width = 4 if dtype == "f32" else 2
    for t in range(7):
        if not h["mask"] & (1 << t):
            continue
        n, d = target_dims(t, h)
        r = h["rank"]
        for layer in range(h["n_layers"]):
            a_len, b_len = r * n * 2, d * r * 2
            if off + a_len + b_len > len(buf):
                raise ValueError("truncated .lora.bin")
            pre = f"blk.{layer}.{STEMS[t]}.weight"
            out.append((pre + ".lora_a", (n, r), conv(buf[off : off + a_len])))
            out.append((pre + ".lora_b", (r, d), conv(buf[off + a_len : off + a_len + b_len])))
            off += a_len + b_len
    assert all(len(p) == dims[0] * dims[1] * width for _, dims, p in out)
    return out


def build_gguf(buf: bytes, dtype: str) -> bytes:
    """The bytes of the GGUF adapter equivalent to the .lora.bin in buf."""
    h = read_header(buf)
    tensors = tensors_of(buf, h, dtype)
    kvs = [
        kv_string("general.type", "adapter"),
        kv_string("adapter.type", "lora"),
        kv_string("general.architecture", "llama"),
        kv_float("adapter.lora.alpha", h["alpha"]),
    ]
    info, data, off = b"", b"", 0
    for name, dims, payload in tensors:
        info += gguf_str(name) + struct.pack(
            "<I2QIQ", 2, dims[0], dims[1], TYPE_F32 if dtype == "f32" else TYPE_F16, off
        )
        pad = (-len(payload)) % GGUF_ALIGN
        data += payload + b"\0" * pad
        off += len(payload) + pad
    head = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs)) + b"".join(kvs) + info
    return head + b"\0" * ((-len(head)) % GGUF_ALIGN) + data


def main() -> int:
    """CLI entry: converts argv[1] to argv[2]."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--dtype", choices=["f16", "f32"], default="f16")
    args = ap.parse_args()
    with open(args.src, "rb") as f:
        buf = f.read()
    try:
        out = build_gguf(buf, args.dtype)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    with open(args.dst, "wb") as f:
        f.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
