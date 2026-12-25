#!/usr/bin/env python3
"""mmproj_ref.py -- independent numpy reference for the mmproj GGUF vision path.

Reads a standard multimodal projector GGUF (llama.cpp ``clip`` arch, ``idefics3`` projector:
SigLIP tower with LayerNorm + bias, GELU feed-forward, learned positions, pixel shuffle + one
linear) with the ``gguf`` package, runs the tower and projector in plain float32 numpy on a fixed
synthetic image, and writes the projected tokens. It shares no code with the C engine: the patch
embedding is a true convolution, the pixel shuffle is the Hugging Face Idefics3 reshape/permute
chain, and attention is a batched softmax.  tests/test_mmproj_gguf.c requires the engine to match
its output within a stated tolerance.

  mmproj_ref.py run  MMPROJ.gguf OUT.f32      reference output for a real or tiny file
  mmproj_ref.py tiny OUTDIR                   write the tiny fixture files used by the unit test
"""

import argparse
import os
import sys
from typing import Any

import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]
# gguf.GGUFReader / GGUFWriter are untyped third-party objects.
Reader = Any


def synthetic_image(size: int) -> F32:
    """size x size x 3 image in [-1, 1]; the same integer pattern as tests/test_mmproj_gguf.c."""
    y, x, c = np.meshgrid(np.arange(size), np.arange(size), np.arange(3), indexing="ij")
    v = ((x * 7 + y * 13 + c * 31) % 256).astype(np.float32)
    return (v / np.float32(255.0) * np.float32(2.0) - np.float32(1.0)).astype(np.float32)


def read_tensors(reader: Reader) -> dict[str, F32]:
    """Every tensor as float32 in its numpy (reversed-GGUF) shape, dequantised if needed."""
    import gguf.quants as quants

    out: dict[str, F32] = {}
    for t in reader.tensors:
        data = t.data
        if t.tensor_type.name not in ("F32", "F16"):
            data = quants.dequantize(t.data, t.tensor_type)
        out[str(t.name)] = np.asarray(data, dtype=np.float32).reshape(
            tuple(int(d) for d in reversed(t.shape))
        )
    return out


def meta(reader: Reader, key: str) -> Any:
    """One metadata value (scalar, string or list) by key."""
    return reader.fields[key].contents()


def layer_norm(x: F32, w: F32, b: F32, eps: float) -> F32:
    """LayerNorm over the last axis with weight w and bias b."""
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + np.float32(eps)) * w + b).astype(np.float32)


def gelu_tanh(x: F32) -> F32:
    """GELU with the tanh approximation."""
    c = np.float32(np.sqrt(2.0 / np.pi))
    return (
        np.float32(0.5) * x * (np.float32(1) + np.tanh(c * (x + np.float32(0.044715) * x**3)))
    ).astype(np.float32)


def attention(x: F32, t: dict[str, F32], p: str, heads: int) -> F32:
    """Multi-head self-attention of layer prefix p."""
    n, e = x.shape
    hd = e // heads

    def proj(name: str) -> F32:
        """One projection of x (weight, bias) split into heads."""
        return (x @ t[f"{p}.{name}.weight"].T + t[f"{p}.{name}.bias"]).reshape(n, heads, hd)

    q, k, v = proj("attn_q"), proj("attn_k"), proj("attn_v")
    s = np.einsum("qhd,khd->hqk", q, k) / np.float32(np.sqrt(hd))
    s = np.exp(s - s.max(axis=-1, keepdims=True))
    s = s / s.sum(axis=-1, keepdims=True)
    o = np.einsum("hqk,khd->qhd", s, v).reshape(n, e)
    y = o @ t[f"{p}.attn_out.weight"].T + t[f"{p}.attn_out.bias"]
    return np.asarray(y, dtype=np.float32)


def fc_pair(t: dict[str, F32], p: str, ff: int) -> tuple[str, str]:
    """(fc1, fc2) stems: fc1 is the one whose weight maps the width up to ff (rows == ff)."""
    return (
        ("ffn_up", "ffn_down") if t[f"{p}.ffn_up.weight"].shape[0] == ff else ("ffn_down", "ffn_up")
    )


def tower(patches: F32, t: dict[str, F32], layers: int, heads: int, ff: int, eps: float) -> F32:
    """The vision tower: every transformer layer applied to the patch embeddings."""
    x = patches + t["v.position_embd.weight"]
    for i in range(layers):
        p = f"v.blk.{i}"
        h = layer_norm(x, t[f"{p}.ln1.weight"], t[f"{p}.ln1.bias"], eps)
        x = x + attention(h, t, p, heads)
        h = layer_norm(x, t[f"{p}.ln2.weight"], t[f"{p}.ln2.bias"], eps)
        f1, f2 = fc_pair(t, p, ff)
        h = gelu_tanh(h @ t[f"{p}.{f1}.weight"].T + t[f"{p}.{f1}.bias"])
        x = x + (h @ t[f"{p}.{f2}.weight"].T + t[f"{p}.{f2}.bias"])
    return layer_norm(x, t["v.post_ln.weight"], t["v.post_ln.bias"], eps)


def pixel_shuffle(x: F32, sf: int) -> F32:
    """Hugging Face Idefics3 pixel_shuffle on one [seq, E] sequence."""
    seq, e = x.shape
    h = w = int(round(seq**0.5))
    x = x.reshape(1, h, w // sf, e * sf).transpose(0, 2, 1, 3)
    x = x.reshape(1, w // sf, h // sf, e * sf * sf).transpose(0, 2, 1, 3)
    return x.reshape(seq // (sf * sf), e * sf * sf)


def run_reference(path: str) -> F32:
    """The reference encoder output for the GGUF at path."""
    from gguf import GGUFReader

    r = GGUFReader(path)
    t = read_tensors(r)
    size, ps = int(meta(r, "clip.vision.image_size")), int(meta(r, "clip.vision.patch_size"))
    img = synthetic_image(size)
    # True convolution: weight is [E, 3, ps, ps]; stride ps, no padding.
    g = size // ps
    blocks = img.reshape(g, ps, g, ps, 3).transpose(0, 2, 4, 1, 3).reshape(g * g, 3 * ps * ps)
    wconv = t["v.patch_embd.weight"].reshape(-1, 3 * ps * ps)
    patches = (blocks @ wconv.T + t["v.patch_embd.bias"]).astype(np.float32)
    x = tower(
        patches,
        t,
        int(meta(r, "clip.vision.block_count")),
        int(meta(r, "clip.vision.attention.head_count")),
        int(meta(r, "clip.vision.feed_forward_length")),
        float(meta(r, "clip.vision.attention.layer_norm_epsilon")),
    )
    y = pixel_shuffle(x, int(meta(r, "clip.vision.projector.scale_factor")))
    return (y @ t["mm.model.fc.weight"].T).astype(np.float32)


# ---- tiny fixture ----------------------------------------------------------------------------

TINY = {
    "embed": 32,
    "ff": 64,
    "layers": 2,
    "heads": 4,
    "image": 16,
    "patch": 4,
    "scale": 2,
    "proj": 16,
}


def write_meta(w: Any, d: dict[str, int], projector: str) -> None:
    """Writes the clip.* metadata of the tiny fixture."""
    w.add_string("general.type", "clip-vision")
    w.add_bool("clip.has_vision_encoder", True)
    w.add_string("clip.projector_type", projector)
    w.add_bool("clip.use_gelu", True)
    w.add_uint32("clip.vision.projection_dim", d["proj"])
    w.add_uint32("clip.vision.image_size", d["image"])
    w.add_uint32("clip.vision.patch_size", d["patch"])
    w.add_uint32("clip.vision.embedding_length", d["embed"])
    w.add_uint32("clip.vision.feed_forward_length", d["ff"])
    w.add_uint32("clip.vision.block_count", d["layers"])
    w.add_uint32("clip.vision.attention.head_count", d["heads"])
    w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
    w.add_uint32("clip.vision.projector.scale_factor", d["scale"])
    w.add_array("clip.vision.image_mean", [0.5, 0.5, 0.5])
    w.add_array("clip.vision.image_std", [0.5, 0.5, 0.5])


def tiny_tensors(d: dict[str, int], rng: np.random.Generator) -> dict[str, tuple[F32, str]]:
    """name -> (numpy-shaped array, storage kind F32 / F16 / Q8_0). fc1 is named ffn_down."""
    e, ff, ps, g = d["embed"], d["ff"], d["patch"], d["image"] // d["patch"]

    def r(*shape: int, s: float = 0.2) -> F32:
        """Gaussian noise of this shape, scaled by s."""
        return (rng.standard_normal(shape) * s).astype(np.float32)

    t: dict[str, tuple[F32, str]] = {
        "v.patch_embd.weight": (r(e, 3, ps, ps), "F32"),
        "v.patch_embd.bias": (r(e), "F32"),
        "v.position_embd.weight": (r(g * g, e), "F32"),
        "v.post_ln.weight": (1 + r(e, s=0.1), "F32"),
        "v.post_ln.bias": (r(e, s=0.1), "F32"),
        "mm.model.fc.weight": (r(d["proj"], e * d["scale"] ** 2, s=0.1), "Q8_0"),
    }
    for i in range(d["layers"]):
        p = f"v.blk.{i}"
        for n in ("ln1", "ln2"):
            t[f"{p}.{n}.weight"] = (1 + r(e, s=0.1), "F32")
            t[f"{p}.{n}.bias"] = (r(e, s=0.1), "F32")
        for n in ("attn_q", "attn_k", "attn_v", "attn_out"):
            t[f"{p}.{n}.weight"] = (r(e, e), "Q8_0")
            t[f"{p}.{n}.bias"] = (r(e, s=0.1), "F32")
        t[f"{p}.ffn_down.weight"] = (r(ff, e), "F16")  # fc1 (e -> ff), as SmolVLM names it
        t[f"{p}.ffn_down.bias"] = (r(ff, s=0.1), "F32")
        t[f"{p}.ffn_up.weight"] = (r(e, ff), "Q8_0")  # fc2 (ff -> e)
        t[f"{p}.ffn_up.bias"] = (r(e, s=0.1), "F32")
    return t


def write_tiny(outdir: str) -> None:
    """Writes the tiny fixture and its reference output into outdir."""
    import gguf
    from gguf import GGMLQuantizationType as Q

    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(1234)
    path = os.path.join(outdir, "mmproj_tiny.mmproj")
    w = gguf.GGUFWriter(path, "clip")
    write_meta(w, TINY, "idefics3")
    for name, (arr, kind) in tiny_tensors(TINY, rng).items():
        if kind == "Q8_0":
            w.add_tensor(name, gguf.quants.quantize(arr, Q.Q8_0), raw_dtype=Q.Q8_0)
        elif kind == "F16":
            w.add_tensor(name, arr.astype(np.float16))
        else:
            w.add_tensor(name, arr)
    for step in (w.write_header_to_file, w.write_kv_data_to_file, w.write_tensors_to_file):
        step()
    w.close()
    # A file the loader must refuse: a projector type it does not implement.
    bad = gguf.GGUFWriter(os.path.join(outdir, "mmproj_tiny_badproj.mmproj"), "clip")
    write_meta(bad, TINY, "mlp")
    for step in (bad.write_header_to_file, bad.write_kv_data_to_file, bad.write_tensors_to_file):
        step()
    bad.close()
    # Named .mmproj, not .gguf: the repository stores *.gguf in Git LFS and these stay plain files.
    ref = run_reference(path)
    ref.tofile(os.path.join(outdir, "mmproj_tiny_ref.f32"))


def main() -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("gguf")
    run.add_argument("out")
    tiny = sub.add_parser("tiny")
    tiny.add_argument("outdir")
    a = ap.parse_args()
    if a.cmd == "run":
        out = run_reference(a.gguf)
        out.tofile(a.out)
        print(f"wrote {out.shape[0]} x {out.shape[1]} floats to {a.out}")
    else:
        write_tiny(a.outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
