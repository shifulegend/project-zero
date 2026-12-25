#!/usr/bin/env python3
"""Builds catalog/catalog.json (manifest schema 1) from catalog/seeds.toml and Hugging Face.

For every seed model it reads the repo's file list (size and LFS sha256), downloads only the GGUF
header of each chosen file with an HTTP Range request, and takes the architecture, parameter count,
context length and tensor types from that header. The quant label comes from the seed and is
checked against the tensor types (a file name can lie). Stdlib only; docs/CATALOG.md has the
workflow.

usage: tools/catalog_gen.py [--seeds catalog/seeds.toml] [--out catalog/catalog.json]
                            [--offline-fixtures DIR] [--token TOKEN] [--now ISO8601]
"""

import argparse
import dataclasses
import datetime
import json
import math
import os
import pathlib
import re
import struct
import sys
from typing import Any

import tomllib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from catalog_hub import HF, FixtureHub, GenError, HttpHub, Hub

ROOT = pathlib.Path(__file__).resolve().parent.parent
WINDOWS = [256 << 10, 1 << 20, 4 << 20, 16 << 20]  # header probe sizes, doubling-ish
EXPIRY_DAYS = 31
KV_CTX = 4096  # tokens of f16 KV cache counted into min_ram_gb
MARGIN_BYTES = 300_000_000  # runtime buffers, tokenizer, OS; 2026-12-25 chosen with the design
TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
    17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
    23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 36: "I2_S", 42: "Q2_0",
}  # fmt: skip
SCALARS = {  # GGUF value type -> struct format
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q",
    12: "<d",
}  # fmt: skip
KEEP_SUFFIXES = (
    ".context_length", ".block_count", ".attention.head_count", ".attention.head_count_kv",
    ".embedding_length", ".attention.key_length",
)  # fmt: skip


class ShortBuffer(Exception):
    """The GGUF header probe ended before the header did; ask for a bigger window."""


@dataclasses.dataclass
class Header:
    """What the generator needs from a GGUF header."""

    meta: dict[str, Any]  # keys kept by KEEP_SUFFIXES plus general.* scalars; JSON-like values
    types: dict[int, int]  # tensor type id -> element count over tensors with two or more dims
    params: int  # element count of every tensor


# ---------------------------------------------------------------- GGUF header parser


class Reader:
    """Sequential little-endian reader over a byte window; raises ShortBuffer past its end."""

    def __init__(self, buf: bytes) -> None:
        """Wraps `buf` with the cursor at 0."""
        self.buf, self.pos = buf, 0

    def take(self, n: int) -> bytes:
        """Returns the next `n` bytes and advances."""
        if n < 0 or self.pos + n > len(self.buf):
            raise ShortBuffer
        out = self.buf[self.pos : self.pos + n]
        self.pos += n
        return out

    def num(self, fmt: str) -> Any:  # int, float or bool depending on fmt
        """Reads one struct-format scalar."""
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        """Reads a length-prefixed UTF-8 string."""
        return self.take(self.num("<Q")).decode("utf-8", "replace")


def read_value(r: Reader, vtype: int, keep: bool) -> Any:  # GGUF values are dynamic
    """Reads one metadata value; arrays of scalars are kept only when `keep` (short ones)."""
    if vtype in SCALARS:
        return r.num(SCALARS[vtype])
    if vtype == 8:
        return r.string()
    if vtype != 9:
        raise GenError(f"unknown GGUF value type {vtype}")
    etype, count = r.num("<I"), r.num("<Q")
    if etype == 8:
        for _ in range(count):
            r.string()
        return None
    if etype not in SCALARS:
        raise GenError(f"unsupported GGUF array element type {etype}")
    raw = r.take(count * struct.calcsize(SCALARS[etype]))
    if not keep or count > 4096:
        return None
    return list(struct.unpack(f"<{count}{SCALARS[etype][1:]}", raw))


def keep_key(key: str) -> bool:
    """True for the metadata keys the generator uses."""
    return key.startswith("general.") or key.endswith(KEEP_SUFFIXES)


def read_tensors(r: Reader, count: int) -> tuple[dict[int, int], int]:
    """Reads the tensor infos; returns (type -> elements of 2D+ tensors, total elements)."""
    types: dict[int, int] = {}
    total = 0
    for _ in range(count):
        r.string()
        dims = [r.num("<Q") for _ in range(r.num("<I"))]
        ttype = r.num("<I")
        r.take(8)  # data offset
        n = math.prod(dims)
        total += n
        if len(dims) >= 2:
            types[ttype] = types.get(ttype, 0) + n
    return types, total


def parse_header(buf: bytes) -> Header:
    """Parses a GGUF v2/v3 header from `buf`; raises ShortBuffer when it is cut off."""
    r = Reader(buf)
    if r.take(4) != b"GGUF":
        raise GenError("not a GGUF file")
    if r.num("<I") not in (2, 3):
        raise GenError("unsupported GGUF version")
    n_tensors, n_kv = r.num("<Q"), r.num("<Q")
    meta: dict[str, Any] = {}
    for _ in range(n_kv):
        key, vtype = r.string(), r.num("<I")
        value = read_value(r, vtype, keep_key(key))
        if keep_key(key):
            meta[key] = value
    types, total = read_tensors(r, n_tensors)
    return Header(meta, types, total)


def probe(hub: Hub, repo: str, rev: str, path: str) -> Header:
    """Reads a file's GGUF header with growing Range windows (256 KiB up to 16 MiB)."""
    for size in WINDOWS:
        buf = hub.head(repo, rev, path, size)
        try:
            return parse_header(buf)
        except ShortBuffer:
            if len(buf) < size:  # the whole file was read and it is still cut off
                break
    raise GenError(f"{repo}/{path}: GGUF header not found in the first {WINDOWS[-1]} bytes")


# ---------------------------------------------------------------- quants and sizes


def base_type(label: str) -> str:
    """Tensor type a quant label stands for: Q4_K_M -> Q4_K, Q8_0 -> Q8_0, I2_S -> I2_S."""
    label = label.upper()
    m = re.match(r"^(I?Q\d+_K)(_[SML])?$", label)
    return m.group(1) if m else label


def dominant(types: dict[int, int]) -> str:
    """Name of the tensor type that holds most weights."""
    if not types:
        return "F32"
    best = max(types, key=lambda t: types[t])
    return TYPE_NAMES.get(best, f"TYPE_{best}")


def check_quant(label: str, hdr: Header, where: str) -> None:
    """Fails when the tensors do not contain the type the quant label promises."""
    present = {TYPE_NAMES.get(t, f"TYPE_{t}") for t in hdr.types}
    want = base_type(label)
    if want not in present:
        raise GenError(
            f"{where}: label {label} promises {want} tensors but the file holds "
            f"{sorted(present)} (mostly {dominant(hdr.types)})"
        )


def max_of(v: Any) -> int:  # a header value: int, or a per-layer list
    """The number itself, or the largest entry of a per-layer list; 0 when absent."""
    if isinstance(v, list):
        return max(v, default=0)
    return int(v or 0)


def attention_shape(meta: dict[str, Any], arch: str) -> tuple[int, int, int]:
    """(attention layers, KV heads, head dim) from the header; zeros when unknown."""
    layers = int(meta.get(f"{arch}.block_count") or 0)
    heads = max_of(meta.get(f"{arch}.attention.head_count"))
    per_layer = meta.get(f"{arch}.attention.head_count_kv")
    if isinstance(per_layer, list):  # hybrid: one entry per layer, 0 where no attention
        layers = sum(1 for h in per_layer if h)
    kv_heads = max_of(per_layer) or heads
    emb = int(meta.get(f"{arch}.embedding_length") or 0)
    head_dim = int(meta.get(f"{arch}.attention.key_length") or 0) or (emb // heads if heads else 0)
    return layers, kv_heads, head_dim


def kv_bytes(meta: dict[str, Any], arch: str) -> int:
    """f16 KV cache bytes for KV_CTX tokens; 0 when the architecture has no attention keys."""
    layers, kv_heads, head_dim = attention_shape(meta, arch)
    ctx = min(KV_CTX, int(meta.get(f"{arch}.context_length") or KV_CTX))
    return 2 * layers * kv_heads * head_dim * 2 * ctx


def min_ram_gb(size: int, kv: int) -> float:
    """File bytes + KV estimate + margin, in GB (1e9), rounded up to 0.1."""
    return math.ceil((size + kv + MARGIN_BYTES) / 1e8) / 10


# ---------------------------------------------------------------- seeds and entries

SUPPORT = ("tested", "expected", "unknown")


def load_seeds(path: pathlib.Path) -> list[dict[str, Any]]:
    """Reads and validates the seed file; returns its families."""
    seeds = tomllib.loads(path.read_text(encoding="utf-8"))
    ids: set[str] = set()
    for fam in seeds.get("family", []):
        for key in ("id", "name", "vendor", "blurb"):
            if not fam.get(key):
                raise GenError(f"family {fam.get('id', '?')}: missing {key}")
        for mod in fam.get("model", []):
            check_seed_model(mod, ids)
    if not seeds.get("family"):
        raise GenError("no [[family]] in the seeds")
    return list(seeds["family"])


def check_seed_model(mod: dict[str, Any], ids: set[str]) -> None:
    """Validates one [[family.model]] table and records its id in `ids`."""
    mid = mod.get("id", "?")
    for key in ("id", "name", "repo", "quants", "recommended", "support"):
        if not mod.get(key):
            raise GenError(f"model {mid}: missing {key}")
    if mid in ids:
        raise GenError(f"duplicate model id {mid}")
    ids.add(mid)
    if mod["support"] not in SUPPORT:
        raise GenError(f"model {mid}: support must be one of {SUPPORT}")
    if mod["recommended"] not in mod["quants"]:
        raise GenError(f"model {mid}: recommended is not in quants")


def pick_file(tree: list[dict[str, Any]], quant: str, where: str) -> dict[str, Any]:
    """The one root .gguf whose name ends in the quant label (case-insensitive)."""
    pat = re.compile(rf"(^|[-._]){re.escape(quant)}\.gguf$", re.IGNORECASE)
    hits = [e for e in tree if e.get("type") == "file" and pat.search(e["path"])]
    hits = [e for e in hits if not re.search(r"mmproj|-mtp", e["path"], re.IGNORECASE)]
    if len(hits) != 1:
        raise GenError(f"{where}: quant {quant} matches {len(hits)} files, expected 1")
    return hits[0]


def license_of(info: dict[str, Any], mod: dict[str, Any], repo: str) -> dict[str, str]:
    """Licence record: the seed override, else the Hub's cardData (`other` -> license_name)."""
    if "license" in mod:
        return {"spdx": mod["license"]["spdx"], "url": mod["license"]["url"]}
    card = info.get("cardData") or {}
    spdx = card.get("license")
    if spdx == "other":
        spdx = card.get("license_name")
    if not spdx:
        raise GenError(f"{repo}: no licence on the Hub; add `license` to the seed")
    return {"spdx": str(spdx), "url": card.get("license_link") or f"{HF}/{repo}"}


def variant(
    hub: Hub, repo: str, rev: str, tree: list[dict[str, Any]], quant: str
) -> tuple[dict[str, Any], Header]:
    """(variant dict, Header) for one quant of a repo."""
    where = f"{repo}:{quant}"
    entry = pick_file(tree, quant, where)
    sha = (entry.get("lfs") or {}).get("oid", "")
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise GenError(f"{where}: {entry['path']} has no LFS sha256")
    hdr = probe(hub, repo, rev, entry["path"])
    check_quant(quant, hdr, where)
    arch = hdr.meta.get("general.architecture", "")
    size = int(entry["size"])
    ram = min_ram_gb(size, kv_bytes(hdr.meta, arch))
    var = {"quant": quant, "file": entry["path"], "bytes": size, "sha256": sha, "min_ram_gb": ram}
    return var, hdr


def build_model(hub: Hub, mod: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """(manifest model entry, architecture) for one seed model."""
    repo = mod["repo"]
    info = hub.model_info(repo)
    rev = info.get("sha", "")
    if not re.fullmatch(r"[0-9a-f]{40}", rev):
        raise GenError(f"{repo}: the Hub gave no commit sha")
    tree = hub.tree(repo, rev)
    variants, hdrs = [], []
    for quant in mod["quants"]:
        var, hdr = variant(hub, repo, rev, tree, quant)
        var["recommended"] = quant == mod["recommended"]
        variants.append(var)
        hdrs.append(hdr)
    meta = hdrs[0].meta
    arch = str(meta.get("general.architecture", ""))
    ctx = mod.get("context_length") or meta.get(f"{arch}.context_length") or 0
    params = int(meta.get("general.parameter_count") or hdrs[0].params)
    entry = {
        "id": mod["id"], "name": mod["name"], "params": params, "context_length": int(ctx),
        "tags": list(mod.get("tags", [])), "license": license_of(info, mod, repo),
        "gated": bool(info.get("gated")), "support": mod["support"],
        "source": {"repo": repo, "revision": rev}, "variants": variants,
    }  # fmt: skip
    return entry, arch


def build_catalog(
    hub: Hub, families: list[dict[str, Any]], version: int, now: datetime.datetime
) -> dict[str, Any]:
    """The whole manifest document."""
    fams = []
    for fam in families:
        models, arch = [], ""
        for mod in fam.get("model", []):
            entry, march = build_model(hub, mod)
            models.append(entry)
            arch = arch or march
        fams.append(
            {k: fam[k] for k in ("id", "name", "vendor", "blurb")}
            | {"arch": arch, "models": models}
        )
    stamp = "%Y-%m-%dT%H:%M:%SZ"
    expires = now + datetime.timedelta(days=EXPIRY_DAYS)
    return {
        "schema": 1, "catalog_version": version, "generated_at": now.strftime(stamp),
        "expires_at": expires.strftime(stamp), "families": fams,
    }  # fmt: skip


def next_version(out: pathlib.Path) -> int:
    """catalog_version of the file already at `out`, plus one (1 when there is none)."""
    try:
        return int(json.loads(out.read_text(encoding="utf-8"))["catalog_version"]) + 1
    except (OSError, ValueError, KeyError, TypeError):
        return 1


def parse_now(text: str) -> datetime.datetime:
    """`--now` value (or the current time) as an aware UTC datetime, seconds precision."""
    if not text:
        return datetime.datetime.now(datetime.UTC).replace(microsecond=0)
    return datetime.datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(datetime.UTC)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    ap = argparse.ArgumentParser(description="Generate catalog/catalog.json")
    ap.add_argument("--seeds", type=pathlib.Path, default=ROOT / "catalog" / "seeds.toml")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "catalog" / "catalog.json")
    ap.add_argument("--offline-fixtures", type=pathlib.Path, help="read canned Hub answers")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN", ""), help="default: $HF_TOKEN")
    ap.add_argument("--now", default="", help="generation time, ISO 8601 (tests)")
    args = ap.parse_args(argv)
    hub: Hub = FixtureHub(args.offline_fixtures) if args.offline_fixtures else HttpHub(args.token)
    try:
        doc = build_catalog(
            hub, load_seeds(args.seeds), next_version(args.out), parse_now(args.now)
        )
    except (GenError, OSError, ValueError) as err:
        print(f"catalog_gen: {err}", file=sys.stderr)
        return 1
    args.out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out} (catalog_version {doc['catalog_version']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
