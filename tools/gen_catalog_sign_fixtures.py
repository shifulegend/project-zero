#!/usr/bin/env python3
"""Writes tests/fixtures/catalog_sign/: signed catalogue manifests for the refresh tests.

The two key pairs are TEST KEYS ONLY: their seeds are the SHA-256 of a fixed label, so anyone can
recompute them. The production private key is never in this repository (docs/CATALOG.md). Ed25519
signatures are deterministic, so running this again must reproduce the committed files byte for byte
(tools/test_catalog_sign.py checks that).

usage: tools/gen_catalog_sign_fixtures.py [--relative] [OUTDIR]

--relative dates the manifests from today (valid for 30 days; the "expired" one ended yesterday),
for tests that run against the real clock (tests/e2e_catalog_refresh.sh). The committed fixtures
use fixed dates and are what the unit tests (which inject the clock) read.
"""

import datetime
import hashlib
import json
import pathlib
import sys
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import catalog_sign as cs

DEFAULT_OUT = pathlib.Path(__file__).resolve().parent.parent / "tests/fixtures/catalog_sign"
SHA = "0123456789abcdef" * 4


def seed(label: str) -> bytes:
    """The 32-byte TEST seed named by a label."""
    return hashlib.sha256(label.encode()).digest()


def manifest(
    version: int, expires: str, schema: int = 1, generated: str = "2027-01-01T00:00:00Z"
) -> dict[str, Any]:
    """A small valid manifest (one family, one model, one file)."""
    variant = {"quant": "Q4_K_M", "file": "m-Q4_K_M.gguf", "bytes": 1000000000, "sha256": SHA}
    model = {
        "id": "test-model", "name": "Test Model", "params": 1000000000, "context_length": 4096,
        "tags": ["chat"], "license": {"spdx": "mit", "url": "https://example.org/mit"},
        "gated": False, "support": "tested",
        "source": {"repo": "acme/test-GGUF", "revision": "main"},
        "variants": [{**variant, "min_ram_gb": 2.0, "recommended": True}],
    }  # fmt: skip
    family = {"id": "test", "name": "Test", "vendor": "Acme", "blurb": "A test family.",
              "arch": "llama", "models": [model]}  # fmt: skip
    return {"schema": schema, "catalog_version": version, "generated_at": generated,
            "expires_at": expires, "families": [family]}  # fmt: skip


def stamp(days: int) -> str:
    """An RFC 3339 UTC time `days` from now, at midnight."""
    day = datetime.datetime.now(datetime.timezone.utc).date() + datetime.timedelta(days=days)
    return f"{day.isoformat()}T00:00:00Z"


def files(relative: bool = False) -> dict[str, bytes]:
    """File name to bytes for every fixture (dated from today with `relative`)."""
    gen, live, dead = (stamp(-1), stamp(30), stamp(-1)) if relative else (
        "2027-01-01T00:00:00Z", "2027-02-20T00:00:00Z", "2026-12-30T00:00:00Z")  # fmt: skip
    k1, k2 = seed("pz-catalog-test-key-1"), seed("pz-catalog-test-key-2")
    texts = {
        "v5.json": (json.dumps(manifest(5, live, generated=gen)), k1),
        "v6_key2.json": (json.dumps(manifest(6, live, generated=gen)), k2),
        "v2.json": (json.dumps(manifest(2, live, generated=gen)), k1),
        "expired.json": (
            json.dumps(manifest(7, dead, generated=stamp(-10) if relative else gen)),
            k1,
        ),
        "schema2.json": (json.dumps(manifest(8, live, schema=2, generated=gen)), k1),
        "garbage.json": ('{"schema":1,"catalog_version":9,', k1),
    }
    out: dict[str, bytes] = {
        "TEST_ONLY_key1.seed": (k1.hex() + "\n").encode(),
        "TEST_ONLY_key2.seed": (k2.hex() + "\n").encode(),
        "key1.pub": (cs.public_key(k1).hex() + "\n").encode(),
        "key2.pub": (cs.public_key(k2).hex() + "\n").encode(),
    }
    for name, (text, key) in texts.items():
        out[name] = text.encode()
        out[name + ".sig"] = cs.sign(key, text.encode())
    return out


def main(argv: list[str]) -> int:
    """Writes the fixtures into OUTDIR (default tests/fixtures/catalog_sign)."""
    relative = "--relative" in argv
    rest = [a for a in argv if a != "--relative"]
    outdir = pathlib.Path(rest[0]) if rest else DEFAULT_OUT
    outdir.mkdir(parents=True, exist_ok=True)
    out = files(relative)
    for name, data in out.items():
        (outdir / name).write_bytes(data)
    print(f"wrote {len(out)} files to {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
