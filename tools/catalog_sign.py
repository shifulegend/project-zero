#!/usr/bin/env python3
"""Offline Ed25519 signing for the model catalogue (docs/CATALOG.md, section "Sign and publish").

Pure-Python RFC 8032 reference (section 6), because the standard library has no Ed25519. It is
slow (about a second per operation) and not constant time: use it on the maintainer's own machine
for a public file, never as a general signing library. The private key (a 32-byte seed, 64 hex
characters in a file) is never stored in this repository.

usage:
  catalog_sign.py keygen KEYFILE         write a new random seed (mode 0600); print the public key
  catalog_sign.py pubkey KEYFILE         print the public key as hex and as a C initializer
  catalog_sign.py sign KEYFILE FILE      write FILE.sig: the raw 64-byte signature of FILE's bytes
  catalog_sign.py verify PUBHEX FILE     check FILE against FILE.sig
"""

import argparse
import hashlib
import os
import pathlib
import sys

P = 2**255 - 19
L = 2**252 + 27742317777372353535851937790883648493
D = -121665 * pow(121666, P - 2, P) % P
SQRT_M1 = pow(2, (P - 1) // 4, P)
Point = tuple[int, int, int, int]


def sha512(data: bytes) -> bytes:
    """SHA-512 digest."""
    return hashlib.sha512(data).digest()


def add(p: Point, q: Point) -> Point:
    """Sum of two points in extended coordinates (RFC 8032 section 5.1.4)."""
    a = (p[1] - p[0]) * (q[1] - q[0]) % P
    b = (p[1] + p[0]) * (q[1] + q[0]) % P
    c = 2 * p[3] * q[3] * D % P
    d = 2 * p[2] * q[2] % P
    e, f, g, h = b - a, d - c, d + c, b + a
    return (e * f % P, g * h % P, f * g % P, e * h % P)


def mul(s: int, p: Point) -> Point:
    """Scalar multiple s * p by double and add."""
    q: Point = (0, 1, 1, 0)
    while s > 0:
        if s & 1:
            q = add(q, p)
        p = add(p, p)
        s >>= 1
    return q


def equal(p: Point, q: Point) -> bool:
    """True when two extended points are the same point."""
    return (p[0] * q[2] - q[0] * p[2]) % P == 0 and (p[1] * q[2] - q[1] * p[2]) % P == 0


def recover_x(y: int, sign: int) -> int | None:
    """The x of the curve point with this y and sign bit, or None when there is none."""
    if y >= P:
        return None
    x2 = (y * y - 1) * pow(D * y * y + 1, P - 2, P) % P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (P + 3) // 8, P)
    if (x * x - x2) % P != 0:
        x = x * SQRT_M1 % P
    if (x * x - x2) % P != 0:
        return None
    return P - x if (x & 1) != sign else x


G_Y = 4 * pow(5, P - 2, P) % P
G_X = recover_x(G_Y, 0)
assert G_X is not None
G: Point = (G_X, G_Y, 1, G_X * G_Y % P)


def compress(p: Point) -> bytes:
    """The 32-byte encoding of a point."""
    zinv = pow(p[2], P - 2, P)
    x, y = p[0] * zinv % P, p[1] * zinv % P
    return int.to_bytes(y | ((x & 1) << 255), 32, "little")


def decompress(s: bytes) -> Point | None:
    """The point a 32-byte encoding names, or None when it is not a curve point."""
    if len(s) != 32:
        return None
    y = int.from_bytes(s, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    x = recover_x(y, sign)
    return None if x is None else (x, y, 1, x * y % P)


def expand(seed: bytes) -> tuple[int, bytes]:
    """The clamped secret scalar and the nonce prefix of a 32-byte seed."""
    h = sha512(seed)
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a, h[32:]


def public_key(seed: bytes) -> bytes:
    """The 32-byte public key of a seed."""
    return compress(mul(expand(seed)[0], G))


def sign(seed: bytes, msg: bytes) -> bytes:
    """The 64-byte signature of msg under a seed."""
    a, prefix = expand(seed)
    pub = compress(mul(a, G))
    r = int.from_bytes(sha512(prefix + msg), "little") % L
    big_r = compress(mul(r, G))
    h = int.from_bytes(sha512(big_r + pub + msg), "little") % L
    return big_r + int.to_bytes((r + h * a) % L, 32, "little")


def verify(pub: bytes, msg: bytes, sig: bytes) -> bool:
    """True when sig is a valid signature of msg under pub."""
    a_pt = decompress(pub)
    r_pt = decompress(sig[:32]) if len(sig) == 64 else None
    if a_pt is None or r_pt is None:
        return False
    s = int.from_bytes(sig[32:], "little")
    if s >= L:
        return False
    h = int.from_bytes(sha512(sig[:32] + pub + msg), "little") % L
    return equal(mul(s, G), add(r_pt, mul(h, a_pt)))


def read_seed(path: str) -> bytes:
    """The seed stored as 64 hex characters in a file."""
    text = pathlib.Path(path).read_text(encoding="utf-8").strip()
    seed = bytes.fromhex(text)
    if len(seed) != 32:
        raise SystemExit(f"{path}: expected 64 hex characters (a 32-byte seed)")
    return seed


def c_initializer(pub: bytes) -> str:
    """The public key as the C array body the verifier embeds (src/catalog/catalog_keys.c)."""
    return ", ".join(f"0x{b:02x}" for b in pub)


def cmd_keygen(args: argparse.Namespace) -> int:
    """Writes a new random seed to a new file readable only by its owner."""
    seed = os.urandom(32)
    fd = os.open(args.keyfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(seed.hex() + "\n")
    print(f"public key: {public_key(seed).hex()}")
    return 0


def cmd_pubkey(args: argparse.Namespace) -> int:
    """Prints the public key of a seed file."""
    pub = public_key(read_seed(args.keyfile))
    print(pub.hex())
    print(c_initializer(pub))
    return 0


def cmd_sign(args: argparse.Namespace) -> int:
    """Writes FILE.sig for FILE."""
    data = pathlib.Path(args.file).read_bytes()
    sig = sign(read_seed(args.keyfile), data)
    pathlib.Path(args.file + ".sig").write_bytes(sig)
    print(f"wrote {args.file}.sig ({len(sig)} bytes)")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    """Checks FILE against FILE.sig under a public key."""
    data = pathlib.Path(args.file).read_bytes()
    sig = pathlib.Path(args.file + ".sig").read_bytes()
    ok = verify(bytes.fromhex(args.pubhex), data, sig)
    print("signature OK" if ok else "signature INVALID")
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    """Runs one sub-command."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn, params in (
        ("keygen", cmd_keygen, ["keyfile"]),
        ("pubkey", cmd_pubkey, ["keyfile"]),
        ("sign", cmd_sign, ["keyfile", "file"]),
        ("verify", cmd_verify, ["pubhex", "file"]),
    ):
        p = sub.add_parser(name)
        for a in params:
            p.add_argument(a)
        p.set_defaults(fn=fn)
    args = ap.parse_args(argv)
    rc: int = args.fn(args)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
