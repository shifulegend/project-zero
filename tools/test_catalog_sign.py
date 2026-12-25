"""Tests for tools/catalog_sign.py: RFC 8032 section 7.1 vectors, bad signatures, the CLI."""

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import catalog_sign as cs
import gen_catalog_sign_fixtures as gen

# (secret seed, public key, message, signature): RFC 8032 section 7.1, TEST 1, 2, 3, SHA(abc).
VECTORS = [
    (
        "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        "",
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e3970"
        "1cf9b46bd25bf5f0595bbe24655141438e7a100b",
    ),
    (
        "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
        "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
        "72",
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613"
        "d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
    ),
    (
        "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
        "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
        "af82",
        "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760"
        "984dc6594a7c15e9716ed28dc027beceea1ec40a",
    ),
    (
        "833fe62409237b9d62ec77587520911e9a759cec1d19755b7da901b96dca3d42",
        "ec172b93ad5e563bf4932c70e1245034c35467ef2efd4d64ebf819683467e2bf",
        "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23"
        "a3feebbd454d4423643ce80e2a9ac94fa54ca49f",
        "dc2a4459e7369633a52b1bf277839a00201009a3efbf3ecb69bea2186c26b58909351fc9ac90b3ecfdfbc7c6"
        "6431e0303dca179c138ac17ad9bef1177331a704",
    ),
]
FIXTURES = pathlib.Path(__file__).resolve().parent.parent / "tests/fixtures/catalog_sign"


class VectorTests(unittest.TestCase):
    """The reference implementation against the RFC."""

    def test_public_key_and_signature_match(self) -> None:
        """Each vector reproduces the RFC's key and signature, and verifies."""
        for seed, pub, msg, sig in VECTORS:
            s, m = bytes.fromhex(seed), bytes.fromhex(msg)
            self.assertEqual(cs.public_key(s).hex(), pub)
            self.assertEqual(cs.sign(s, m).hex(), sig)
            self.assertTrue(cs.verify(bytes.fromhex(pub), m, bytes.fromhex(sig)))

    def test_bit_flips_fail(self) -> None:
        """A flipped bit in the message, the signature or the key never verifies."""
        _, pub, msg, sig = VECTORS[1]
        p, m, g = bytes.fromhex(pub), bytes.fromhex(msg), bytes.fromhex(sig)
        self.assertFalse(cs.verify(p, m + b"x", g))
        for i in range(0, 64 * 8, 5):
            bad = bytearray(g)
            bad[i // 8] ^= 1 << (i % 8)
            self.assertFalse(cs.verify(p, m, bytes(bad)), i)
        bad_key = bytearray(p)
        bad_key[3] ^= 4
        self.assertFalse(cs.verify(bytes(bad_key), m, g))

    def test_noncanonical_s_and_short_signature_fail(self) -> None:
        """S + L and a truncated signature are refused."""
        _, pub, msg, sig = VECTORS[0]
        p, m, g = bytes.fromhex(pub), bytes.fromhex(msg), bytes.fromhex(sig)
        s = int.from_bytes(g[32:], "little") + cs.L
        self.assertFalse(cs.verify(p, m, g[:32] + s.to_bytes(32, "little")))
        self.assertFalse(cs.verify(p, m, g[:63]))


class FixtureTests(unittest.TestCase):
    """The signed files the C tests read."""

    def test_committed_fixtures_are_reproducible(self) -> None:
        """Re-signing gives the committed bytes (Ed25519 is deterministic)."""
        for name, data in gen.files().items():
            self.assertEqual((FIXTURES / name).read_bytes(), data, name)

    def test_fixture_signatures_verify_under_their_keys(self) -> None:
        """v5 verifies under key 1 only; the key-2 manifest under key 2 only."""
        k1 = bytes.fromhex((FIXTURES / "key1.pub").read_text(encoding="utf-8"))
        k2 = bytes.fromhex((FIXTURES / "key2.pub").read_text(encoding="utf-8"))
        v5, s5 = (FIXTURES / "v5.json").read_bytes(), (FIXTURES / "v5.json.sig").read_bytes()
        v6, s6 = (
            (FIXTURES / "v6_key2.json").read_bytes(),
            (FIXTURES / "v6_key2.json.sig").read_bytes(),
        )
        self.assertTrue(cs.verify(k1, v5, s5))
        self.assertFalse(cs.verify(k2, v5, s5))
        self.assertTrue(cs.verify(k2, v6, s6))
        self.assertFalse(cs.verify(k1, v6, s6))


class CliTests(unittest.TestCase):
    """keygen, pubkey, sign and verify through main()."""

    def test_sign_then_verify_round_trip(self) -> None:
        """A generated key signs a file and the signature verifies; a changed file does not."""
        with tempfile.TemporaryDirectory() as d:
            key, doc = f"{d}/k.seed", f"{d}/catalog.json"
            pathlib.Path(doc).write_bytes(b'{"schema":1}')
            self.assertEqual(cs.main(["keygen", key]), 0)
            self.assertEqual(pathlib.Path(key).stat().st_mode & 0o777, 0o600)
            self.assertEqual(cs.main(["sign", key, doc]), 0)
            sig = pathlib.Path(doc + ".sig").read_bytes()
            self.assertEqual(len(sig), 64)
            pub = cs.public_key(cs.read_seed(key)).hex()
            self.assertEqual(cs.main(["verify", pub, doc]), 0)
            pathlib.Path(doc).write_bytes(b'{"schema":2}')
            self.assertEqual(cs.main(["verify", pub, doc]), 1)

    def test_keygen_refuses_to_overwrite(self) -> None:
        """An existing key file is never replaced."""
        with tempfile.TemporaryDirectory() as d:
            key = f"{d}/k.seed"
            self.assertEqual(cs.main(["keygen", key]), 0)
            with self.assertRaises(FileExistsError):
                cs.main(["keygen", key])


if __name__ == "__main__":
    unittest.main()
