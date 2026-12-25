"""Tests for tools/catalog_gen.py and tools/catalog_hub.py (canned Hub answers, no network)."""

import datetime
import io
import json
import pathlib
import struct
import sys
import tempfile
import unittest
import urllib.error
from email.message import Message
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import catalog_gen as g
import catalog_hub as h

FIX = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "catalog_gen"
NOW = datetime.datetime(2026, 12, 25, tzinfo=datetime.UTC)


def gguf_string(text: str) -> bytes:
    """A GGUF length-prefixed string."""
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def tiny_gguf(pad_strings: int = 0) -> bytes:
    """A GGUF header with one llama tensor of Q8_0; `pad_strings` grows the vocab array."""
    kv = gguf_string("general.architecture") + struct.pack("<I", 8) + gguf_string("llama")
    toks = struct.pack("<IQ", 8, pad_strings) + b"".join(
        gguf_string("x" * 20) for _ in range(pad_strings)
    )
    kv += gguf_string("tokenizer.ggml.tokens") + struct.pack("<I", 9) + toks
    tensor = gguf_string("w") + struct.pack("<I", 2) + struct.pack("<QQ", 8, 8)
    tensor += struct.pack("<IQ", 8, 0)
    return b"GGUF" + struct.pack("<IQQ", 3, 1, 2) + kv + tensor


class StubHub:
    """A Hub whose file is one byte string, counting the windows asked for."""

    def __init__(self, data: bytes) -> None:
        """`data` is the whole file."""
        self.data = data
        self.sizes: list[int] = []

    def model_info(self, repo: str) -> dict[str, Any]:
        """Unused by the probe."""
        return {}

    def tree(self, repo: str, rev: str) -> list[dict[str, Any]]:
        """Unused by the probe."""
        return []

    def head(self, repo: str, rev: str, path: str, size: int) -> bytes:
        """The first `size` bytes, like a Range request."""
        self.sizes.append(size)
        return self.data[:size]


class ParserTest(unittest.TestCase):
    """GGUF header parser and probe windows."""

    def test_parses_fixture_header(self) -> None:
        """Architecture, types and parameter count come from the header."""
        hdr = g.parse_header((FIX / "acme__tiny-GGUF" / "tiny-Q4_K_M.gguf.head").read_bytes())
        self.assertEqual(hdr.meta["general.architecture"], "llama")
        self.assertEqual(hdr.meta["llama.context_length"], 2048)
        self.assertEqual(set(hdr.types), {12, 14})
        self.assertEqual(hdr.params, 64 * (64 + 128 + 192) + 64)

    def test_short_buffer_and_bad_magic(self) -> None:
        """A cut-off header asks for more; a non-GGUF file is refused."""
        data = tiny_gguf()
        with self.assertRaises(g.ShortBuffer):
            g.parse_header(data[:-3])
        with self.assertRaises(h.GenError):
            g.parse_header(b"NOPE" + data[4:])

    def test_probe_doubles_the_window(self) -> None:
        """A 600 KiB header needs the 1 MiB window after the 256 KiB one fails."""
        hub = StubHub(tiny_gguf(pad_strings=20000))
        self.assertGreater(len(hub.data), 256 << 10)
        hdr = g.probe(hub, "a/b", "main", "f.gguf")
        self.assertEqual(hdr.meta["general.architecture"], "llama")
        self.assertEqual(hub.sizes, [256 << 10, 1 << 20])

    def test_probe_gives_up_on_a_truncated_file(self) -> None:
        """A file that ends inside its header is an error, not a loop."""
        with self.assertRaises(h.GenError):
            g.probe(StubHub(tiny_gguf()[:-3]), "a/b", "main", "f.gguf")


class DerivationTest(unittest.TestCase):
    """Quant label checks and the RAM estimate."""

    def test_base_type(self) -> None:
        """K-quant mixes map to their main type, others to themselves."""
        self.assertEqual(g.base_type("Q4_K_M"), "Q4_K")
        self.assertEqual(g.base_type("q2_k"), "Q2_K")
        self.assertEqual(g.base_type("Q8_0"), "Q8_0")
        self.assertEqual(g.base_type("I2_S"), "I2_S")

    def test_name_that_lies_is_refused(self) -> None:
        """A file called Q4_0 that holds Q8_0 tensors fails the check."""
        hdr = g.parse_header((FIX / "acme__tiny-GGUF" / "tiny-Q4_0.gguf.head").read_bytes())
        with self.assertRaisesRegex(h.GenError, "promises Q4_0"):
            g.check_quant("Q4_0", hdr, "x")
        g.check_quant("Q8_0", hdr, "x")

    def test_min_ram_gb_matches_the_design_example(self) -> None:
        """SmolLM2 1.7B Q4_K_M (24 layers, 32 KV heads of 64) is 2.2 GB."""
        meta = {
            "llama.block_count": 24, "llama.attention.head_count": 32,
            "llama.attention.head_count_kv": 32, "llama.embedding_length": 2048,
            "llama.context_length": 8192,
        }  # fmt: skip
        self.assertEqual(g.min_ram_gb(1055609856, g.kv_bytes(meta, "llama")), 2.2)

    def test_kv_of_hybrid_and_attention_free_models(self) -> None:
        """Per-layer head lists count attention layers only; no keys means no KV."""
        meta = {"q.block_count": 8, "q.attention.head_count_kv": [0, 0, 0, 4] * 2,
                "q.attention.head_count": 8, "q.embedding_length": 64}  # fmt: skip
        self.assertEqual(g.kv_bytes(meta, "q"), 2 * 2 * 4 * 8 * 2 * g.KV_CTX)
        self.assertEqual(g.kv_bytes({}, "mamba"), 0)


class BuildTest(unittest.TestCase):
    """The whole pipeline against canned Hub answers."""

    def test_golden_manifest(self) -> None:
        """Seeds + fixtures give exactly expected.json (key order included)."""
        fams = g.load_seeds(FIX / "seeds.toml")
        doc = g.build_catalog(h.FixtureHub(FIX), fams, 1, NOW)
        want = (FIX / "expected.json").read_text(encoding="utf-8")
        self.assertEqual(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", want)

    def test_other_licence_gated_and_mmproj_skipped(self) -> None:
        """`other` takes license_name; gated is a bool; mmproj files never match."""
        doc = json.loads((FIX / "expected.json").read_text(encoding="utf-8"))
        other = doc["families"][1]["models"][0]
        self.assertEqual(
            other["license"], {"spdx": "acme-license", "url": "https://example.com/license"}
        )
        self.assertIs(other["gated"], True)
        tree = json.loads((FIX / "acme__tiny-GGUF" / "tree.json").read_text(encoding="utf-8"))
        self.assertEqual(g.pick_file(tree, "Q8_0", "x")["path"], "tiny-Q8_0.gguf")

    def test_missing_quant_and_bad_seed(self) -> None:
        """An unmatched quant and a recommended quant outside the list are errors."""
        with self.assertRaises(h.GenError):
            g.pick_file([], "Q8_0", "x")
        bad = {"id": "m", "name": "M", "repo": "a/b", "quants": ["Q8_0"], "recommended": "Q4_0",
               "support": "tested"}  # fmt: skip
        with self.assertRaises(h.GenError):
            g.check_seed_model(bad, set())

    def test_main_writes_file_and_bumps_version(self) -> None:
        """A second run over the same output file bumps catalog_version."""
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "c.json"
            args = ["--seeds", str(FIX / "seeds.toml"), "--offline-fixtures", str(FIX)]
            args += ["--out", str(out), "--now", "2026-12-25T00:00:00Z"]
            self.assertEqual(g.main(args), 0)
            self.assertEqual(g.main(args), 0)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["catalog_version"], 2)

    def test_main_reports_error(self) -> None:
        """A missing fixture directory exits 1 instead of a traceback."""
        with tempfile.TemporaryDirectory() as tmp:
            args = ["--seeds", str(FIX / "seeds.toml"), "--offline-fixtures", tmp]
            self.assertEqual(g.main(args + ["--out", str(pathlib.Path(tmp) / "c.json")]), 1)


class FakeResponse:
    """A urlopen result that works as a context manager."""

    def __init__(self, body: bytes) -> None:
        """`body` is what read() returns."""
        self.body = body

    def __enter__(self) -> "FakeResponse":
        """Context-manager entry."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Context-manager exit."""

    def read(self, n: int = -1) -> bytes:
        """The body (or its first `n` bytes)."""
        return self.body if n < 0 else self.body[:n]


class FakeOpener:
    """An opener that plays a script of responses and records each hop's headers."""

    def __init__(self, script: list[Any]) -> None:
        """Each entry is a body (bytes) or an HTTPError to raise."""
        self.script = script
        self.addheaders: list[tuple[str, str]] = []
        self.seen: list[tuple[str, dict[str, str]]] = []

    def open(self, fullurl: str, data: None = None, timeout: float | None = None) -> FakeResponse:
        """Pops the next scripted answer."""
        self.seen.append((fullurl, dict(self.addheaders)))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return FakeResponse(item)


def http_error(code: int, **headers: str) -> urllib.error.HTTPError:
    """An HTTPError carrying `headers`."""
    msg = Message()
    for k, v in headers.items():
        msg[k.replace("_", "-")] = v
    return urllib.error.HTTPError("https://huggingface.co/x", code, "x", msg, io.BytesIO(b""))


class HttpHubTest(unittest.TestCase):
    """The HTTPS client: back-off, redirects and the token."""

    def hub(self, script: list[Any]) -> tuple[h.HttpHub, FakeOpener, list[float]]:
        """An HttpHub wired to a scripted opener and a recording sleep."""
        slept: list[float] = []
        hub = h.HttpHub("secret", sleep=slept.append)
        opener = FakeOpener(script)
        hub.opener = opener
        return hub, opener, slept

    def test_429_waits_for_ratelimit_t(self) -> None:
        """A 429 with `RateLimit: "api";r=0;t=7` sleeps 8 s and retries."""
        hub, _, slept = self.hub([http_error(429, RateLimit='"api";r=0;t=7'), b"{}"])
        self.assertEqual(hub.model_info("a/b"), {})
        self.assertEqual(slept, [8.0])

    def test_retry_after_and_backoff(self) -> None:
        """Retry-After is honoured; without a header the wait doubles."""
        hub, _, slept = self.hub([http_error(429, Retry_After="3"), http_error(503), b"{}"])
        hub.model_info("a/b")
        self.assertEqual(slept, [3.0, 2.0])

    def test_gives_up_after_max_retries(self) -> None:
        """Endless 429s end in a GenError."""
        hub, _, _ = self.hub([http_error(429)] * h.MAX_RETRIES)
        with self.assertRaises(h.GenError):
            hub.model_info("a/b")

    def test_redirect_keeps_range_and_drops_token(self) -> None:
        """The CDN hop gets Range but not Authorization."""
        cdn = "https://cdn.example.net/blob"
        hub, opener, _ = self.hub([http_error(302, Location=cdn), b"GGUFxxxx"])
        self.assertEqual(hub.head("a/b", "main", "f.gguf", 4), b"GGUF")
        (first, h1), (second, h2) = opener.seen
        self.assertIn("Authorization", h1)
        self.assertEqual(second, cdn)
        self.assertNotIn("Authorization", h2)
        self.assertEqual(h2["Range"], "bytes=0-3")

    def test_refuses_plain_http(self) -> None:
        """Only https URLs are fetched."""
        hub, _, _ = self.hub([])
        with self.assertRaises(h.GenError):
            hub.get("http://huggingface.co/api/models/a/b")


if __name__ == "__main__":
    unittest.main()
