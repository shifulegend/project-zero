"""Tests for tools/check_catalog.py."""

import copy
import datetime
import json
import pathlib
import sys
import tempfile
import unittest
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import check_catalog as c

FIX = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "catalog_gen"
NOW = datetime.datetime(2026, 12, 25, tzinfo=datetime.UTC)


def good() -> dict[str, Any]:
    """A fresh copy of the valid fixture catalog."""
    doc: dict[str, Any] = json.loads((FIX / "expected.json").read_text(encoding="utf-8"))
    return copy.deepcopy(doc)


def model(doc: dict[str, Any]) -> dict[str, Any]:
    """The first model of the first family."""
    first: dict[str, Any] = doc["families"][0]["models"][0]
    return first


class ValidTest(unittest.TestCase):
    """What passes."""

    def test_fixture_catalog_is_valid(self) -> None:
        """The generator's fixture output passes."""
        self.assertEqual(c.validate(good(), NOW), [])

    def test_committed_catalog_is_valid(self) -> None:
        """catalog/catalog.json passes now plus 7 days of its own validity left at generation."""
        path = pathlib.Path(__file__).resolve().parent.parent / "catalog" / "catalog.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        gen = c.parse_stamp(doc["generated_at"], "generated_at", [])
        assert gen is not None
        self.assertEqual(c.validate(doc, gen), [])


class RejectTest(unittest.TestCase):
    """Each rule fails on its own."""

    def errors(self, doc: dict[str, Any]) -> str:
        """All error text joined, for substring checks."""
        return "\n".join(c.validate(doc, NOW))

    def test_top_level(self) -> None:
        """Schema and version values; unknown and missing keys."""
        d = good()
        d["schema"] = 2
        d["catalog_version"] = 0
        text = self.errors(d)
        self.assertIn("schema: must be 1", text)
        self.assertIn("catalog_version", text)
        d = good()
        d["extra"] = 1
        del d["families"]
        text = self.errors(d)
        self.assertIn("unknown key extra", text)
        self.assertIn("missing key families", text)
        self.assertEqual(c.validate([], NOW), ["catalog: must be an object"])

    def test_expiry_must_be_a_week_away(self) -> None:
        """6 days left fails, expiry before generation fails, a bad stamp fails."""
        d = good()
        d["expires_at"] = "2026-12-31T00:00:00Z"
        self.assertIn("at least 7 days", self.errors(d))
        d["expires_at"] = "2026-12-24T00:00:00Z"
        self.assertIn("after generated_at", self.errors(d))
        d["generated_at"] = "yesterday"
        self.assertIn("generated_at: must look like", self.errors(d))

    def test_ids_unique_and_shaped(self) -> None:
        """A duplicate or upper-case id is refused."""
        d = good()
        d["families"][1]["models"][0]["id"] = model(d)["id"]
        self.assertIn("duplicate id", self.errors(d))
        model(d)["id"] = "Bad Id"
        self.assertIn(".id: must match", self.errors(d))

    def test_exactly_one_recommended(self) -> None:
        """Zero and two recommended variants both fail."""
        d = good()
        for v in model(d)["variants"]:
            v["recommended"] = False
        self.assertIn("exactly one variant", self.errors(d))
        for v in model(d)["variants"]:
            v["recommended"] = True
        self.assertIn("exactly one variant", self.errors(d))

    def test_file_names_have_no_path_separators(self) -> None:
        """Slashes, backslashes, dots-dots and a wrong suffix fail."""
        for bad in ("a/b.gguf", "a\\b.gguf", "..gguf", "model.bin", ".hidden.gguf"):
            d = good()
            model(d)["variants"][0]["file"] = bad
            self.assertIn("plain .gguf file name", self.errors(d), bad)

    def test_sizes_hashes_and_urls(self) -> None:
        """Zero bytes, a short or upper-case sha, http and non-string URLs fail."""
        d = good()
        v = model(d)["variants"][0]
        v["bytes"], v["sha256"], v["min_ram_gb"] = 0, "AB" * 32, 0
        model(d)["license"]["url"] = "http://example.com"
        model(d)["params"] = True
        text = self.errors(d)
        for want in (
            ".bytes",
            ".sha256",
            ".min_ram_gb",
            "license.url: must be an https",
            ".params",
        ):
            self.assertIn(want, text)
        model(d)["license"]["url"] = 5
        self.assertIn("license.url", self.errors(d))

    def test_source_support_and_tags(self) -> None:
        """Bad repo, revision, support value and tags fail."""
        d = good()
        m = model(d)
        m["source"] = {"repo": "norepo", "revision": "abc"}
        m["support"] = "maybe"
        m["tags"] = ["x"] * 9
        text = self.errors(d)
        for want in ("source.repo", "source.revision", ".support", ".tags"):
            self.assertIn(want, text)

    def test_empty_and_duplicate_structure(self) -> None:
        """No families, no models, no variants and a duplicate quant fail."""
        d = good()
        d["families"] = []
        self.assertIn("families: must be a non-empty list", self.errors(d))
        d = good()
        d["families"][0]["models"] = []
        self.assertIn("models: must be a non-empty list", self.errors(d))
        d = good()
        model(d)["variants"] = []
        self.assertIn("variants: must be a list", self.errors(d))
        d = good()
        model(d)["variants"][1]["quant"] = model(d)["variants"][0]["quant"]
        self.assertIn("duplicate quant", self.errors(d))


class MainTest(unittest.TestCase):
    """Command-line behaviour."""

    def run_on(self, doc: str, now: str) -> int:
        """Exit code of main() on a file holding `doc`."""
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "c.json"
            path.write_text(doc, encoding="utf-8")
            return c.main([str(path), "--now", now])

    def test_exit_codes(self) -> None:
        """0 for a valid file, 1 for invalid, unreadable and malformed JSON."""
        text = json.dumps(good())
        self.assertEqual(self.run_on(text, "2026-12-25T00:00:00Z"), 0)
        self.assertEqual(self.run_on(text, "2027-01-24T00:00:00Z"), 1)
        self.assertEqual(self.run_on("{", "2026-12-25T00:00:00Z"), 1)
        self.assertEqual(c.main(["/nonexistent/catalog.json"]), 1)


if __name__ == "__main__":
    unittest.main()
