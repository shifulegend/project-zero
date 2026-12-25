"""Tests for tools/gen_catalog_snapshot.py and tools/check_catalog_snapshot.py."""

import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_catalog_snapshot as g

MANIFEST = {"schema": 1, "name": 'quote " backslash \\ and caf\u00e9', "n": [1, 2, 3]}


def parts_of(c_text: str) -> str:
    """The JSON a generated C file embeds, decoded back from its string literals."""
    body = c_text.split("= {\n", 1)[1].rsplit("NULL,", 1)[0]
    out = ""
    for lit in body.replace('",\n"', '"\n"').splitlines():
        if lit.startswith('"'):
            out += lit.strip(",")[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return out


class SnapshotTest(unittest.TestCase):
    """Tests for the snapshot generator."""

    def write(self, directory: str, doc: object) -> pathlib.Path:
        """Writes `doc` as catalog.json in `directory`."""
        path = pathlib.Path(directory) / "catalog.json"
        path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        return path

    def test_round_trip_and_ascii(self) -> None:
        """The embedded text is the manifest, minified, and plain ASCII."""
        with tempfile.TemporaryDirectory() as d:
            text = g.render(self.write(d, MANIFEST))
        self.assertTrue(text.isascii())
        self.assertEqual(json.loads(parts_of(text)), MANIFEST)
        self.assertIn('"n":[1,2,3]', parts_of(text))

    def test_lines_fit_and_parts_stay_short(self) -> None:
        """Every source line is under 100 columns and no part exceeds the C99 literal limit."""
        big = {"schema": 1, "text": "x" * 20000}
        with tempfile.TemporaryDirectory() as d:
            text = g.render(self.write(d, big))
        self.assertLess(max(len(line) for line in text.splitlines()), 100)
        self.assertGreater(text.count('",\n"'), 5)
        self.assertEqual(json.loads(parts_of(text)), big)

    def test_check_mode_detects_a_stale_file(self) -> None:
        """--check passes on a current file and fails after the manifest changes."""
        with tempfile.TemporaryDirectory() as d:
            src = self.write(d, MANIFEST)
            out = pathlib.Path(d) / "snapshot.c"
            args = ["--in", str(src), "--out", str(out)]
            self.assertEqual(g.main(["--check", *args]), 1, "a missing file is stale")
            self.assertEqual(g.main(args), 0)
            self.assertEqual(g.main(["--check", *args]), 0)
            self.write(d, {**MANIFEST, "schema": 2})
            self.assertEqual(g.main(["--check", *args]), 1)

    def test_invalid_json_is_an_error(self) -> None:
        """A manifest that is not JSON fails instead of writing a file."""
        with tempfile.TemporaryDirectory() as d:
            src = pathlib.Path(d) / "catalog.json"
            src.write_text("{not json", encoding="utf-8")
            out = pathlib.Path(d) / "snapshot.c"
            self.assertEqual(g.main(["--in", str(src), "--out", str(out)]), 1)
            self.assertFalse(out.exists())

    def test_the_committed_snapshot_is_current(self) -> None:
        """src/catalog/catalog_snapshot_generated.c matches catalog/catalog.json."""
        self.assertEqual(g.main(["--check"]), 0)


if __name__ == "__main__":
    unittest.main()
