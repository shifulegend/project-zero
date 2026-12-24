"""Tests for check_md_links.py."""

import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
c: Any = importlib.import_module("check_md_links")  # the module under test, set up above


class SlugTests(unittest.TestCase):
    """GitHub heading slugs."""

    def test_github_anchors(self) -> None:
        """Github anchors."""
        self.assertEqual(c.slug("Quick start"), "quick-start")
        self.assertEqual(c.slug("UI/UX & more"), "uiux--more")
        self.assertEqual(c.slug("`--kv-type` flag"), "--kv-type-flag")
        self.assertEqual(c.slug("Support Project Zero"), "support-project-zero")


class LinkTests(unittest.TestCase):
    """Link, anchor and workflow checks on a temporary tree."""

    def setUp(self) -> None:
        """Point the checker at a fresh temporary directory."""
        self.tmp = Path(tempfile.mkdtemp())
        c.ROOT = self.tmp
        (self.tmp / "docs").mkdir()
        self.readme = self.tmp / "README.md"
        self.readme.write_text("# Build\n\n## Quick start\n\n```\n# not a heading\n```\n")
        self.doc = self.tmp / "docs" / "A.md"

    def test_missing_file_and_anchor(self) -> None:
        """Missing file and anchor."""
        self.doc.write_text("[x](../README.md#quick-start) [y](../README.md#nope) [z](Gone.md)\n")
        problems = c.check_file(self.doc)
        self.assertEqual(len(problems), 2)
        self.assertIn("#nope", problems[0])
        self.assertIn("Gone.md", problems[1])

    def test_fenced_heading_is_not_an_anchor(self) -> None:
        """Fenced heading is not an anchor."""
        self.doc.write_text("[x](../README.md#not-a-heading)\n")
        self.assertEqual(len(c.check_file(self.doc)), 1)

    def test_external_and_same_page_links_pass(self) -> None:
        """External and same page links pass."""
        self.doc.write_text("[x](https://example.com/a#b) [y](mailto:a@b.c)\n# Top\n[z](#top)\n")
        self.assertEqual(c.check_file(self.doc), [])

    def test_dead_workflow_badge(self) -> None:
        """Dead workflow badge."""
        badge = "[![CI](https://github.com/o/r/actions/workflows/ci.yml/badge.svg)](x)\n"
        self.doc.write_text(badge)
        self.assertEqual(len(c.check_file(self.doc)), 1)


if __name__ == "__main__":
    unittest.main()
