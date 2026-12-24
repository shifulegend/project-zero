"""Tests for check_md_links.py."""

import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
c: Any = importlib.import_module("check_md_links")  # sibling module (found through sys.path)


class SlugTests(unittest.TestCase):
    """Anchors derived from heading text."""

    def test_github_anchors(self) -> None:
        """Heading text becomes the anchor GitHub generates."""
        self.assertEqual(c.slug("Quick start"), "quick-start")
        self.assertEqual(c.slug("UI/UX & more"), "uiux--more")
        self.assertEqual(c.slug("`--kv-type` flag"), "--kv-type-flag")
        self.assertEqual(c.slug("Support Project Zero"), "support-project-zero")


class LinkTests(unittest.TestCase):
    """Relative links and anchors checked against a scratch tree."""

    def setUp(self) -> None:
        """A scratch tree with a README and a docs/ directory."""
        self.tmp = Path(tempfile.mkdtemp())
        c.ROOT = self.tmp
        (self.tmp / "docs").mkdir()
        self.readme = self.tmp / "README.md"
        self.readme.write_text("# Build\n\n## Quick start\n\n```\n# not a heading\n```\n")
        self.doc = self.tmp / "docs" / "A.md"

    def test_missing_file_and_anchor(self) -> None:
        """A missing anchor and a missing file are each one problem."""
        self.doc.write_text("[x](../README.md#quick-start) [y](../README.md#nope) [z](Gone.md)\n")
        problems = c.check_file(self.doc)
        self.assertEqual(len(problems), 2)
        self.assertIn("#nope", problems[0])
        self.assertIn("Gone.md", problems[1])

    def test_fenced_heading_is_not_an_anchor(self) -> None:
        """A heading inside a code fence is not a link target."""
        self.doc.write_text("[x](../README.md#not-a-heading)\n")
        self.assertEqual(len(c.check_file(self.doc)), 1)

    def test_external_and_same_page_links_pass(self) -> None:
        """External, mail and same-page links are not checked as files."""
        self.doc.write_text("[x](https://example.com/a#b) [y](mailto:a@b.c)\n# Top\n[z](#top)\n")
        self.assertEqual(c.check_file(self.doc), [])

    def test_dead_workflow_badge(self) -> None:
        """A badge for a workflow that does not exist is a problem."""
        badge = "https://github.com/o/r/actions/workflows/ci.yml/badge.svg"
        self.doc.write_text(f"[![CI]({badge})](x)\n")
        self.assertEqual(len(c.check_file(self.doc)), 1)


if __name__ == "__main__":
    unittest.main()
