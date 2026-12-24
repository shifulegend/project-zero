"""Relative links in the user-facing Markdown must point at something that exists.

Checks README.md, CONTRIBUTING.md, SECURITY.md and docs/*.md (not the dated reports and the
engineering notes under docs/ai, docs/reports, docs/phases, docs/architecture): a link to a file
needs the file, a link with `#anchor` needs a heading that produces that GitHub anchor. Badges
that point at a workflow file need that workflow under .github/workflows. `check_md_links.py`
exits 1 and lists every broken link.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["README.md", "CONTRIBUTING.md", "SECURITY.md"]
SKIP_DOCS = {
    "PERFORMANCE_CEILING_REPORT.md",
    "DEBUGGING_JOURNAL.md",
    "REGRESSION_VERIFICATION_2026-06-07.md",
    "BRANCH_CHRONOLOGY.md",
    "PHASE10_PRE_AUDIT_REPORT.md",
    "PHASE15_RAG.md",
    "FIX_PLAN.md",
    "DEEPSEEK_Q8_HANDOVER.md",
    "GROWTH_STRATEGY.md",
}
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
WORKFLOW = re.compile(r"actions/workflows/([\w.-]+\.ya?ml)")


def slug(heading: str) -> str:
    """GitHub's anchor for a heading: lowercase, punctuation dropped, spaces to hyphens."""
    text = re.sub(r"[`*]", "", heading.strip().lower())
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def anchors(path: Path) -> set[str]:
    """The anchors a Markdown file defines: one per heading outside code fences."""
    found: set[str] = set()
    fence = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
        m = re.match(r"^#{1,6}\s+(.*)$", line)
        if m and not fence:
            found.add(slug(m.group(1)))
    return found


def files_to_check() -> list[Path]:
    """The Markdown files whose links are checked."""
    out = [ROOT / f for f in FILES if (ROOT / f).exists()]
    out += sorted(p for p in (ROOT / "docs").glob("*.md") if p.name not in SKIP_DOCS)
    return out


def is_external(target: str) -> bool:
    """A URL with a scheme (https:, mailto:) or a bare "#"."""
    return bool(re.match(r"^[a-z][a-z0-9+.-]*:", target)) or target == "#"


def dead_workflow(target: str) -> str | None:
    """The problem text when `target` names a workflow file that does not exist, else None."""
    wf = WORKFLOW.search(target)
    if wf and not (ROOT / ".github" / "workflows" / wf.group(1)).exists():
        return f"workflow {wf.group(1)} does not exist"
    return None


def check_link(src: Path, target: str) -> str | None:
    """The problem text for one link target in `src`, or None when it resolves."""
    why = dead_workflow(target)
    if why or is_external(target):
        return why
    path_part, _, frag = target.partition("#")
    dest = (src.parent / path_part).resolve() if path_part else src
    if path_part and not dest.exists():
        return f"{path_part} does not exist"
    if frag and dest.suffix == ".md" and slug(frag) not in anchors(dest):
        return f"no heading for #{frag} in {dest.relative_to(ROOT)}"
    return None


def check_file(path: Path) -> list[str]:
    """Every link problem in one Markdown file."""
    problems: list[str] = []
    fence = False
    for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if line.lstrip().startswith("```"):
            fence = not fence
        if fence:
            continue
        for target in LINK.findall(line):
            why = check_link(path, target)
            if why:
                problems.append(f"{path.relative_to(ROOT)}:{n}: {why} ({target})")
    return problems


def main() -> int:
    """Checks every file and prints the broken links; the exit status is 1 when any exist."""
    problems = [p for f in files_to_check() for p in check_file(f)]
    for p in problems:
        print(p)
    print(f"markdown links: {len(problems)} broken")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
