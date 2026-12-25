#!/usr/bin/env python3
"""Validates catalog/catalog.json against manifest schema 1 (.claude/progress/model-catalogue.md,
docs/CATALOG.md): types and lengths, sha256 hex, https URLs, unique ids, exactly one recommended
variant per model, plain file names, sizes above zero, and an expiry at least 7 days away.

usage: tools/check_catalog.py [catalog.json] [--now ISO8601]
"""

import argparse
import datetime
import json
import pathlib
import re
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
MIN_VALID_DAYS = 7
ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
REVISION = re.compile(r"^([0-9a-f]{40}|main)$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
STAMP = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
SUPPORT = ("tested", "expected", "unknown")
TOP = ("schema", "catalog_version", "generated_at", "expires_at", "families")
FAMILY = ("id", "name", "vendor", "blurb", "arch", "models")
MODEL = (
    "id", "name", "params", "context_length", "tags", "license", "gated", "support", "source",
    "variants",
)  # fmt: skip
VARIANT = ("quant", "file", "bytes", "sha256", "min_ram_gb", "recommended")
Errors = list[str]


def is_int(v: object) -> bool:
    """True for an int that is not a bool."""
    return isinstance(v, int) and not isinstance(v, bool)


def text(v: object, where: str, limit: int, errs: Errors) -> None:
    """Records an error unless `v` is a non-empty string of at most `limit` characters."""
    if not isinstance(v, str) or not 0 < len(v) <= limit:
        errs.append(f"{where}: must be a string of 1..{limit} characters")


def positive_int(v: object, where: str, errs: Errors) -> None:
    """Records an error unless `v` is an integer above zero."""
    if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
        errs.append(f"{where}: must be an integer above zero")


def https(v: object, where: str, errs: Errors) -> None:
    """Records an error unless `v` is an https URL without spaces."""
    if not isinstance(v, str) or not re.match(r"^https://[^\s/]+\S*$", v) or len(v) > 512:
        errs.append(f"{where}: must be an https URL")


def keys(obj: object, want: tuple[str, ...], where: str, errs: Errors) -> bool:
    """True when `obj` is an object with exactly the keys `want`; else records why."""
    if not isinstance(obj, dict):
        errs.append(f"{where}: must be an object")
        return False
    for k in sorted(set(want) - set(obj)):
        errs.append(f"{where}: missing key {k}")
    for k in sorted(set(obj) - set(want)):
        errs.append(f"{where}: unknown key {k}")
    return set(obj) == set(want)


def check_file_name(name: object, where: str, errs: Errors) -> None:
    """A variant file is a plain .gguf name: no path separators, no `..`, not hidden."""
    text(name, where, 255, errs)
    if not isinstance(name, str):
        return
    bad = any(part in name for part in ("/", "\\", "..", "\0"))
    if bad or not name.endswith(".gguf") or name.startswith("."):
        errs.append(f"{where}: must be a plain .gguf file name without path separators")


def check_variant(v: object, where: str, errs: Errors) -> None:
    """Checks one variant entry."""
    if not keys(v, VARIANT, where, errs):
        return
    assert isinstance(v, dict)
    text(v["quant"], f"{where}.quant", 24, errs)
    check_file_name(v["file"], f"{where}.file", errs)
    positive_int(v["bytes"], f"{where}.bytes", errs)
    if not isinstance(v["sha256"], str) or not SHA256.match(v["sha256"]):
        errs.append(f"{where}.sha256: must be 64 lowercase hex digits")
    ram = v["min_ram_gb"]
    if isinstance(ram, bool) or not isinstance(ram, (int, float)) or not 0 < ram < 4096:
        errs.append(f"{where}.min_ram_gb: must be a number above zero")
    if not isinstance(v["recommended"], bool):
        errs.append(f"{where}.recommended: must be true or false")


def check_variants(m: dict[str, Any], where: str, errs: Errors) -> None:
    """Checks the variant list: one or more, unique quants, exactly one recommended."""
    vs = m["variants"]
    if not isinstance(vs, list) or not 1 <= len(vs) <= 32:
        errs.append(f"{where}.variants: must be a list of 1..32 entries")
        return
    for i, v in enumerate(vs):
        check_variant(v, f"{where}.variants[{i}]", errs)
    check_variant_set([v for v in vs if isinstance(v, dict)], where, errs)


def check_variant_set(good: list[dict[str, Any]], where: str, errs: Errors) -> None:
    """Exactly one recommended variant and no repeated quant."""
    if sum(1 for v in good if v.get("recommended") is True) != 1:
        errs.append(f"{where}: exactly one variant must be recommended")
    if len({str(v.get("quant")) for v in good}) != len(good):
        errs.append(f"{where}: duplicate quant")


def check_model(m: object, where: str, seen: set[str], errs: Errors) -> None:
    """Checks one model entry; `seen` collects ids to keep them unique."""
    if not keys(m, MODEL, where, errs):
        return
    assert isinstance(m, dict)
    mid = m["id"]
    if not isinstance(mid, str) or not ID.match(mid):
        errs.append(f"{where}.id: must match {ID.pattern}")
    elif mid in seen:
        errs.append(f"{where}.id: duplicate id {mid}")
    seen.add(str(mid))
    text(m["name"], f"{where}.name", 80, errs)
    positive_int(m["params"], f"{where}.params", errs)
    positive_int(m["context_length"], f"{where}.context_length", errs)
    check_tags(m["tags"], where, errs)
    check_license(m["license"], where, errs)
    if not isinstance(m["gated"], bool):
        errs.append(f"{where}.gated: must be true or false")
    if m["support"] not in SUPPORT:
        errs.append(f"{where}.support: must be one of {SUPPORT}")
    check_source(m["source"], where, errs)
    check_variants(m, where, errs)


def check_tags(tags: object, where: str, errs: Errors) -> None:
    """Checks the tag list (up to 8 short strings)."""
    if not isinstance(tags, list) or len(tags) > 8:
        errs.append(f"{where}.tags: must be a list of at most 8 strings")
        return
    for i, t in enumerate(tags):
        text(t, f"{where}.tags[{i}]", 24, errs)


def check_license(lic: object, where: str, errs: Errors) -> None:
    """Checks the licence object."""
    if keys(lic, ("spdx", "url"), f"{where}.license", errs):
        assert isinstance(lic, dict)
        text(lic["spdx"], f"{where}.license.spdx", 64, errs)
        https(lic["url"], f"{where}.license.url", errs)


def check_source(src: object, where: str, errs: Errors) -> None:
    """Checks the source object (repo + pinned revision)."""
    if not keys(src, ("repo", "revision"), f"{where}.source", errs):
        return
    assert isinstance(src, dict)
    if not isinstance(src["repo"], str) or not REPO.match(src["repo"]):
        errs.append(f"{where}.source.repo: must be owner/name")
    if not isinstance(src["revision"], str) or not REVISION.match(src["revision"]):
        errs.append(f"{where}.source.revision: must be a 40-hex commit sha or main")


def check_family(
    f: object, where: str, seen_models: set[str], seen_fams: set[str], errs: Errors
) -> None:
    """Checks one family and its models."""
    if not keys(f, FAMILY, where, errs):
        return
    assert isinstance(f, dict)
    fid = f["id"]
    if not isinstance(fid, str) or not ID.match(fid):
        errs.append(f"{where}.id: must match {ID.pattern}")
    elif fid in seen_fams:
        errs.append(f"{where}.id: duplicate family id {fid}")
    seen_fams.add(str(fid))
    for key, limit in (("name", 80), ("vendor", 80), ("blurb", 300), ("arch", 64)):
        text(f[key], f"{where}.{key}", limit, errs)
    models = f["models"]
    if not isinstance(models, list) or not models:
        errs.append(f"{where}.models: must be a non-empty list")
        return
    for i, m in enumerate(models):
        check_model(m, f"{where}.models[{i}]", seen_models, errs)


def parse_stamp(v: object, where: str, errs: Errors) -> datetime.datetime | None:
    """Parses a `YYYY-MM-DDTHH:MM:SSZ` stamp, recording an error when it is not one."""
    if not isinstance(v, str) or not STAMP.match(v):
        errs.append(f"{where}: must look like 2026-12-25T00:00:00Z")
        return None
    try:
        return datetime.datetime.fromisoformat(v[:-1] + "+00:00")
    except ValueError:
        errs.append(f"{where}: not a valid date")
        return None


def check_times(doc: dict[str, Any], now: datetime.datetime, errs: Errors) -> None:
    """Checks generated_at / expires_at ordering and that the expiry is >= 7 days away."""
    gen = parse_stamp(doc["generated_at"], "generated_at", errs)
    exp = parse_stamp(doc["expires_at"], "expires_at", errs)
    if gen and exp and exp <= gen:
        errs.append("expires_at: must be after generated_at")
    if exp and exp < now + datetime.timedelta(days=MIN_VALID_DAYS):
        errs.append(f"expires_at: must be at least {MIN_VALID_DAYS} days in the future")


def validate(doc: object, now: datetime.datetime) -> Errors:
    """All problems found in a parsed catalog document (empty list = valid)."""
    errs: Errors = []
    if not keys(doc, TOP, "catalog", errs):
        return errs
    assert isinstance(doc, dict)
    if doc["schema"] != 1 or not is_int(doc["schema"]):
        errs.append("schema: must be 1")
    positive_int(doc["catalog_version"], "catalog_version", errs)
    check_times(doc, now, errs)
    fams = doc["families"]
    if not isinstance(fams, list) or not fams:
        errs.append("families: must be a non-empty list")
        return errs
    seen_models: set[str] = set()
    seen_fams: set[str] = set()
    for i, f in enumerate(fams):
        check_family(f, f"families[{i}]", seen_models, seen_fams, errs)
    return errs


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    ap = argparse.ArgumentParser(description="Validate a catalog.json (schema 1)")
    ap.add_argument("path", nargs="?", type=pathlib.Path, default=ROOT / "catalog" / "catalog.json")
    ap.add_argument("--now", default="", help="the current time, ISO 8601 (tests)")
    args = ap.parse_args(argv)
    now = datetime.datetime.now(datetime.UTC)
    if args.now:
        now = datetime.datetime.fromisoformat(args.now.replace("Z", "+00:00"))
    try:
        doc = json.loads(args.path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        print(f"check_catalog: {args.path}: {err}", file=sys.stderr)
        return 1
    errs = validate(doc, now)
    for e in errs:
        print(f"check_catalog: {args.path}: {e}", file=sys.stderr)
    if not errs:
        print(f"check_catalog: {args.path} ok")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
