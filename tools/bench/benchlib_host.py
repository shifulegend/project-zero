"""benchlib_host.py -- host and build identity for the bench run folders: CPU model, host
description, git state and binary identity. Re-exported by benchlib."""

from __future__ import annotations

import hashlib
import os
import pathlib
import platform
import re
import subprocess
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


def _sh(cmd: str | list[str]) -> str:
    """Output of a short command (empty when it cannot run)."""
    try:
        return subprocess.run(
            cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=30
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def cpu_model() -> str:
    """CPU model name from /proc/cpuinfo, or the processor name / "unknown" when it is not
    listed."""
    for line in pathlib.Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def host_info() -> dict[str, Any]:
    """Host description for the run folder: CPU model, vCPU count, memory and the relevant CPU
    flags."""
    flags = ""
    for line in pathlib.Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("flags"):
            flags = line.split(":", 1)[1]
            break
    # (/proc/cpuinfo spells VBMI "avx512vbmi" but VNNI/BF16 "avx512_vnni"/"avx512_bf16": match both)
    want = (
        "avx2",
        "fma",
        "avx512f",
        "avx512bw",
        "avx512vl",
        "avx512_?vnni",
        "avx_vnni",
        "avx512_?vbmi",
        "avx512_?bf16",
        "amx_tile",
        "f16c",
    )
    have = [w.replace("_?", "_") for w in want if re.search(rf"\b{w}\b", flags)]
    mem = ""
    for line in pathlib.Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemTotal"):
            mem = f"{int(line.split()[1]) / 1048576:.1f} GiB"
            break
    return {
        "cpu": cpu_model(),
        "vcpu": os.cpu_count(),
        "isa": have,
        "mem_total": mem,
        "kernel": _sh("uname -sr"),
        "lscpu": _sh("lscpu"),
        "loadavg": os.getloadavg(),
    }


def git_info() -> dict[str, Any]:
    """Git state of the checkout: short commit, branch and whether tracked files are modified."""
    dirty = bool(_sh(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"]))
    return {
        "commit": _sh(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"]),
        "branch": _sh(["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": dirty,
    }


def bin_info(path: str | pathlib.Path) -> dict[str, Any]:
    """Facts about a binary under test: path, whether it exists, size and a short SHA-256."""
    p = pathlib.Path(path)
    if not p.exists():
        return {"path": str(path), "exists": False}
    sha = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    ver = _sh([str(p), "--version"]).splitlines()
    return {
        "path": str(path),
        "exists": True,
        "sha256_16": sha,
        "size": p.stat().st_size,
        "version": ver[0] if ver else "",
    }
