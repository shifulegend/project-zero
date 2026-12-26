"""Monkey tester."""

import os
import random
import subprocess


def run_with_timeout(cmd: list[str], timeout_sec: float) -> tuple[int, str, str]:
    """Run with timeout."""
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        return proc.returncode, stdout, stderr
    except subprocess.TimeoutExpired:
        proc.kill()
        return -1, "", "TIMEOUT"


def find_binary() -> str:
    """The engine binary to fuzz: $PZ_ENGINE_BIN, the Makefile's ./pz, then a CMake build's
    build/pz (2026-10-21: was ./build/project-zero, the pre-Phase-39 CMake target name).
    """
    binary = next(
        (
            b
            for b in (os.environ.get("PZ_ENGINE_BIN"), "./pz", "./build/pz")
            if b and os.path.exists(b)
        ),
        "./pz",
    )
    if not os.path.exists(binary):
        binary = "./build/forensic_audit_suite"
    return binary


def report_iteration(i: int, code: int, err: str) -> None:
    """Prints what one run of the engine on garbage input did (hang, ASan error, exit code)."""
    if code == -1:
        print(f"CRITICAL: Engine HUNG on iteration {i}")
    elif code != 0:
        if "AddressSanitizer" in err:
            print(f"CRITICAL: ASan detected memory error on iteration {i}:\n{err}")
        else:
            print(f"Iteration {i} returned non-zero code {code}. Stderr: {err}")
    else:
        print(f"Iteration {i} completed (Code: {code})")


def monkey_test_cli() -> None:
    """Monkey test cli."""
    print("[MONKEY] Starting randomized garbage input test...")
    binary = find_binary()
    if not os.path.exists(binary):
        print(f"Binary {binary} not found. Build first.")
        return

    for i in range(20):
        # Generate random garbage prompt without null bytes
        garbage = "".join(chr(random.randint(1, 255)) for _ in range(random.randint(1, 100)))
        print(f"Iteration {i}: Sending {len(garbage)} bytes of garbage.")

        # Test CLI args
        code, _out, err = run_with_timeout([binary, "--prompt", garbage, "--steps", "1"], 5)

        report_iteration(i, code, err)


if __name__ == "__main__":
    monkey_test_cli()
