#!/bin/sh
# Cross-build the Windows platform layer with MinGW-w64 and run its tests under wine.
# Phase 1 of the Windows port (issue #92) covers the thread layer (platform/tn_thread.h,
# tn_sys.h) and the thread pool built on it; phase 2 adds sockets (tn_socket.h, Winsock2),
# child processes (tn_process.h) and the tn_sys helpers, each with a behaviour test run under
# wine, and compiles the migrated call sites that are free of other POSIX calls
# (distributed/tensor_rpc.c; agent/cmd_exec.c still needs a realpath() replacement first).
# Phase 3 adds files/directories (tn_fs.h), clocks, signals and the home directory (tn_sys.h),
# the thread extras, the Windows-only POSIX compat shims (tn_compat.c), and a compile of EVERY
# translation unit under src/ (the whole tree must build for Windows; the gaps that remain are
# listed in KNOWN_GAPS and in docs/ai/decision-log.md). A full pz.exe link and the greedy-output
# check run only when PZ_WIN_EXE and PZ_GOLDEN_MODEL point at a pz.exe built with CMake.
# Needs: x86_64-w64-mingw32-gcc (apt: gcc-mingw-w64-x86-64) and wine (apt: wine64). On Windows
# itself (Git Bash or MSYS2 with MinGW-w64 GCC) run it as `WIN32_CC=gcc sh tools/check_win32_cross.sh`:
# the tests then run natively instead of under wine. PZ_WIN_EXE + PZ_GOLDEN_MODEL add the greedy
# md5 check (tools/greedy_md5.sh, line endings normalised).
# Skips (exit 0, says so) when the cross compiler is missing; with wine missing it only
# compiles. usage: tools/check_win32_cross.sh
set -eu
cd "$(dirname "$0")/.."
CC=${WIN32_CC:-x86_64-w64-mingw32-gcc}
if ! command -v "$CC" >/dev/null 2>&1; then
    echo "check_win32_cross: $CC not found, skipped"
    exit 0
fi
OUT=build/win32
mkdir -p "$OUT"
LIB="src/platform/win32/tn_thread.c src/platform/win32/tn_sys.c src/platform/win32/tn_socket.c
     src/platform/win32/tn_process.c src/platform/win32/tn_fs.c src/platform/win32/tn_compat.c
     src/threading/thread_pool.c src/threading/cpuinfo_cores.c"
# Same Windows defines and forced include as CMakeLists.txt (Windows 10 API level, shim prototypes).
WINDEFS="-D_WIN32_WINNT=0x0A00 -include include/platform/tn_compat.h"
CFLAGS="-std=gnu99 -O2 -Wall -Wextra -Wpedantic -Werror -Iinclude -Itests $WINDEFS"
TESTS="test_tn_thread test_thread_pool_golden test_tn_socket test_tn_process test_tn_sys test_tn_fs"
for t in $TESTS; do
    # shellcheck disable=SC2086
    "$CC" $CFLAGS -o "$OUT/$t.exe" "tests/$t.c" $LIB -lws2_32
    echo "built $OUT/$t.exe"
done
# Call sites moved onto the platform layer: compile only (their other dependencies are not
# ported yet), so a Windows-hostile include or call in them is caught here.
for f in src/distributed/tensor_rpc.c; do
    # shellcheck disable=SC2086
    "$CC" $CFLAGS -c -o "$OUT/$(basename "$f" .c).o" "$f"
    echo "compiled $f"
done
# Every translation unit, as MinGW-w64 sees it. KNOWN_GAPS are files owned by open pull requests
# (cli/session_*) whose POSIX calls cannot move onto the platform layer until those merge.
KNOWN_GAPS=""
ALL_FAIL=""
for f in $(find src -name '*.c' | grep -v '^src/platform/posix/' | sort); do
    case " $KNOWN_GAPS " in *" $f "*) continue ;; esac
    # shellcheck disable=SC2086
    "$CC" -std=gnu99 -O1 -mavx2 -mfma -mf16c -Wall -Wextra -DTN_WIN32=1 -DTN_POSIX=0 $WINDEFS -Iinclude \
        -c -o "$OUT/all.o" "$f" 2>"$OUT/all.err" || ALL_FAIL="$ALL_FAIL $f"
done
if [ -n "$ALL_FAIL" ]; then
    echo "check_win32_cross: does not compile for Windows:$ALL_FAIL"
    exit 1
fi
echo "compiled every src/*.c for Windows${KNOWN_GAPS:+ (except: $KNOWN_GAPS)}"
# Run the tests: natively when this shell is on Windows (Git Bash / MSYS2), else under wine.
case "$(uname -s)" in
MINGW* | MSYS* | CYGWIN*) RUNNER=native ;;
*) if command -v wine >/dev/null 2>&1; then RUNNER=wine; else RUNNER=""; fi ;;
esac
if [ -z "$RUNNER" ]; then
    echo "check_win32_cross: wine not found, compiled only"
    exit 0
fi
# env -i: a wine 9.0 startup crash ("free(): invalid pointer") was seen with a large inherited
# environment; a clean one is also what makes the run reproducible.
PFX="${WINEPREFIX:-$PWD/build/wineprefix}"
run_win() {
    if [ "$RUNNER" = native ]; then
        "$@"
    else
        env -i PATH=/usr/bin:/bin HOME="${HOME:-/root}" WINEPREFIX="$PFX" WINEDEBUG=-all wine "$@"
    fi
}
for t in $TESTS; do
    run_win "$OUT/$t.exe" > "$OUT/$t.log" 2>&1 || { cat "$OUT/$t.log"; exit 1; }
    tail -1 "$OUT/$t.log"
    echo "ran $t ($RUNNER)"
done
# Optional greedy-output check of a pz.exe built elsewhere (CMake): set PZ_WIN_EXE and
# PZ_GOLDEN_MODEL (SmolLM2-135M-Instruct Q8_0); PZ_GOLDEN_MD5 overrides the reference. CRLF is
# normalised before hashing (tools/greedy_md5.sh), so native Windows and wine compare equal.
if [ -n "${PZ_WIN_EXE:-}" ] && [ -n "${PZ_GOLDEN_MODEL:-}" ]; then
    if [ "$RUNNER" = wine ]; then
        export PZ_RUNNER="env -i PATH=/usr/bin:/bin HOME=${HOME:-/root} WINEPREFIX=$PFX WINEDEBUG=-all wine"
    fi
    sh tools/greedy_md5.sh "$PZ_WIN_EXE" "$PZ_GOLDEN_MODEL" \
        "${PZ_GOLDEN_MD5:-8df3190965f9b7971384a65605eddf3a}"
fi
