#!/bin/sh
# Cross-build the Windows platform layer with MinGW-w64 and run its tests under wine.
# Phase 1 of the Windows port (issue #92) covers the thread layer (platform/tn_thread.h,
# tn_sys.h) and the thread pool built on it; phase 2 adds sockets (tn_socket.h, Winsock2),
# child processes (tn_process.h) and the tn_sys helpers, each with a behaviour test run under
# wine, and compiles the migrated call sites that are free of other POSIX calls
# (distributed/tensor_rpc.c; agent/cmd_exec.c still needs a realpath() replacement first).
# Needs: x86_64-w64-mingw32-gcc (apt: gcc-mingw-w64-x86-64) and wine (apt: wine64).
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
     src/platform/win32/tn_process.c src/threading/thread_pool.c src/threading/cpuinfo_cores.c"
CFLAGS="-std=gnu99 -O2 -Wall -Wextra -Wpedantic -Werror -Iinclude -Itests"
TESTS="test_tn_thread test_thread_pool_golden test_tn_socket test_tn_process test_tn_sys"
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
if ! command -v wine >/dev/null 2>&1; then
    echo "check_win32_cross: wine not found, compiled only"
    exit 0
fi
# env -i: a wine 9.0 startup crash ("free(): invalid pointer") was seen with a large inherited
# environment; a clean one is also what makes the run reproducible.
PFX="${WINEPREFIX:-$PWD/build/wineprefix}"
for t in $TESTS; do
    env -i PATH=/usr/bin:/bin HOME="${HOME:-/root}" WINEPREFIX="$PFX" WINEDEBUG=-all \
        wine "$OUT/$t.exe" > "$OUT/$t.log" 2>&1 || { cat "$OUT/$t.log"; exit 1; }
    tail -1 "$OUT/$t.log"
    echo "ran $t under wine"
done
