#include "threading/cpu_probe.h"

#include <stdlib.h>
#include <string.h>

#include "core/cpu_features.h"
#include "core/platform.h"
#include "threading/cpuinfo_cores.h"

#if TN_POSIX
#include <stdio.h>
#include <unistd.h>
#endif

#if TN_WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

/* Online logical CPUs (at least 1). */
static int logical_cpus(void) {
    int logical = 1;
#if TN_POSIX
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0) logical = (int)n;
#elif TN_WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    logical = (int)si.dwNumberOfProcessors;
#endif
    return logical;
}

/* Half of the logical CPUs, at least 1: the safe heuristic for hyperthreaded parts. */
static int half_of(int logical) {
    int threads = logical / 2;
    return threads < 1 ? 1 : threads;
}

/*
 * Count unique physical cores on Linux by reading /proc/cpuinfo.
 * Returns 0 if the file is unreadable or parsing fails.
 */
#if TN_POSIX && TN_ARCH_X86
static int count_physical_cores_linux(void) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return 0;
    int count = tn_cpuinfo_block_core_count(f);
    fclose(f);
    return count;
}
#endif /* TN_POSIX */

/*
 * 2026-10-18: runtime CPUID check instead of compile-time TN_HAS_AVX512, so the portable dist
 * binary (baseline-ISA TU) applies the same rule on AVX-512 hosts as a -march=native build.
 *
 * On AVX-512 VNNI capable x86 CPUs, hyperthreading causes severe performance degradation due to
 * contention on the shared AVX-512 execution port and L2 cache pressure.
 *
 * Empirical IPC sweep (Addendum M, 2026-03-17, i5-11300H, VNNI):
 *   T=4 (physical only): 19.48 tok/s, IPC 1.28  <- optimal
 *   T=5 (1 HT pair):     16.92 tok/s, IPC n/a   <- dip (scheduler asymmetry)
 *   T=6 (2 HT pairs):    19.05 tok/s, IPC 0.92  <- 2.3% slower, 40% more cycles
 *   T=7 (3 HT pairs):    19.44 tok/s, IPC n/a   <- high variance +-0.80
 *   T=8 (4 HT pairs):     2.61 tok/s, IPC n/a   <- HT cliff (port contention)
 *
 * Prior (Addendum E, AVX-512F scalar dispatch): T=6 was optimal because lower per-core FLOP rate
 * meant HT siblings provided a net gain. With VNNI dispatch, each physical core's memory
 * bandwidth demand saturates the L2/L3 at T=4. HT siblings (T=6+) introduce cache-line
 * contention and drop IPC from 1.28 to 0.92 -- burning 40% more CPU cycles for <1% wall-clock
 * difference. Optimal = physical cores only (= 4 on a 4-core HT CPU).
 *
 * Safety cap: on HT systems (logical > physical) never exceed logical - 2, leaving 2 logical
 * CPUs for the OS. Example: 4-core/8-thread -> cap=6 -> optimal=4. On non-HT systems (logical ==
 * physical) every core runs a worker: the old cap of logical-2 returned 2 on a 4-core/4-thread
 * system, halving throughput, though there are no HT siblings to contend with.
 */
int tn_thread_count_pick(int logical, int physical, int avx512) {
    if (!avx512 || physical <= 0) return half_of(logical);
    int optimal = physical;
    if (logical > physical) {
        int cap = logical - 2;
        if (cap < 1) cap = 1;
        if (optimal > cap) optimal = cap;
    }
    return optimal < 1 ? 1 : optimal;
}

int tn_get_optimal_thread_count(void) {
    int logical = logical_cpus();
#if TN_POSIX && TN_ARCH_X86
    int avx512 = tn_cpu_features_detect()->avx512f;
    return tn_thread_count_pick(logical, avx512 ? count_physical_cores_linux() : 0, avx512);
#elif TN_HAS_NEON
    /*
     * ARM (Apple Silicon, Cortex-A): no AVX-512 throttle cliff.
     * Use all logical cores -- the OS scheduler handles heterogeneous
     * big.LITTLE clusters correctly for compute-bound workloads.
     */
    return logical;
#else
    /*
     * Generic x86 without AVX-512 (AVX2 or scalar), or unknown architecture.
     * Half of logical cores is a safe heuristic for HT systems; on AMD Zen
     * (SMT without throttle cliff) this is conservative but never wrong.
     */
    return half_of(logical);
#endif
}
