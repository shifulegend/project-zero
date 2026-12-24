#ifndef TN_CPU_PROBE_H
#define TN_CPU_PROBE_H

/**
 * CPU topology probing for optimal thread count.
 *
 * Returns the number of threads to use for parallel work.
 * Heuristic: max(1, online_cores - 1) to leave one core free
 * for the OS and I/O.
 */
int tn_get_optimal_thread_count(void);

/*
 * The decision behind tn_get_optimal_thread_count on x86, from plain numbers: `logical` online
 * CPUs, `physical` distinct cores (0 or less when unknown) and whether AVX-512F is present.
 * Without AVX-512, or with an unknown core count: half the logical CPUs. With both: the physical
 * cores, capped at logical - 2 on a hyperthreaded part. Always at least 1.
 */
int tn_thread_count_pick(int logical, int physical, int avx512);

#endif /* TN_CPU_PROBE_H */
