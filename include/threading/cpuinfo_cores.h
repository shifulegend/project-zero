#ifndef TN_CPUINFO_CORES_H
#define TN_CPUINFO_CORES_H

#include <stdio.h>

/* Most distinct (physical id, core id) pairs counted; further pairs are ignored. */
#define TN_CPUINFO_MAX_CORES 512

/*
 * Number of distinct (physical id, core id) pairs in /proc/cpuinfo-format text read from `f`.
 * A pair is recorded at each "core id" line, using the last "physical id" seen since the
 * previous "core id"; a pair with a negative or missing half is skipped. Returns 0 when the
 * text holds no pair (the caller falls back to the logical core count).
 */
int tn_cpuinfo_core_count(FILE *f);

/*
 * Same count, but a pair is recorded at the blank line that ends each CPU block (the form
 * cpu_probe.c used); a block with a negative or missing half is skipped, and a "core id" line
 * does not itself record. Returns 0 when no block holds a pair.
 */
int tn_cpuinfo_block_core_count(FILE *f);

#endif /* TN_CPUINFO_CORES_H */
