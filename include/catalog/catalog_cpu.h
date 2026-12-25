#ifndef TN_CATALOG_CATALOG_CPU_H
#define TN_CATALOG_CATALOG_CPU_H

/*
 * catalog/catalog_cpu — does a model file run on this processor (issue #150): a fact of its own,
 * beside memory fit, never merged into it. On x86 the quantised and dense kernels
 * (matmul_q*, matmul_f16, quantize_i8: the Makefile's AVX2_TUS) are built with AVX2 and called
 * directly, so those files need AVX2; the ternary I2_S/TQ kernels are dispatched at run time and
 * fall back to scalar code, so they run anywhere, much slower without AVX2. Other processors
 * (ARM NEON, scalar builds) run every file. Pure functions of the facts they are given.
 */

typedef enum {
    CAT_CPU_RUNS,  /* full speed here */
    CAT_CPU_SLOW,  /* runs here, but much slower (no AVX2) */
    CAT_CPU_WONT   /* will not run here: needs AVX2 */
} CatCpuFit;

typedef struct {
    int x86;  /* the facts below apply only on x86 */
    int avx2; /* the processor has AVX2 */
} CatCpu;

/* "avx2" when the file needs AVX2 on x86, "" when it runs without it (the kernel table). */
const char *catalog_cpu_requires(const char *quant);

/* The fit of a file with this quant on this processor. */
CatCpuFit catalog_cpu_fit(const char *quant, const CatCpu *cpu);

/* "runs" | "slower" | "no", the word the JSON carries. */
const char *catalog_cpu_name(CatCpuFit f);

/* The sentence for a file that is not full speed here; "" when it is. */
const char *catalog_cpu_sentence(CatCpuFit f);

#endif /* TN_CATALOG_CATALOG_CPU_H */
