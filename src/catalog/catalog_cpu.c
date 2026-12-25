/*
 * catalog/catalog_cpu.c — see catalog/catalog_cpu.h.
 */
#include "catalog/catalog_cpu.h"

#include <stddef.h>

#include "platform/tn_strings.h"

/* Quant types whose kernels run without AVX2 (runtime-dispatched ternary kernels with a scalar
 * fallback). Every other type needs AVX2 on x86. Keep in step with the Makefile's AVX2_TUS and
 * math/simd_dispatch.c; test_catalog_cpu checks every quant the shipped catalogue uses. */
static const char *const k_no_avx2_needed[] = {"I2_S", "TQ1_0", "TQ2_0"};

const char *catalog_cpu_requires(const char *quant) {
    for (size_t i = 0; quant && i < sizeof(k_no_avx2_needed) / sizeof(k_no_avx2_needed[0]); i++)
        if (strcasecmp(quant, k_no_avx2_needed[i]) == 0) return "";
    return "avx2";
}

CatCpuFit catalog_cpu_fit(const char *quant, const CatCpu *cpu) {
    if (!cpu || !cpu->x86 || cpu->avx2) return CAT_CPU_RUNS;
    return catalog_cpu_requires(quant)[0] ? CAT_CPU_WONT : CAT_CPU_SLOW;
}

const char *catalog_cpu_name(CatCpuFit f) {
    return f == CAT_CPU_WONT ? "no" : (f == CAT_CPU_SLOW ? "slower" : "runs");
}

const char *catalog_cpu_sentence(CatCpuFit f) {
    if (f == CAT_CPU_WONT) return "will not run here: needs a processor with AVX2";
    if (f == CAT_CPU_SLOW) return "runs here, but much slower without AVX2";
    return "";
}
