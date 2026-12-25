#include "core/cpu_features.h"

#include <stdio.h>
#include <string.h>

#include "core/platform.h"

/* ── Pure decoders ────────────────────────────────────────────────────────── */
/* The bit positions are fixed by the CPUID leaf layout and by the Linux arm64 HWCAP ABI; the
 * decoders take the raw register words so a unit test can feed synthetic values. They are built on
 * every architecture (2026-12-24). */
#define TN_HWCAP_ASIMDDP (1ul << 20) /* AT_HWCAP: SDOT/UDOT */
#define TN_HWCAP2_SVE2 (1ul << 1)    /* AT_HWCAP2 */
#define TN_HWCAP2_BF16 (1ul << 14)   /* AT_HWCAP2 */

void tn_cpu_decode_x86_leaf7(TnCpuFeatures *f, unsigned int ebx, unsigned int ecx,
                             unsigned int edx) {
    f->avx2       = (ebx >> 5) & 1;
    f->avx512f    = (ebx >> 16) & 1;
    f->avx512bw   = (ebx >> 30) & 1;
    f->avx512vnni = (ecx >> 11) & 1;
    f->avx512vbmi = (ecx >> 1) & 1;
    f->avx512fp16 = (edx >> 23) & 1;
}

void tn_cpu_decode_x86_leaf7_1(TnCpuFeatures *f, unsigned int eax) {
    f->avx_vnni   = (eax >> 4) & 1;
    f->avx512bf16 = (eax >> 5) & 1;
}

void tn_cpu_decode_arm_hwcap(TnCpuFeatures *f, unsigned long hwcap, unsigned long hwcap2) {
    f->arm_dotprod = (hwcap & TN_HWCAP_ASIMDDP) != 0;
    f->arm_sve2    = (hwcap2 & TN_HWCAP2_SVE2) != 0;
    f->arm_bf16    = (hwcap2 & TN_HWCAP2_BF16) != 0;
}

/* ── x86-64 CPUID detection ───────────────────────────────────────────────── */
#if TN_ARCH_X86
#include <cpuid.h>

/*
 * CPUID leaf/sub-leaf/register/bit positions for each feature:
 *
 * Leaf 1, ECX:
 *   [28] AVX
 *
 * Leaf 7, sub-leaf 0, EBX:
 *   [5]  AVX2
 *   [16] AVX-512F
 *   [30] AVX-512BW
 *
 * Leaf 7, sub-leaf 0, ECX:
 *   [11] AVX-512VNNI
 *   [1]  AVX-512VBMI
 *
 * Leaf 7, sub-leaf 0, EDX:
 *   [23] AVX-512FP16
 *
 * Leaf 7, sub-leaf 1, EAX:
 *   [4]  AVX-VNNI  (256-bit VNNI without AVX-512 — Alder Lake+, Zen3+)
 *   [5]  AVX-512BF16
 */
static void detect_x86(TnCpuFeatures *f) {
    unsigned int eax, ebx, ecx, edx;

    /* Leaf 7, sub-leaf 0 — extended features */
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) tn_cpu_decode_x86_leaf7(f, ebx, ecx, edx);

    /* Leaf 7, sub-leaf 1 — additional extended features */
    if (__get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx)) tn_cpu_decode_x86_leaf7_1(f, eax);
}

#if TN_HAS_AVX512VBMI || TN_HAS_AVX512VNNI
#include <immintrin.h>
#include <setjmp.h>
#include <signal.h>
#endif

#if TN_HAS_AVX512VBMI
/* File scope on purpose: the SIGILL handler of the probe can only reach it this way
 * (decision-log 2026-11-21). */
static sigjmp_buf g_vbmi_test_jmpbuf;

static void vbmi_test_sigill_handler(int sig) {
    (void)sig;
    siglongjmp(g_vbmi_test_jmpbuf, 1);
}

/*
 * CPUID can lie in virtualized environments: a hypervisor can advertise a
 * feature bit that the underlying execution unit cannot actually retire.
 * Confirmed empirically on a Firecracker microVM host where CPUID leaf 7
 * ECX bit 1 (AVX-512VBMI) reads 1 — matching this build's own compile-time
 * `-march=native` detection — but real execution of vpermb/vpermi2b faults
 * with SIGILL (see docs/ai/mistakes.md). Execute one real VBMI instruction
 * under a SIGILL trap to verify actual usability before any caller trusts
 * the CPUID-reported bit; this only runs once, at startup, when the raw
 * CPUID probe above already said VBMI is present.
 */
static bool verify_avx512vbmi_executable(void) {
    struct sigaction sa, old_sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = vbmi_test_sigill_handler;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGILL, &sa, &old_sa) != 0) return true; /* can't test; trust CPUID */

    bool ok = true;
    if (sigsetjmp(g_vbmi_test_jmpbuf, 1) == 0) {
        __m512i idx  = _mm512_set1_epi8(0);
        __m512i data = _mm512_set1_epi8((char)0x5A);
        __m512i res  = _mm512_permutexvar_epi8(idx, data);
        int8_t buf[64];
        _mm512_storeu_si512((void *)buf, res);
        if (buf[0] != 0x5A) ok = false; /* correctness, not just "didn't crash" */
    } else {
        ok = false;
    }
    sigaction(SIGILL, &old_sa, NULL);
    return ok;
}
#endif /* TN_HAS_AVX512VBMI */

#if TN_HAS_AVX512VNNI
/* Same reason as g_vbmi_test_jmpbuf. */
static sigjmp_buf g_vnni_test_jmpbuf;

static void vnni_test_sigill_handler(int sig) {
    (void)sig;
    siglongjmp(g_vnni_test_jmpbuf, 1);
}

/*
 * Same CPUID-lies-in-virtualization class of bug as
 * verify_avx512vbmi_executable() above (see docs/ai/mistakes.md,
 * 2026-07-16 entry) — confirmed independently for AVX-512VNNI on this
 * project's own sandboxed dev host: CPUID leaf 7 ECX bit 11 reads 1 and
 * `-march=native` sets `TN_HAS_AVX512VNNI=1`, but a gcc-compiled
 * `vpdpbusds` (matmul_q2_0_vnni.c's `_mm512_dpbusds_epi32`) reproducibly
 * faults with SIGILL on this host (clang-compiled code happens not to
 * trigger it — almost certainly differing register/instruction scheduling
 * around the same faulting opcode, not a difference in HOST capability, so
 * this cannot be trusted as "clang is safe, gcc isn't"). Execute one real
 * VNNI dot-product instruction under a SIGILL trap, same pattern as the
 * VBMI check, before any caller trusts the CPUID-reported bit.
 */
static bool verify_avx512vnni_executable(void) {
    struct sigaction sa, old_sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = vnni_test_sigill_handler;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGILL, &sa, &old_sa) != 0) return true; /* can't test; trust CPUID */

    bool ok = true;
    if (sigsetjmp(g_vnni_test_jmpbuf, 1) == 0) {
        __m512i acc = _mm512_setzero_si512();
        __m512i a   = _mm512_set1_epi8(1);
        __m512i b   = _mm512_set1_epi8(1);
        acc         = _mm512_dpbusds_epi32(acc, a, b);
        int32_t buf[16];
        _mm512_storeu_si512((void *)buf, acc);
        /* vpdpbusd sums the FOUR adjacent u8*s8 products of each 32-bit
         * lane: 1*1*4 = 4. (2026-10-21: this compared against 64, so the
         * check failed on every VNNI host and silently disabled every
         * runtime-gated VNNI kernel — see mistakes.md.) */
        if (buf[0] != 4) ok = false;
    } else {
        ok = false;
    }
    sigaction(SIGILL, &old_sa, NULL);
    return ok;
}
#endif /* TN_HAS_AVX512VNNI */
#endif /* TN_ARCH_X86 */

/* ── ARM feature detection ────────────────────────────────────────────────── */
#if TN_ARCH_ARM

#if TN_POSIX && !TN_APPLE
#include <sys/auxv.h>

static void detect_arm_linux(TnCpuFeatures *f) {
    f->neon = true; /* mandatory on AArch64 */
    tn_cpu_decode_arm_hwcap(f, getauxval(AT_HWCAP), getauxval(AT_HWCAP2));
}
#endif /* TN_POSIX && !TN_APPLE */

#if TN_APPLE
#include <sys/sysctl.h>

static bool sysctl_bool(const char *name) {
    int val   = 0;
    size_t sz = sizeof(val);
    return sysctlbyname(name, &val, &sz, NULL, 0) == 0 && val != 0;
}

static void detect_arm_apple(TnCpuFeatures *f) {
    f->neon          = true; /* baseline on all Apple Silicon */
    f->apple_silicon = true;
    f->arm_dotprod   = sysctl_bool("hw.optional.arm.FEAT_DotProd");
    f->arm_sve2      = false; /* Apple does not expose SVE2 */
    f->arm_bf16      = sysctl_bool("hw.optional.arm.FEAT_BF16");
}
#endif /* TN_APPLE */

#endif /* TN_ARCH_ARM */

/* ── Cached result ────────────────────────────────────────────────────────── */
static TnCpuFeatures g_features;
static bool g_detected = false;

/* CPUID-reported support isn't sufficient on some virtualized hosts: verify that the VBMI and VNNI
 * instructions actually execute before trusting the bits anywhere else in the engine (see
 * verify_avx512vbmi_executable and verify_avx512vnni_executable). */
#if TN_ARCH_X86
static void verify_x86_executable(TnCpuFeatures *f) {
#if TN_HAS_AVX512VBMI
    if (f->avx512vbmi && !verify_avx512vbmi_executable()) f->avx512vbmi = false;
#endif
#if TN_HAS_AVX512VNNI
    if (f->avx512vnni && !verify_avx512vnni_executable()) f->avx512vnni = false;
#endif
    (void)f;
}
#endif

static void detect_platform(TnCpuFeatures *f) {
#if TN_ARCH_X86
    detect_x86(f);
    verify_x86_executable(f);
#endif
#if TN_ARCH_ARM
#if TN_APPLE
    detect_arm_apple(f);
#elif TN_POSIX
    detect_arm_linux(f);
#endif
#endif
    (void)f;
}

const TnCpuFeatures *tn_cpu_features_detect(void) {
    if (g_detected) return &g_features;
    memset(&g_features, 0, sizeof(g_features));
    detect_platform(&g_features);

    /* Populate best_backend name */
    const char *name = tn_cpu_best_backend_name(&g_features);
    strncpy(g_features.best_backend, name, sizeof(g_features.best_backend) - 1);
    g_features.best_backend[sizeof(g_features.best_backend) - 1] = '\0';

    g_detected = true;
    return &g_features;
}

const char *tn_cpu_best_backend_name(const TnCpuFeatures *f) {
    /* x86 priority: AVX-512 VNNI > AVX-VNNI > AVX-512F > AVX2 > Scalar */
    if (f->avx512vnni) return "AVX-512 VNNI";
    if (f->avx_vnni) return "AVX-VNNI";
    if (f->avx512f) return "AVX-512F";
    if (f->avx2) return "AVX2";

    /* ARM priority: DOTPROD > NEON > Scalar */
    if (f->arm_dotprod) return "NEON+dotprod";
    if (f->neon) return "NEON";

    return "Scalar";
}

static const char *yes_no(bool v) {
    return v ? "YES" : "no";
}

#if TN_ARCH_X86
static void report_x86(const TnCpuFeatures *f) {
    printf("  [x86-64]\n");
    printf("  AVX2         : %s\n", yes_no(f->avx2));
    printf("  AVX-512F     : %s\n", yes_no(f->avx512f));
    printf("  AVX-512 BW   : %s  <-- byte/word ops, vpermt2w LUT kernel\n", yes_no(f->avx512bw));
    printf("  AVX-512 VNNI : %s  <-- ternary int8 kernel (64 MACs/cycle)\n", yes_no(f->avx512vnni));
    printf("  AVX-VNNI     : %s  <-- 256-bit int8 kernel (32 MACs/cycle)\n", yes_no(f->avx_vnni));
    printf("  AVX-512 BF16 : %s\n", yes_no(f->avx512bf16));
    printf("  AVX-512 FP16 : %s\n", yes_no(f->avx512fp16));
    printf("  AVX-512 VBMI : %s\n", yes_no(f->avx512vbmi));
}
#endif

#if TN_ARCH_ARM
static void report_arm(const TnCpuFeatures *f) {
    printf("  [ARM]\n");
    printf("  NEON         : %s\n", yes_no(f->neon));
    printf("  Dotprod      : %s  <-- SDOT int8 kernel (ARM VNNI equiv)\n", yes_no(f->arm_dotprod));
    printf("  SVE2         : %s\n", yes_no(f->arm_sve2));
    printf("  BF16         : %s\n", yes_no(f->arm_bf16));
    printf("  Apple Silicon: %s\n", yes_no(f->apple_silicon));
}
#endif

void tn_cpu_features_report(const TnCpuFeatures *f) {
    printf("CPU Feature Detection:\n");
#if TN_ARCH_X86
    report_x86(f);
#endif
#if TN_ARCH_ARM
    report_arm(f);
#endif
    printf("  Best backend : %s\n", tn_cpu_best_backend_name(f));
}
