/*
 * tests/test_hw_projection.c — the hardware profile before and after a model is loaded, and the
 * DRAM bandwidth probe's buffer sizing against a verbatim copy of the code it was lifted out of
 * (400,000 (L3, free RAM, threads) tuples including the 512 MB / 2 GB clamps).
 *
 * Issue #128: the profile used to print Data/token, Model in L3 and the ceiling before the model
 * file was read, from BitNet-2B constants (1149 MB for a 138 MB model). Now init leaves them
 * zero, the startup box has no such rows, and the figures come from the loaded model's bytes.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "core/log.h"
#include "runtime/hardware_profile.h"
#include "test_harness.h"

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint64_t rnd(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return g_rng;
}

/* The bandwidth probe's buffer sizing, verbatim from probe_dram_bandwidth before it was lifted. */
static size_t ref_bw_buffer(size_t l3, size_t free_ram_hint, int n_threads) {
    size_t total = (l3 > 0) ? 4 * l3 : 0;
    if (total < 512ULL * 1024 * 1024) total = 512ULL * 1024 * 1024;
    if (total > 2048ULL * 1024 * 1024) total = 2048ULL * 1024 * 1024;
    if (free_ram_hint > 0 && total > free_ram_hint / 4) total = free_ram_hint / 4;
    size_t per_thread = (total / (size_t)n_threads) & ~(size_t)4095;
    if (per_thread < 4096) return 0;
    return per_thread;
}

static void test_bw_buffer(void) {
    static const size_t EDGE[] = {0,
                                  1,
                                  4095,
                                  4096,
                                  8191,
                                  64ULL << 20,
                                  128ULL << 20,
                                  129ULL << 20,
                                  512ULL << 20,
                                  513ULL << 20,
                                  2048ULL << 20,
                                  4096ULL << 20,
                                  (size_t)1 << 40};
    int bad                    = 0;
    for (int t = 0; t < 400000; t++) {
        size_t l3   = rnd() % 4 == 0 ? EDGE[rnd() % (sizeof EDGE / sizeof EDGE[0])]
                                     : (size_t)(rnd() % (1ULL << 33));
        size_t free = rnd() % 4 == 0 ? EDGE[rnd() % (sizeof EDGE / sizeof EDGE[0])]
                                     : (size_t)(rnd() % (1ULL << 36));
        int threads = 1 + (int)(rnd() % 8);
        if (tn_hw_bw_buffer_bytes(l3, free, threads) != ref_bw_buffer(l3, free, threads)) bad++;
    }
    TEST_ASSERT(bad == 0, "probe buffer size equals the reference for every tuple");
}

static void test_init_has_no_model_figures(void) {
    const TnHardwareProfile *hp = tn_hardware_profile_init();
    TEST_ASSERT(hp != NULL, "profile initialises");
    TEST_ASSERT(hp->weight_bytes_per_tok == 0.0, "no bytes per token before a model is loaded");
    TEST_ASSERT(hp->theoretical_ceiling == 0.0, "no ceiling before a model is loaded");
    TEST_ASSERT(!hp->model_fits_l3, "no L3 verdict before a model is loaded");
    TEST_ASSERT(strstr(hp->summary, "ceiling") == NULL, "summary carries no ceiling");
    char threads[16];
    snprintf(threads, sizeof threads, "%dT", hp->optimal_threads);
    TEST_ASSERT(strstr(hp->summary, threads) == NULL, "summary carries no thread count");
    tn_hardware_profile_set_classifier(TN_CLS_INT8);
    TEST_ASSERT(hp->weight_bytes_per_tok == 0.0, "--classifier does not invent model bytes");
}

static void test_box_has_no_model_rows(void) {
    char path[] = "/tmp/pz_hwbox_XXXXXX";
    int fd      = mkstemp(path);
    TEST_ASSERT(fd >= 0, "temp file");
    FILE *f = fdopen(fd, "w+");
    int out = dup(1);
    fflush(stdout);
    tn_log_set_status_to_stderr(0);
    dup2(fileno(f), 1);
    tn_hardware_profile_report(tn_hardware_profile_get());
    fflush(stdout);
    dup2(out, 1);
    close(out);
    char text[4096] = {0};
    rewind(f);
    size_t n = fread(text, 1, sizeof text - 1, f);
    text[n]  = 0;
    fclose(f);
    unlink(path);
    TEST_ASSERT(strstr(text, "SIMD backend") != NULL, "box prints the hardware rows");
    TEST_ASSERT(strstr(text, "Data/token") == NULL, "box has no Data/token row");
    TEST_ASSERT(strstr(text, "Model in L3") == NULL, "box has no Model in L3 row");
    TEST_ASSERT(strstr(text, "Ceiling") == NULL, "box has no Ceiling row");
}

static void test_loaded_model_figures(void) {
    const TnHardwareProfile *hp = tn_hardware_profile_get();
    double mb                   = 1024.0 * 1024.0;
    double l3                   = (double)hp->l3_cache_bytes;
    double small                = l3 > 0.0 ? l3 / 2.0 : 100.0 * mb;
    tn_hardware_profile_set_model_bytes(small, small / 4.0);
    TEST_ASSERT(hp->weight_bytes_per_tok == small, "bytes per token from the loaded model");
    TEST_ASSERT(hp->model_fits_l3 == (l3 >= small), "L3 verdict from the loaded model");
    if (hp->measured_bw_gbps > 0.0)
        TEST_ASSERT(hp->theoretical_ceiling == hp->measured_bw_gbps * 1e9 / small,
                    "ceiling is bandwidth over the loaded model's bytes");
    char line[256];
    tn_hardware_profile_format_model(line, sizeof line, hp);
    TEST_ASSERT(strstr(line, hp->model_fits_l3 ? "Model in L3: YES" : "Model in L3: no") != NULL,
                "line states the L3 verdict");
    tn_hardware_profile_set_model_bytes(l3 * 4.0 + 100.0 * mb, 0.0);
    TEST_ASSERT(!hp->model_fits_l3, "a model larger than L3 does not fit");
    tn_hardware_profile_format_model(line, sizeof line, hp);
    TEST_ASSERT(strstr(line, "Model in L3: no") != NULL, "line says no for a model above L3");
}

int main(void) {
    printf("=== hardware profile projections ===\n");
    char dir[] = "/tmp/pz_hwcache_XXXXXX";
    TEST_ASSERT(mkdtemp(dir) != NULL, "cache dir");
    setenv("PZ_CACHE_DIR", dir, 1); /* the bandwidth cache must not touch the user's home */
    RUN_TEST(test_init_has_no_model_figures);
    RUN_TEST(test_box_has_no_model_rows);
    RUN_TEST(test_loaded_model_figures);
    RUN_TEST(test_bw_buffer);
    TEST_SUMMARY();
}
