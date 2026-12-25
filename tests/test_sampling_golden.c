/*
 * tests/test_sampling_golden.c — differential golden for the sampling helpers that were split to
 * stay under the complexity limits (sampler_settings_sanitize, sampler_apply_penalties,
 * sampler_apply_truncation, sample_top_k, watermark_detect). Each check hashes the exact output
 * bits over a deterministic sweep; the constants were recorded from the code before the split.
 * Set PZ_GOLDEN_PRINT=1 to print the current hashes instead of comparing.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "sampling/rng.h"
#include "sampling/sampler_chain.h"
#include "sampling/sampling.h"
#include "sampling/watermark.h"
#include "test_harness.h"

static uint64_t hash_u64(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; i++) {
        h ^= (v >> (8 * i)) & 0xff;
        h *= 0x100000001b3ULL;
    }
    return h;
}
static uint64_t hash_f32(uint64_t h, float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return hash_u64(h, u);
}
static uint64_t hash_f64(uint64_t h, double f) {
    uint64_t u;
    memcpy(&u, &f, 8);
    return hash_u64(h, u);
}

static uint64_t g_rng = 0x1234567ULL;
static uint32_t rnd(void) {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(g_rng >> 33);
}
/* A multiple of 1/1024 above `lo`: the product is exact, so a fused multiply-add (gcc) and a
 * separate multiply and add (clang) give the same bits and the test inputs match on both. */
static float rndf(float lo, float hi) {
    return lo + (float)(rnd() % (unsigned)((hi - lo) * 1024.f + 1.f)) * (1.f / 1024.f);
}

static const float SPECIAL[] = {0.f,     1.f,      -1.f,    0.5f,  2.f, -2.f,     5.f,
                                10.f,    10.5f,    0.01f,   0.99f, NAN, INFINITY, -INFINITY,
                                2.0001f, -2.0001f, 5.0001f, 1e-7f, 3.f};
#define NSPECIAL ((int)(sizeof(SPECIAL) / sizeof(SPECIAL[0])))

static uint64_t hash_settings(uint64_t h, const SamplerSettings *s) {
    h = hash_f32(h, s->temperature);
    h = hash_f32(h, s->top_p);
    h = hash_u64(h, (uint64_t)(int64_t)s->top_k);
    h = hash_f32(h, s->min_p);
    h = hash_f32(h, s->repetition_penalty);
    h = hash_f32(h, s->presence_penalty);
    h = hash_f32(h, s->frequency_penalty);
    return hash_u64(h, (uint64_t)(int64_t)s->penalty_last_n);
}

static void set_field(SamplerSettings *s, int field, float f, int iv) {
    float *fp[8] = {&s->temperature,
                    &s->top_p,
                    NULL,
                    &s->min_p,
                    &s->repetition_penalty,
                    &s->presence_penalty,
                    &s->frequency_penalty,
                    NULL};
    if (fp[field])
        *fp[field] = f;
    else if (field == 2)
        s->top_k = iv;
    else
        s->penalty_last_n = iv;
}

static uint64_t run_sanitize(void) {
    uint64_t h = 0xcbf29ce484222325ULL;
    g_rng      = 0x1234567ULL;
    for (int field = 0; field < 8; field++) {
        for (int v = 0; v < NSPECIAL; v++) {
            SamplerSettings s;
            sampler_settings_default(&s);
            set_field(&s, field, SPECIAL[v], (v - 9) * 3);
            sampler_settings_sanitize(&s);
            h = hash_settings(h, &s);
        }
    }
    for (int i = 0; i < 3000; i++) {
        SamplerSettings s = {SPECIAL[rnd() % NSPECIAL], SPECIAL[rnd() % NSPECIAL],
                             (int)(rnd() % 9) - 4,      SPECIAL[rnd() % NSPECIAL],
                             SPECIAL[rnd() % NSPECIAL], SPECIAL[rnd() % NSPECIAL],
                             SPECIAL[rnd() % NSPECIAL], (int)(rnd() % 9) - 4};
        sampler_settings_sanitize(&s);
        h = hash_settings(h, &s);
    }
    return h;
}

static uint64_t run_penalties(void) {
    uint64_t h = 0xcbf29ce484222325ULL;
    g_rng      = 0x1234567ULL;
    for (int i = 0; i < 4000; i++) {
        enum { V = 24 };
        float lg[V];
        int hist[40];
        for (int j = 0; j < V; j++) lg[j] = rndf(-3.f, 3.f) * (j % 5 == 0 ? 0.f : 1.f);
        int nh = (int)(rnd() % 41);
        for (int j = 0; j < nh; j++) hist[j] = (int)(rnd() % 30) - 3; /* some out of range */
        SamplerSettings s;
        sampler_settings_default(&s);
        s.repetition_penalty = (rnd() & 1) ? 1.f : rndf(0.5f, 2.f);
        /* quarter multiples: the products are exact, so a fused multiply-add cannot change bits */
        s.presence_penalty  = (float)((int)(rnd() % 9) - 4) * 0.25f;
        s.frequency_penalty = (float)((int)(rnd() % 9) - 4) * 0.25f;
        s.penalty_last_n    = (int)(rnd() % 12) - 1;
        int vocab           = (rnd() % 8 == 0) ? 10 : V;
        sampler_apply_penalties(lg, vocab, &s, nh ? hist : NULL, nh);
        for (int j = 0; j < V; j++) h = hash_f32(h, lg[j]);
    }
    return h;
}

static uint64_t run_truncation(void) {
    uint64_t h = 0xcbf29ce484222325ULL;
    g_rng      = 0x1234567ULL;
    for (int i = 0; i < 4000; i++) {
        enum { V = 32 };
        float lg[V];
        for (int j = 0; j < V; j++) lg[j] = (rnd() % 4 == 0) ? 1.f : rndf(-4.f, 4.f);
        int top_k   = (int)(rnd() % 40) - 2;
        float min_p = SPECIAL[rnd() % NSPECIAL];
        float temp  = SPECIAL[rnd() % NSPECIAL];
        int vocab   = (rnd() % 10 == 0) ? 0 : (int)(rnd() % V) + 1;
        sampler_apply_truncation(lg, vocab, top_k, min_p, temp);
        for (int j = 0; j < V; j++) h = hash_f32(h, lg[j]);
    }
    return h;
}

static uint64_t run_top_k(void) {
    uint64_t h = 0xcbf29ce484222325ULL;
    g_rng      = 0x1234567ULL;
    for (int i = 0; i < 4000; i++) {
        enum { V = 40 };
        float lg[V];
        for (int j = 0; j < V; j++) lg[j] = (rnd() % 5 == 0) ? 0.5f : rndf(-5.f, 5.f);
        int vocab             = (int)(rnd() % V) + 1;
        int k                 = (int)(rnd() % 50) - 3;
        unsigned long long st = 77ULL + (unsigned)i;
        h                     = hash_u64(h, (uint64_t)(int64_t)sample_top_k(lg, vocab, k, &st));
        h                     = hash_u64(h, st);
    }
    return h;
}

static uint64_t run_detect(void) {
    uint64_t h = 0xcbf29ce484222325ULL;
    g_rng      = 0x1234567ULL;
    for (int i = 0; i < 3000; i++) {
        int toks[60];
        int n = (int)(rnd() % 61);
        for (int j = 0; j < n; j++)
            toks[j] = (rnd() % 7 == 0) ? -(int)(rnd() % 5) : (int)(rnd() % 12);
        WatermarkConfig wm;
        watermark_config_default(&wm);
        wm.key   = rnd();
        wm.gamma = (i % 11 == 0) ? 0.f : rndf(0.05f, 0.95f);
        WatermarkResult r;
        memset(&r, 0xAB, sizeof r);
        watermark_detect((i % 97 == 0) ? NULL : &wm, (i % 89 == 0) ? NULL : toks, n, &r);
        h = hash_u64(h, (uint64_t)(int64_t)r.n_scored);
        h = hash_u64(h, (uint64_t)(int64_t)r.n_green);
        h = hash_f64(h, r.z_score);
        h = hash_f64(h, r.green_fraction);
    }
    return h;
}

static void check(const char *name, uint64_t got, uint64_t want) {
    if (getenv("PZ_GOLDEN_PRINT")) {
        printf("%s 0x%016llxULL\n", name, (unsigned long long)got);
        return;
    }
    TEST_ASSERT(got == want, name);
}

int main(void) {
    check("sanitize", run_sanitize(), 0xb48ebb287b90a133ULL);
    check("penalties", run_penalties(), 0x9ab9403dd8d00764ULL);
    check("truncation", run_truncation(), 0xe6e6108d84b3344bULL);
    check("top_k", run_top_k(), 0xcbf54723b631fc3cULL);
    check("detect", run_detect(), 0x0e8211954969e026ULL);
    TEST_SUMMARY();
}
