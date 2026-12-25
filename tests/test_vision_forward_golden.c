/*
 * tests/test_vision_forward_golden.c -- vision_encoder_forward and vision_projector_forward_batch
 * before and after their long functions were split into steps. Generated weights and inputs are
 * multiples of 1/16 (so the dot products are exact however the compiler fuses multiply-adds); the
 * encoder runs on several shapes (one patch, one head per channel, a width that is not a multiple
 * of 8, several layers), the projector in two-layer mode and in pixel-shuffle mode (square and
 * non-square patch counts, a scale factor larger than the grid). Every output float is rounded to
 * 1/100 and hashed; the hash was recorded from the original on gcc and clang, and re-recorded
 * on 2026-12-25 when the two-layer projector began applying GELU instead of SiLU (the old hash
 * still came out of the old projector, so nothing else moved).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "multimodal/vision_encoder.h"
#include "multimodal/vision_projector.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x56f2ed9ddd362ed5ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix_i(long long v) {
    const unsigned char *b = (const unsigned char *)&v;
    for (size_t i = 0; i < sizeof v; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static int g_nonfinite; /* outputs that were NaN or infinite (they are not hashed) */
static void mix_floats(const float *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(p[i])) {
            g_nonfinite++;
            continue;
        }
        mix_i(lround((double)p[i] * 100.0));
    }
}

static unsigned long long g_rng = 0x9e3779b97f4a7c15ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

/* n floats that are multiples of 1/16 in [-span/16, span/16]. */
static float *gen(size_t n, int span) {
    float *p = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++)
        p[i] = (float)((int)rnd((unsigned)(2 * span + 1)) - span) / 16.0f;
    return p;
}

/* n floats that are multiples of 1/8 in [0.5, 1.5] (norm weights). */
static float *gen_norm(size_t n) {
    float *p = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = (float)(4 + rnd(9)) / 8.0f;
    return p;
}

static float **gen_layers(int layers, size_t n, int span) {
    float **t = (float **)malloc((size_t)layers * sizeof(float *));
    for (int l = 0; l < layers; l++) t[l] = gen(n, span);
    return t;
}

static float **gen_norm_layers(int layers, size_t n) {
    float **t = (float **)malloc((size_t)layers * sizeof(float *));
    for (int l = 0; l < layers; l++) t[l] = gen_norm(n);
    return t;
}

static void free_layers(float **t, int layers) {
    for (int l = 0; l < layers; l++) free(t[l]);
    free(t);
}

static void run_encoder(const VisionConfig *c) {
    size_t D = (size_t)c->embed_dim, HD = (size_t)c->hidden_dim, P = (size_t)c->num_patches;
    VisionWeights w;
    memset(&w, 0, sizeof w);
    w.patch_proj_w     = gen(D * (size_t)c->patch_dim, 3);
    w.patch_proj_b     = gen(D, 4);
    w.pos_embed        = gen(P * D, 4);
    w.wq               = gen_layers(c->n_layers, D * D, 3);
    w.wk               = gen_layers(c->n_layers, D * D, 3);
    w.wv               = gen_layers(c->n_layers, D * D, 3);
    w.wo               = gen_layers(c->n_layers, D * D, 3);
    w.w1               = gen_layers(c->n_layers, HD * D, 3);
    w.w2               = gen_layers(c->n_layers, D * HD, 3);
    w.w3               = gen_layers(c->n_layers, HD * D, 3);
    w.rms_att_weight   = gen_norm_layers(c->n_layers, D);
    w.rms_ffn_weight   = gen_norm_layers(c->n_layers, D);
    w.rms_final_weight = gen_norm(D);
    float *patches     = gen(P * (size_t)c->patch_dim, 16);
    float *out         = (float *)malloc(P * D * sizeof(float));
    memset(out, 0, P * D * sizeof(float));
    vision_encoder_forward(out, patches, c, &w, NULL);
    mix_floats(out, P * D);
    free(out);
    free(patches);
    free(w.patch_proj_w);
    free(w.patch_proj_b);
    free(w.pos_embed);
    free_layers(w.wq, c->n_layers);
    free_layers(w.wk, c->n_layers);
    free_layers(w.wv, c->n_layers);
    free_layers(w.wo, c->n_layers);
    free_layers(w.w1, c->n_layers);
    free_layers(w.w2, c->n_layers);
    free_layers(w.w3, c->n_layers);
    free_layers(w.rms_att_weight, c->n_layers);
    free_layers(w.rms_ffn_weight, c->n_layers);
    free(w.rms_final_weight);
}

static void test_encoder(void) {
    /* patch_dim, embed, hidden, layers, heads, patches; RMSNorm + SwiGLU variant, default eps */
    static const VisionConfig CFGS[] = {
        {8, 8, 8, 1, 1, 1, 0, 0, 0.0f},   {12, 8, 16, 2, 2, 4, 0, 0, 0.0f},
        {5, 16, 16, 1, 4, 3, 0, 0, 0.0f}, {16, 8, 8, 2, 8, 5, 0, 0, 0.0f},
        {9, 12, 8, 1, 3, 2, 0, 0, 0.0f},  {24, 16, 24, 3, 2, 6, 0, 0, 0.0f}};
    for (size_t i = 0; i < sizeof CFGS / sizeof CFGS[0]; i++) run_encoder(&CFGS[i]);
    TEST_ASSERT(1, "encoder shapes run");
}

typedef struct {
    int vd, ld, hd, sf, patches, bias;
} ProjCase;

static void run_projector(const ProjCase *pc) {
    VisionProjector pr;
    memset(&pr, 0, sizeof pr);
    pr.vision_dim   = pc->vd;
    pr.llm_dim      = pc->ld;
    pr.hidden_dim   = pc->hd;
    pr.scale_factor = pc->sf;
    size_t sh       = (size_t)pc->vd * (pc->sf > 1 ? (size_t)pc->sf * pc->sf : 1);
    if (pc->hd > 0) {
        pr.w_down = gen((size_t)pc->hd * pc->vd, 3);
        pr.w_up   = gen((size_t)pc->ld * pc->hd, 3);
        if (pc->bias) {
            pr.bias_down = gen((size_t)pc->hd, 4);
            pr.bias_up   = gen((size_t)pc->ld, 4);
        }
    } else {
        pr.w_up = gen((size_t)pc->ld * sh, 3);
        if (pc->bias) pr.bias_up = gen((size_t)pc->ld, 4);
    }
    float *patches = gen((size_t)pc->patches * pc->vd, 16);
    size_t n_out   = (size_t)pc->patches * pc->ld; /* room for the largest token count */
    float *out     = (float *)malloc(n_out * sizeof(float));
    for (size_t i = 0; i < n_out; i++) out[i] = -7.0f;
    vision_projector_forward_batch(out, patches, pc->patches, &pr, NULL);
    mix_floats(out, n_out);
    mix_i(vision_projector_output_tokens(&pr, pc->patches));
    free(out);
    free(patches);
    free(pr.w_down);
    free(pr.w_up);
    free(pr.bias_down);
    free(pr.bias_up);
}

static void test_projector(void) {
    /* vd, ld, hd, scale, patches, bias */
    static const ProjCase CASES[] = {
        {8, 4, 8, 1, 3, 1},  {8, 4, 8, 0, 5, 0},  {16, 3, 8, 1, 4, 1}, {4, 3, 0, 2, 16, 1},
        {4, 3, 0, 2, 16, 0}, {2, 5, 0, 3, 36, 1}, {4, 3, 0, 2, 20, 1}, {4, 3, 0, 5, 16, 1},
        {3, 2, 0, 2, 4, 1},  {8, 2, 0, 2, 64, 0}, {1, 1, 0, 2, 4, 1},  {4, 3, 0, 4, 16, 1},
    };
    for (size_t i = 0; i < sizeof CASES / sizeof CASES[0]; i++) run_projector(&CASES[i]);
    TEST_ASSERT(1, "projector cases run");
}

static void test_hash(void) {
    TEST_ASSERT_EQ(g_nonfinite, 0, "every output is finite");
    if (getenv("VISION_FWD_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "outputs match the recorded hash");
}

int main(void) {
    printf("=== vision forward golden ===\n");
    RUN_TEST(test_encoder);
    RUN_TEST(test_projector);
    RUN_TEST(test_hash);
    TEST_SUMMARY();
}
