/*
 * tests/test_weights_map_golden.c -- weights_map over dense (with and without sub-norms), invalid
 * scale mode, zero and several layers, MoE (with a dense prefix, experts and a shared expert) and
 * MLA configurations, for EVERY buffer size from 0 up to 130 bytes past the first size that maps
 * (so every bounds check and every alignment pad is the failing one in turn). The buffer is a
 * heap block of exactly that size, so a read or write past it is an ASan failure. The hash covers
 * the return code, the byte offset of every mapped pointer, the raw bits of every copied scale and
 * which classifier tables were built. Recorded from the macro-based weights_map before it was
 * rewritten around a cursor.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/moe_weights.h"
#include "core/weights.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x6724d89bef21d141ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix_u32(uint32_t v) {
    const unsigned char *b = (const unsigned char *)&v;
    for (size_t i = 0; i < sizeof(v); i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static void mix_ptr(const void *p, const tn_i8 *base) {
    mix_u32(p ? (uint32_t)((const tn_i8 *)p - base) : 0xFFFFFFFFu);
}

static void mix_scale(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    mix_u32(bits);
}

typedef struct {
    int scale_mode, n_layers, moe, mla;
} Shape;

static void mix_dense(const TransformerWeights *w, int l, const tn_i8 *b) {
    mix_ptr(w->attn.norm[l], b);
    mix_ptr(w->ffn.norm[l], b);
    mix_ptr(w->attn.wq[l], b);
    mix_ptr(w->attn.wk[l], b);
    mix_ptr(w->attn.wv[l], b);
    mix_ptr(w->attn.wo[l], b);
    mix_ptr(w->attn.sub_norm[l], b);
    mix_ptr(w->ffn.w1[l], b);
    mix_ptr(w->ffn.w2[l], b);
    mix_ptr(w->ffn.w3[l], b);
    mix_ptr(w->ffn.sub_norm[l], b);
    mix_scale(w->attn.sq[l]);
    mix_scale(w->attn.sk[l]);
    mix_scale(w->attn.sv[l]);
    mix_scale(w->attn.so[l]);
    mix_scale(w->ffn.s1[l]);
    mix_scale(w->ffn.s2[l]);
    mix_scale(w->ffn.s3[l]);
}

static void mix_mla(const TransformerWeights *w, int l, const tn_i8 *b) {
    mix_ptr(w->mla.wq[l], b);
    mix_ptr(w->mla.wkv_a[l], b);
    mix_ptr(w->mla.wkv_b[l], b);
    mix_scale(w->mla.sq[l]);
    mix_scale(w->mla.skv_a[l]);
    mix_scale(w->mla.skv_b[l]);
}

static void mix_moe(const TransformerWeights *w, int l, int ne, const tn_i8 *b) {
    mix_ptr(w->moe.gate_w[l], b);
    mix_scale(w->moe.gate_s[l]);
    for (int e = 0; e < ne; e++) {
        mix_ptr(w->moe.w1[l][e], b);
        mix_ptr(w->moe.w2[l][e], b);
        mix_ptr(w->moe.w3[l][e], b);
        mix_scale(w->moe.s1[l][e]);
        mix_scale(w->moe.s2[l][e]);
        mix_scale(w->moe.s3[l][e]);
    }
    if (w->shared.w1) {
        mix_ptr(w->shared.w1[l], b);
        mix_ptr(w->shared.w2[l], b);
        mix_ptr(w->shared.w3[l], b);
    }
}

static void mix_state(const TransformerWeights *w, const Config *cfg, const MoEConfig *mc,
                      const tn_i8 *b) {
    mix_ptr(w->token_embedding_table, b);
    mix_ptr(w->rms_final_weight, b);
    mix_u32((uint32_t)w->layers_are_ternary);
    mix_u32(w->cls.w == w->token_embedding_table);
    mix_u32(w->cls.is_ternary);
    mix_scale(w->cls.scale);
    mix_u32(w->cls.i8 != NULL);
    mix_u32(w->cls.i4 != NULL);
    for (int l = 0; l < cfg->n_layers; l++) {
        mix_dense(w, l, b);
        if (mc->mla.enabled) mix_mla(w, l, b);
        if (mc->is_moe && l >= mc->first_k_dense_replace) mix_moe(w, l, mc->num_experts, b);
    }
}

static void setup(const Shape *sh, Config *cfg, MoEConfig *mc) {
    memset(cfg, 0, sizeof(*cfg));
    memset(mc, 0, sizeof(*mc));
    cfg->dim        = 8;
    cfg->hidden_dim = 16;
    cfg->n_layers   = sh->n_layers;
    cfg->n_heads    = 2;
    cfg->n_kv_heads = 1;
    cfg->vocab_size = 16;
    cfg->scale_mode = sh->scale_mode;
    if (sh->moe) {
        mc->is_moe                   = true;
        mc->num_experts              = 2;
        mc->expert_hidden_dim        = 8;
        mc->first_k_dense_replace    = 1;
        mc->n_shared_experts         = sh->moe == 2;
        mc->shared_expert_hidden_dim = 8;
    }
    if (sh->mla) {
        mc->mla.enabled          = 1;
        mc->mla.kv_lora_rank     = 4;
        mc->mla.qk_nope_head_dim = 4;
        mc->mla.qk_rope_head_dim = 2;
        mc->mla.v_head_dim       = 4;
    }
}

/* Maps `size` bytes of the pattern buffer; returns the return code. */
static int map_once(const Shape *sh, size_t size) {
    Config cfg;
    MoEConfig mc;
    TransformerWeights w;
    setup(sh, &cfg, &mc);
    tn_i8 *data = (tn_i8 *)malloc(size ? size : 1);
    for (size_t i = 0; i < size; i++) data[i] = (tn_i8)((i * 37 + 11) & 0x3f);
    memset(&w, 0, sizeof(w));
    int rc = (int)weights_alloc_pointers(&w, &cfg);
    if (rc == 0) rc = (int)moe_weights_alloc(&w, &cfg, &mc);
    if (rc == 0) {
        rc = (int)weights_map(&w, &cfg, sh->moe || sh->mla ? &mc : NULL, data, size);
        mix_u32((uint32_t)rc);
        mix_state(&w, &cfg, &mc, data);
    }
    w.expert_quant.present = true; /* the expert pointers are views into `data`: do not free them */
    moe_weights_free(&w, &mc);
    weights_free_pointers(&w);
    free(data);
    return rc;
}

static void sweep(const Shape *sh) {
    size_t first_ok = 0;
    while (first_ok < 5000 && map_once(sh, first_ok) != 0) first_ok++;
    for (size_t size = 0; size <= first_ok + 130; size++) (void)map_once(sh, size);
    mix_u32((uint32_t)first_ok);
}

static void test_sweeps(void) {
    static const Shape SHAPES[] = {
        {0, 2, 0, 0}, {0, 0, 0, 0}, {0, 1, 0, 0}, {0, 3, 0, 0}, {2, 2, 0, 0}, {1, 2, 0, 0},
        {1, 0, 0, 0}, {2, 3, 1, 0}, {2, 3, 2, 0}, {2, 2, 1, 1}, {0, 2, 2, 1},
    };
    for (size_t i = 0; i < sizeof(SHAPES) / sizeof(SHAPES[0]); i++) sweep(&SHAPES[i]);
    TEST_ASSERT(1, "all shapes and sizes mapped");
}

static void test_hash(void) {
    if (getenv("WEIGHTS_MAP_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "weights_map results match the recorded hash");
}

int main(void) {
    printf("=== weights_map golden ===\n");
    RUN_TEST(test_sweeps);
    RUN_TEST(test_hash);
    TEST_SUMMARY();
}
