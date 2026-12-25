/*
 * tests/test_gguf_moe_loaders_golden.c — weights_from_gguf_qwen3moe and
 * weights_from_gguf_deepseek2 over generated in-memory GGUF headers of two layers (DeepSeek: one
 * dense + one MoE layer with shared experts), every projection / norm / expert type the loaders
 * see plus some they reject,
 * and a required tensor dropped now and then. The hash covers the result code and, when loaded,
 * what each weight field points at (zero-copy offset into the file, or the contents of a buffer
 * the loader built), the per-layer type tags, scales and expert quant flags. Recorded from the
 * loaders before they were split into steps.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/gguf_reader.h"
#include "core/moe_config.h"
#include "core/moe_weights.h"
#include "core/weights.h"
#include "runtime/gguf_load_util.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x38acbd305f929351ull
#define N_CASES 1500
#define DIM 32
#define HIDDEN 64
#define VOCAB 64
#define HEADS 4
#define KV_HEADS 2
#define N_EXPERTS 3
#define EXP_HID 32
#define SHEXP_HID 32
#define LORA 32
#define NOPE 16
#define ROPE 8
#define VHEAD 16
#define QW_HEAD 16

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static void mix_int(long v) {
    mix(&v, sizeof v);
}

static uint64_t g_rng = 0x5eedf00d12345678ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

typedef struct {
    GGUFHeader *hdr;
    void *bufs[96];
    int n_bufs;
} Model;

static int g_drop, g_idx, g_ok[2];
static int dropped(void) {
    return g_idx++ == g_drop;
}

static size_t type_bytes(GGUFType t, size_t n) {
    if (t == GGUF_TYPE_F32) return n * 4;
    if (t == GGUF_TYPE_F16 || t == GGUF_TYPE_BF16) return n * 2;
    size_t q = gguf_ld_quant_bytes(t, n);
    return q ? q : n * 4;
}

static void add_tensor(Model *m, const char *name, GGUFType type, size_t n) {
    size_t bytes        = type_bytes(type, n);
    unsigned char *data = (unsigned char *)malloc(bytes + 64);
    for (size_t i = 0; i < bytes; i++) data[i] = (unsigned char)rnd(256);
    if (type == GGUF_TYPE_F32)
        for (size_t i = 0; i + 3 < bytes; i += 4) data[i + 3] = (unsigned char)(0x3C + rnd(4));
    m->bufs[m->n_bufs++] = data;
    GGUFTensor *t        = &m->hdr->tensors[m->hdr->n_tensors++];
    memset(t, 0, sizeof *t);
    snprintf(t->name, sizeof t->name, "%s", name);
    t->n_dims     = 1;
    t->dims[0]    = n;
    t->type       = type;
    t->data       = data;
    t->size_bytes = bytes;
}

static const GGUFType NORM_TYPES[] = {GGUF_TYPE_F32, GGUF_TYPE_F32, GGUF_TYPE_F16, GGUF_TYPE_BF16};
static const GGUFType PROJ_TYPES[] = {GGUF_TYPE_F16,  GGUF_TYPE_F32,  GGUF_TYPE_Q8_0,
                                      GGUF_TYPE_Q4_K, GGUF_TYPE_Q4_K, GGUF_TYPE_Q5_0,
                                      GGUF_TYPE_Q6_K, GGUF_TYPE_Q5_1};
static const GGUFType EXP_TYPES[]  = {GGUF_TYPE_Q4_K, GGUF_TYPE_Q5_1, GGUF_TYPE_Q6_K,
                                      GGUF_TYPE_Q8_0, GGUF_TYPE_Q4_K, GGUF_TYPE_F32};
#define COUNT(a) ((int)(sizeof(a) / sizeof((a)[0])))

static GGUFType pick(const GGUFType *set, int n) {
    return set[rnd((unsigned)n)];
}

static void add_norm(Model *m, const char *name, size_t n) {
    if (!dropped()) add_tensor(m, name, pick(NORM_TYPES, COUNT(NORM_TYPES)), n);
}
static void add_proj(Model *m, const char *name, size_t n) {
    if (!dropped()) add_tensor(m, name, pick(PROJ_TYPES, COUNT(PROJ_TYPES)), n);
}
static void add_router(Model *m, const char *name, size_t n) {
    if (dropped()) return;
    add_tensor(m, name, rnd(10) == 0 ? GGUF_TYPE_F16 : GGUF_TYPE_F32, n);
}
static void add_experts(Model *m, int l) {
    static const char *const K[] = {"gate", "up", "down"};
    char nm[96];
    for (int k = 0; k < 3; k++) {
        snprintf(nm, sizeof nm, "blk.%d.ffn_%s_exps.weight", l, K[k]);
        if (dropped()) continue;
        add_tensor(m, nm, pick(EXP_TYPES, COUNT(EXP_TYPES)), (size_t)N_EXPERTS * EXP_HID * DIM);
    }
}

#define NAME(fmt) (snprintf(nm, sizeof nm, "blk.%d." fmt, l), nm)

static void add_qwen_layer(Model *m, int l) {
    char nm[96];
    add_norm(m, NAME("attn_norm.weight"), DIM);
    add_norm(m, NAME("ffn_norm.weight"), DIM);
    add_norm(m, NAME("attn_q_norm.weight"), QW_HEAD);
    add_norm(m, NAME("attn_k_norm.weight"), QW_HEAD);
    add_proj(m, NAME("attn_q.weight"), (size_t)HEADS * QW_HEAD * DIM);
    add_proj(m, NAME("attn_k.weight"), (size_t)KV_HEADS * QW_HEAD * DIM);
    add_proj(m, NAME("attn_v.weight"), (size_t)KV_HEADS * QW_HEAD * DIM);
    add_proj(m, NAME("attn_output.weight"), (size_t)DIM * HEADS * QW_HEAD);
    add_router(m, NAME("ffn_gate_inp.weight"), (size_t)N_EXPERTS * DIM);
    add_experts(m, l);
}

static void add_ds_layer(Model *m, int l) {
    char nm[96];
    add_norm(m, NAME("attn_norm.weight"), DIM);
    add_norm(m, NAME("ffn_norm.weight"), DIM);
    add_norm(m, NAME("attn_kv_a_norm.weight"), LORA);
    add_proj(m, NAME("attn_q.weight"), (size_t)HEADS * (NOPE + ROPE) * DIM);
    add_proj(m, NAME("attn_kv_a_mqa.weight"), (size_t)(LORA + ROPE) * DIM);
    add_proj(m, NAME("attn_kv_b.weight"), (size_t)KV_HEADS * (NOPE + VHEAD) * LORA);
    add_proj(m, NAME("attn_output.weight"), (size_t)DIM * DIM);
    if (l == 0) {
        add_proj(m, NAME("ffn_gate.weight"), (size_t)HIDDEN * DIM);
        add_proj(m, NAME("ffn_down.weight"), (size_t)DIM * HIDDEN);
        add_proj(m, NAME("ffn_up.weight"), (size_t)HIDDEN * DIM);
        return;
    }
    add_router(m, NAME("ffn_gate_inp.weight"), (size_t)N_EXPERTS * DIM);
    add_experts(m, l);
    add_proj(m, NAME("ffn_gate_shexp.weight"), (size_t)SHEXP_HID * DIM);
    add_proj(m, NAME("ffn_down_shexp.weight"), (size_t)SHEXP_HID * DIM);
    add_proj(m, NAME("ffn_up_shexp.weight"), (size_t)SHEXP_HID * DIM);
}
#undef NAME

/* Where in the file a pointer lies: tensor index and offset, or -1 when the loader built it. */
static int locate(const Model *m, const void *p, long *off) {
    const unsigned char *b = (const unsigned char *)p;
    for (uint64_t i = 0; i < m->hdr->n_tensors; i++) {
        const unsigned char *d = (const unsigned char *)m->hdr->tensors[i].data;
        if (b >= d && b < d + m->hdr->tensors[i].size_bytes + 64) {
            *off = (long)(b - d);
            return (int)i;
        }
    }
    return -1;
}

/* NaN payloads depend on the compiler: hash NaNs as one canonical value. */
static void mix_floats(const void *p, size_t n) {
    const float *f = (const float *)p;
    for (size_t i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, &f[i], 4);
        if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x7fffffu)) u = 0x7fc00000u;
        mix(&u, 4);
    }
}

/* A float buffer (norm): identity, then its n floats. */
static void hash_floats(const Model *m, const void *p, size_t n) {
    long off = 0;
    int idx  = p ? locate(m, p, &off) : -2;
    mix_int(idx);
    mix_int(off);
    if (p) mix_floats(p, n);
}

/* A projection slot loaded from tensor `name`: a zero-copy offset, a raw Q4_K heap copy, or F32. */
static void hash_slot(const Model *m, const void *p, const char *name, size_t n, int ds) {
    const GGUFTensor *t = gguf_find_tensor(m->hdr, name);
    long off            = 0;
    int idx             = p ? locate(m, p, &off) : -2;
    mix_int(idx);
    mix_int(off);
    if (!p || idx >= 0) return;
    if (ds && t && t->type == GGUF_TYPE_Q4_K)
        mix(p, (n / 256) * 144);
    else
        mix_floats(p, n);
}

static void hash_experts(const Model *m, const TransformerWeights *w, int l) {
    long off = 0;
    mix_int(locate(m, w->moe.gate_w[l], &off));
    mix_int(off);
    mix(&w->moe.gate_s[l], 4);
    for (int e = 0; e < N_EXPERTS; e++) {
        const void *ps[3] = {w->moe.w1[l][e], w->moe.w3[l][e], w->moe.w2[l][e]};
        for (int k = 0; k < 3; k++) {
            mix_int(locate(m, ps[k], &off));
            mix_int(off);
        }
        mix(&w->moe.s1[l][e], 4);
        mix(&w->moe.s2[l][e], 4);
        mix(&w->moe.s3[l][e], 4);
    }
    mix_int(w->expert_quant.w2_per_layer[l]);
    mix_int(w->expert_quant.w13_per_layer[l]);
}

static void hash_common_tail(const Model *m, const TransformerWeights *w) {
    hash_floats(m, w->rms_final_weight, DIM);
    mix_int(w->expert_quant.w13_type);
    mix_int(w->expert_quant.w2_type);
    mix_int(w->expert_quant.present);
    mix_int(w->layers_are_ternary);
    mix_int(w->cls.is_ternary);
    mix(&w->cls.scale, 4);
}

static void hash_qwen_layer(const Model *m, const TransformerWeights *w, int l) {
    char nm[96];
    const WeightsAttn *a = &w->attn;
    hash_floats(m, a->norm[l], DIM);
    hash_floats(m, w->ffn.norm[l], DIM);
    hash_floats(m, w->qwen3moe.attn_q_norm[l], QW_HEAD);
    hash_floats(m, w->qwen3moe.attn_k_norm[l], QW_HEAD);
    tn_i8 *const f[4]  = {a->wq[l], a->wk[l], a->wv[l], a->wo[l]};
    const int ty[4]    = {a->wq_type[l], a->wk_type[l], a->wv_type[l], a->wo_type[l]};
    const float sc[4]  = {a->sq[l], a->sk[l], a->sv[l], a->so[l]};
    const char *nms[4] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"};
    const size_t n[4]  = {(size_t)HEADS * QW_HEAD * DIM, (size_t)KV_HEADS * QW_HEAD * DIM,
                          (size_t)KV_HEADS * QW_HEAD * DIM, (size_t)DIM * HEADS * QW_HEAD};
    for (int k = 0; k < 4; k++) {
        snprintf(nm, sizeof nm, "blk.%d.%s", l, nms[k]);
        mix_int(ty[k]);
        mix(&sc[k], 4);
        hash_slot(m, f[k], nm, n[k], 0);
    }
    hash_experts(m, w, l);
}

static void hash_ds_layer(const Model *m, const TransformerWeights *w, int l) {
    char nm[96];
    hash_floats(m, w->attn.norm[l], DIM);
    hash_floats(m, w->ffn.norm[l], DIM);
    hash_floats(m, w->attn.sub_norm[l], LORA);
    const char *nms[4] = {"attn_q.weight", "attn_kv_a_mqa.weight", "attn_kv_b.weight",
                          "attn_output.weight"};
    tn_i8 *const f[4]  = {w->mla.wq[l], w->mla.wkv_a[l], w->mla.wkv_b[l], w->attn.wo[l]};
    const size_t n[4]  = {(size_t)HEADS * (NOPE + ROPE) * DIM, (size_t)(LORA + ROPE) * DIM,
                          (size_t)KV_HEADS * (NOPE + VHEAD) * LORA, (size_t)DIM * DIM};
    for (int k = 0; k < 4; k++) {
        snprintf(nm, sizeof nm, "blk.%d.%s", l, nms[k]);
        hash_slot(m, f[k], nm, n[k], 1);
    }
    mix(&w->mla.sq[l], 4);
    mix(&w->mla.skv_a[l], 4);
    mix(&w->mla.skv_b[l], 4);
    mix(&w->attn.so[l], 4);
    if (l == 0) {
        const char *dn[3]  = {"ffn_gate.weight", "ffn_down.weight", "ffn_up.weight"};
        tn_i8 *const df[3] = {w->ffn.w1[l], w->ffn.w2[l], w->ffn.w3[l]};
        const int dt[3]    = {w->ffn.w1_type[l], w->ffn.w2_type[l], w->ffn.w3_type[l]};
        for (int k = 0; k < 3; k++) {
            snprintf(nm, sizeof nm, "blk.%d.%s", l, dn[k]);
            mix_int(dt[k]);
            hash_slot(m, df[k], nm, (size_t)HIDDEN * DIM, 0);
        }
        mix(&w->ffn.s1[l], 4);
        return;
    }
    hash_experts(m, w, l);
    const char *sn[3]  = {"ffn_gate_shexp.weight", "ffn_down_shexp.weight", "ffn_up_shexp.weight"};
    tn_i8 *const sf[3] = {w->shared.w1[l], w->shared.w2[l], w->shared.w3[l]};
    const int st[3]    = {w->shared.w1_type_per_layer[l], w->shared.w2_type_per_layer[l],
                          w->shared.w3_type_per_layer[l]};
    for (int k = 0; k < 3; k++) {
        snprintf(nm, sizeof nm, "blk.%d.%s", l, sn[k]);
        mix_int(st[k]);
        hash_slot(m, sf[k], nm, (size_t)SHEXP_HID * DIM, 1);
    }
    mix(&w->shared.s1[l], 4);
    mix(&w->shared.s2[l], 4);
    mix(&w->shared.s3[l], 4);
}

static void setup_config(Config *cfg, MoEConfig *mc, int ds) {
    memset(cfg, 0, sizeof *cfg);
    memset(mc, 0, sizeof *mc);
    cfg->dim                = DIM;
    cfg->hidden_dim         = HIDDEN;
    cfg->n_layers           = 2;
    cfg->n_heads            = HEADS;
    cfg->n_kv_heads         = KV_HEADS;
    cfg->vocab_size         = VOCAB;
    cfg->seq_len            = 64;
    mc->is_moe              = true;
    mc->num_experts         = N_EXPERTS;
    mc->num_experts_per_tok = 2;
    mc->expert_hidden_dim   = EXP_HID;
    if (!ds) {
        mc->attn_head_dim = QW_HEAD;
        mc->has_qk_norm   = 1;
        return;
    }
    mc->first_k_dense_replace    = 1;
    mc->n_shared_experts         = 1;
    mc->shared_expert_hidden_dim = SHEXP_HID;
    mc->mla.enabled              = 1;
    mc->mla.kv_lora_rank         = LORA;
    mc->mla.qk_nope_head_dim     = NOPE;
    mc->mla.qk_rope_head_dim     = ROPE;
    mc->mla.v_head_dim           = VHEAD;
}

static void build_model(Model *m, int ds) {
    memset(m->hdr, 0, 4096);
    m->hdr->n_tensors = 0;
    m->hdr->n_meta    = 0;
    m->n_bufs         = 0;
    g_idx             = 0;
    g_drop            = rnd(3) == 0 ? (int)rnd(40) : -1;
    for (int l = 0; l < 2; l++) {
        if (ds)
            add_ds_layer(m, l);
        else
            add_qwen_layer(m, l);
    }
    add_norm(m, "output_norm.weight", DIM);
}

static void one_case(Model *m, int ds) {
    build_model(m, ds);
    Config cfg;
    MoEConfig mc;
    setup_config(&cfg, &mc, ds);
    TransformerWeights w;
    memset(&w, 0, sizeof w);
    if (weights_alloc_pointers(&w, &cfg) != TN_OK) abort();
    if (moe_weights_alloc(&w, &cfg, &mc) != TN_OK) abort();
    GGUFWeightStore *store = gguf_ld_store_alloc();
    TernaryError e         = ds ? weights_from_gguf_deepseek2(&w, &cfg, m->hdr, &mc, store)
                                : weights_from_gguf_qwen3moe(&w, &cfg, m->hdr, &mc, store);
    mix_int(e);
    g_ok[ds] += e == TN_OK;
    if (e == TN_OK) {
        for (int l = 0; l < 2; l++) {
            if (ds)
                hash_ds_layer(m, &w, l);
            else
                hash_qwen_layer(m, &w, l);
        }
        hash_common_tail(m, &w);
    }
    weights_free_gguf(store);
    w.expert_quant.present = true; /* the experts alias the file: nothing for the free to release */
    moe_weights_free(&w, &mc);
    weights_free_pointers(&w);
    for (int i = 0; i < m->n_bufs; i++) free(m->bufs[i]);
}

static void test_moe_loaders_golden(void) {
    Model m;
    m.hdr = (GGUFHeader *)malloc(sizeof(GGUFHeader));
    memset(m.hdr, 0, sizeof(GGUFHeader));
    for (int i = 0; i < N_CASES; i++) one_case(&m, i & 1);
    free(m.hdr);
    if (getenv("GGUF_MOE_GOLDEN_PRINT"))
        printf("hash 0x%016llxull (loaded %d qwen3moe, %d deepseek2)\n", (unsigned long long)g_hash,
               g_ok[0], g_ok[1]);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "MoE loader weights match the recorded hash");
}

int main(void) {
    if (!getenv("GGUF_MOE_GOLDEN_VERBOSE") && !freopen("/dev/null", "w", stderr)) return 1;
    printf("=== MoE GGUF loaders golden ===\n");
    RUN_TEST(test_moe_loaders_golden);
    TEST_SUMMARY();
}
