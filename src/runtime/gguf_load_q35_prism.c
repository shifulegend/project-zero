/* Prism Hadamard-latent metadata loader (see include/math/prism_fold.h). */
#include "runtime/gguf_load_q35_prism.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/log.h"
#include "math/prism_fold.h"
#include "memory/aligned_alloc.h"

#define PK "prism.hadamard."

typedef struct {
    int n;
    const int32_t *widths;
    const float *signs; /* concatenated per-width tables, converted to float */
} SignTables;

static int fail(const char *what) {
    TN_LOG_ERR("gguf_loader", "[gguf_loader] prism.hadamard: %s\n", what);
    return 1;
}

static bool meta_bool(const GGUFHeader *hdr, const char *key) {
    const GGUFMeta *m = gguf_meta_find(hdr, key);
    return m && m->val_type == GGUF_VAL_BOOL && m->val.boolean;
}

/* True when the string array `key` holds exactly `name` (array elements are [len:u64][bytes]). */
static bool names_contain(const GGUFHeader *hdr, const char *key, const char *name) {
    const uint8_t *p = (const uint8_t *)gguf_meta_array_data(hdr, key, NULL);
    uint64_t n       = gguf_meta_array_count(hdr, key);
    size_t want      = strlen(name);
    for (uint64_t i = 0; p && i < n; i++) {
        uint64_t len;
        memcpy(&len, p, sizeof(len));
        p += sizeof(len);
        if (len == want && memcmp(p, name, want) == 0) return true;
        p += len;
    }
    return false;
}

/* Widths must be positive multiples of the block and unique; *total receives their sum. */
/* GGUF array payloads are not 4-byte aligned in the file: read through memcpy (UBSan,
 * 2026-12-11). */
static int32_t i32_at(const int32_t *p, uint64_t i) {
    int32_t v;
    memcpy(&v, (const char *)p + i * sizeof(v), sizeof(v));
    return v;
}

static int check_widths(const int32_t *wd, uint64_t nw, int block, uint64_t *total) {
    *total = 0;
    for (uint64_t i = 0; i < nw; i++) {
        if (i32_at(wd, i) <= 0 || i32_at(wd, i) % block)
            return fail("sign width not a positive multiple of block");
        for (uint64_t j = 0; j < i; j++)
            if (i32_at(wd, j) == i32_at(wd, i)) return fail("duplicate sign width");
        *total += (uint64_t)i32_at(wd, i);
    }
    return 0;
}

/* +-1 int32 values -> one float buffer owned by the weight store. */
static int convert_signs(const int32_t *sv, uint64_t nv, GGUFWeightStore *store, float **out) {
    size_t bytes;
    if (tn_size_mul_overflow((size_t)nv, sizeof(float), &bytes)) return fail("sign table too big");
    float *f = (float *)malloc(bytes);
    if (!f || gguf_ld_store_add(store, f) != 0) {
        free(f);
        return fail("out of memory");
    }
    for (uint64_t i = 0; i < nv; i++) {
        if (i32_at(sv, i) != 1 && i32_at(sv, i) != -1) return fail("sign_values must be +1/-1");
        f[i] = (float)i32_at(sv, i);
    }
    *out = f;
    return 0;
}

static bool sign_arrays_ok(const int32_t *wd, const int32_t *sv, GGUFValType wt, GGUFValType vt,
                           uint64_t nw) {
    if (!wd || !sv) return false;
    if (wt != GGUF_VAL_INT32 || vt != GGUF_VAL_INT32) return false;
    return nw != 0 && nw <= 64;
}

static int read_sign_tables(const GGUFHeader *hdr, int block, GGUFWeightStore *store,
                            SignTables *out) {
    GGUFValType wt = GGUF_VAL_INT32, vt = GGUF_VAL_INT32;
    const int32_t *wd = gguf_meta_array_data(hdr, PK "sign_widths", &wt);
    const int32_t *sv = gguf_meta_array_data(hdr, PK "sign_values", &vt);
    uint64_t nw       = gguf_meta_array_count(hdr, PK "sign_widths");
    uint64_t nv       = gguf_meta_array_count(hdr, PK "sign_values");
    if (!sign_arrays_ok(wd, sv, wt, vt, nw))
        return fail("sign_widths/sign_values missing or not int32 arrays");
    uint64_t total;
    if (check_widths(wd, nw, block, &total)) return 1;
    if (total != nv) return fail("sign_values length != sum(sign_widths)");
    float *f;
    if (convert_signs(sv, nv, store, &f)) return 1;
    out->n = (int)nw, out->widths = wd, out->signs = f;
    return 0;
}

static const float *signs_for_width(const SignTables *t, int width) {
    size_t off = 0;
    for (int i = 0; i < t->n; i++) {
        if (t->widths[i] == width) return t->signs + off;
        off += (size_t)t->widths[i];
    }
    return NULL;
}

/* Input width (dims[0]) of tensor `name`; 0 when absent. */
static int tensor_in_width(const GGUFHeader *hdr, const char *name) {
    const GGUFTensor *t = gguf_find_tensor(hdr, name);
    return t ? (int)t->dims[0] : 0;
}

typedef struct {
    PrismSiteId id;
    const char *tname;   /* tensor that defines the site's width */
    const char *sharer;  /* tensor that must share the same fold, or NULL */
    int on_full, on_lin; /* layer kinds that carry it (full-attn / linear-attn) */
} SiteSpec;

static const SiteSpec k_sites[] = {
    {PRISM_SITE_ATTN_IN, "attn_q.weight", "attn_k.weight", 1, 0},
    {PRISM_SITE_SSM_IN, "attn_qkv.weight", "attn_gate.weight", 0, 1},
    {PRISM_SITE_WO, "attn_output.weight", NULL, 1, 0},
    {PRISM_SITE_SSM_OUT, "ssm_out.weight", NULL, 0, 1},
    {PRISM_SITE_FFN_IN, "ffn_gate.weight", "ffn_up.weight", 1, 1},
    {PRISM_SITE_FFN_DOWN, "ffn_down.weight", NULL, 1, 1},
};

static bool layer_in(const SiteSpec *s, const MoEConfig *mc, int l) {
    return q35_layer_is_full_attn(mc, l) ? s->on_full : s->on_lin;
}

/* 1 when layer l's weight (and the weight sharing its input) is folded, 0 when not, -1 when the
 * two disagree. */
static int layer_folded(const GGUFHeader *hdr, const SiteSpec *s, int l) {
    char nm[96];
    snprintf(nm, sizeof(nm), "blk.%d.%s", l, s->tname);
    int is = names_contain(hdr, PK "weight_names", nm);
    if (!s->sharer) return is;
    snprintf(nm, sizeof(nm), "blk.%d.%s", l, s->sharer);
    return is == names_contain(hdr, PK "weight_names", nm) ? is : -1;
}

/* Folded state of a site across all layers that carry it: 1 / 0, or -1 on disagreement. The site's
 * input width (from the first such layer's tensor) is written to *width. */
static int site_state(const GGUFHeader *hdr, const SiteSpec *s, const MoEConfig *mc, int nl,
                      int *width) {
    int state = 0, seen = 0;
    char nm[96];
    for (int l = 0; l < nl; l++) {
        if (!layer_in(s, mc, l)) continue;
        int is = layer_folded(hdr, s, l);
        if (is < 0 || (seen && is != state)) return -1;
        if (!seen) {
            snprintf(nm, sizeof(nm), "blk.%d.%s", l, s->tname);
            *width = tensor_in_width(hdr, nm);
        }
        state = is, seen = 1;
    }
    return state;
}

static int resolve_site(PrismFold *f, const SiteSpec *s, const SignTables *t, const GGUFHeader *hdr,
                        const MoEConfig *mc, int nl) {
    int width = 0;
    int state = site_state(hdr, s, mc, nl, &width);
    if (state < 0) return fail("layers (or input-sharing weights) disagree on folding");
    f->site[s->id].on = state == 1;
    if (!state) return 0;
    if (width % f->block) return fail("folded weight width not a multiple of block");
    f->site[s->id].signs = signs_for_width(t, width);
    if (!f->site[s->id].signs && t->n) return fail("no sign table for a folded width");
    return 0;
}

static int resolve_head(PrismFold *f, const SignTables *t, const GGUFHeader *hdr) {
    bool tied = meta_bool(hdr, PK "tied_output");
    bool on   = tied || names_contain(hdr, PK "weight_names", "output.weight");
    int width = tensor_in_width(hdr, tied ? "token_embd.weight" : "output.weight");
    f->site[PRISM_SITE_HEAD].on = on;
    if (!on) return 0;
    f->site[PRISM_SITE_HEAD].signs = signs_for_width(t, width);
    if (!f->site[PRISM_SITE_HEAD].signs && t->n) return fail("no sign table for the head width");
    return width % f->block ? fail("head width not a multiple of block") : 0;
}

static bool key_str_in(const GGUFHeader *hdr, const char *key, const char *a, const char *b) {
    char buf[64];
    if (gguf_meta_str_copy(hdr, key, buf, sizeof(buf)) <= 0) return false;
    return !strcmp(buf, a) || (b && !strcmp(buf, b));
}

/* The grouped permute borrows the FFN scratch row, so it must be at least value_dim wide. */
static int check_gdn_scratch(const GGUFHeader *hdr) {
    uint32_t ffn   = gguf_meta_u32(hdr, "qwen35.feed_forward_length", 0);
    uint32_t inner = gguf_meta_u32(hdr, "qwen35.ssm.inner_size", 1u << 30);
    return ffn < inner ? fail("feed_forward_length < ssm.inner_size (grouped permute scratch)") : 0;
}

static int read_scalars(PrismFold *f, const GGUFHeader *hdr) {
    f->version = (int)gguf_meta_u32(hdr, PK "version", 0);
    f->block   = (int)gguf_meta_u32(hdr, PK "block_size", 0);
    if (f->version < 1 || f->version > 2) return fail("unsupported version");
    if (!tn_hadamard_block_ok(f->block)) return fail("block_size must be a power of two");
    if (!key_str_in(hdr, PK "transform", "normalized-sylvester-walsh-hadamard", NULL))
        return fail("unsupported transform");
    if (!key_str_in(hdr, PK "axis", "input-last-dimension", NULL)) return fail("unsupported axis");
    if (!key_str_in(hdr, PK "sign_mode", "explicit", "identity"))
        return fail("unsupported sign_mode");
    f->gdn_v_grouped = meta_bool(hdr, PK "gdn_v_grouped");
    f->emb_inverse   = names_contain(hdr, PK "inverse_weight_names", "token_embd.weight");
    return f->gdn_v_grouped ? check_gdn_scratch(hdr) : 0;
}

static int build_fold(PrismFold *f, const GGUFHeader *hdr, const MoEConfig *mc, int nl,
                      GGUFWeightStore *store) {
    SignTables t;
    memset(&t, 0, sizeof(t));
    if (read_scalars(f, hdr)) return 1;
    if (!key_str_in(hdr, PK "sign_mode", "identity", NULL) &&
        read_sign_tables(hdr, f->block, store, &t))
        return 1;
    for (size_t i = 0; i < sizeof(k_sites) / sizeof(k_sites[0]); i++)
        if (resolve_site(f, &k_sites[i], &t, hdr, mc, nl)) return 1;
    if (resolve_head(f, &t, hdr)) return 1;
    if (f->emb_inverse)
        f->emb_signs = signs_for_width(&t, tensor_in_width(hdr, "token_embd.weight"));
    return 0;
}

TernaryError q35_load_prism(TransformerWeights *w, const GGUFHeader *hdr, const MoEConfig *mc,
                            int n_layers, GGUFWeightStore *store) {
    w->q35.prism = NULL;
    if (!gguf_meta_find(hdr, PK "version")) return TN_OK;
    PrismFold *f = (PrismFold *)calloc(1, sizeof(*f));
    if (!f || gguf_ld_store_add(store, f) != 0) {
        free(f);
        return TN_ERR_OOM;
    }
    if (build_fold(f, hdr, mc, n_layers, store)) return TN_ERR_INVALID_WEIGHTS;
    w->q35.prism = f;
    TN_OUT_INF("gguf_q35", "[GGUF-Q35] Prism Hadamard-latent weights: v%d block=%d%s\n", f->version,
               f->block, f->gdn_v_grouped ? " gdn_v_grouped" : "");
    return TN_OK;
}
