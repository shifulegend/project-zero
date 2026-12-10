/* Prism Hadamard-latent metadata loader (see include/core/prism_fold.h). */
#include "runtime/gguf_load_q35_prism.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/log.h"
#include "core/prism_fold.h"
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

/* Validates widths/values and converts the +-1 integers to floats (one owned buffer). */
static int read_sign_tables(const GGUFHeader *hdr, int block, GGUFWeightStore *store,
                            SignTables *out) {
    GGUFValType wt = GGUF_VAL_INT32, vt = GGUF_VAL_INT32;
    const int32_t *wd = gguf_meta_array_data(hdr, PK "sign_widths", &wt);
    const int32_t *sv = gguf_meta_array_data(hdr, PK "sign_values", &vt);
    uint64_t nw       = gguf_meta_array_count(hdr, PK "sign_widths");
    uint64_t nv       = gguf_meta_array_count(hdr, PK "sign_values");
    if (!wd || !sv || wt != GGUF_VAL_INT32 || vt != GGUF_VAL_INT32 || nw == 0 || nw > 64)
        return fail("sign_widths/sign_values missing or not int32 arrays");
    uint64_t total = 0;
    for (uint64_t i = 0; i < nw; i++) {
        if (wd[i] <= 0 || wd[i] % block) return fail("sign width not a positive multiple of block");
        for (uint64_t j = 0; j < i; j++)
            if (wd[j] == wd[i]) return fail("duplicate sign width");
        total += (uint64_t)wd[i];
    }
    if (total != nv) return fail("sign_values length != sum(sign_widths)");
    size_t bytes;
    if (tn_size_mul_overflow((size_t)nv, sizeof(float), &bytes)) return fail("sign table too big");
    float *f = (float *)malloc(bytes);
    if (!f || gguf_ld_store_add(store, f) != 0) {
        free(f);
        return fail("out of memory");
    }
    for (uint64_t i = 0; i < nv; i++) {
        if (sv[i] != 1 && sv[i] != -1) return fail("sign_values must be +1/-1");
        f[i] = (float)sv[i];
    }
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
    const char *tname;     /* tensor that defines the site's width */
    const char *sharer;    /* tensor that must share the same fold, or NULL */
    int on_full, on_lin;   /* layer kinds that carry it (full-attn / linear-attn) */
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

/* Resolves one site across all layers it exists in: every layer must agree on folded-or-not. */
static int resolve_site(PrismFold *f, const SiteSpec *s, const SignTables *t, const GGUFHeader *hdr,
                        const MoEConfig *mc, int nl) {
    int seen = 0, folded = 0, width = 0;
    char nm[96];
    for (int l = 0; l < nl; l++) {
        if (!layer_in(s, mc, l)) continue;
        snprintf(nm, sizeof(nm), "blk.%d.%s", l, s->tname);
        int is = names_contain(hdr, PK "weight_names", nm);
        if (s->sharer) {
            snprintf(nm, sizeof(nm), "blk.%d.%s", l, s->sharer);
            if (is != names_contain(hdr, PK "weight_names", nm)) return fail("input-sharing weights disagree");
        }
        if (seen && is != folded) return fail("layers disagree on which weights are folded");
        snprintf(nm, sizeof(nm), "blk.%d.%s", l, s->tname);
        width  = tensor_in_width(hdr, nm);
        folded = is, seen = 1;
    }
    f->site[s->id].on = seen && folded;
    if (!f->site[s->id].on) return 0;
    f->site[s->id].signs = signs_for_width(t, width);
    if (f->block <= 0 || width % f->block) return fail("folded weight width not a multiple of block");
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

static int read_scalars(PrismFold *f, const GGUFHeader *hdr) {
    char buf[64];
    f->version = (int)gguf_meta_u32(hdr, PK "version", 0);
    f->block   = (int)gguf_meta_u32(hdr, PK "block_size", 0);
    if (f->version < 1 || f->version > 2) return fail("unsupported version");
    if (!tn_hadamard_block_ok(f->block)) return fail("block_size must be a power of two");
    if (gguf_meta_str_copy(hdr, PK "transform", buf, sizeof(buf)) <= 0 ||
        strcmp(buf, "normalized-sylvester-walsh-hadamard"))
        return fail("unsupported transform");
    if (gguf_meta_str_copy(hdr, PK "axis", buf, sizeof(buf)) <= 0 || strcmp(buf, "input-last-dimension"))
        return fail("unsupported axis");
    if (gguf_meta_str_copy(hdr, PK "sign_mode", buf, sizeof(buf)) <= 0 ||
        (strcmp(buf, "explicit") && strcmp(buf, "identity")))
        return fail("unsupported sign_mode");
    f->gdn_v_grouped = meta_bool(hdr, PK "gdn_v_grouped");
    /* the grouped permute borrows the FFN scratch row, so it must be at least value_dim wide */
    if (f->gdn_v_grouped && gguf_meta_u32(hdr, "qwen35.feed_forward_length", 0) <
                                gguf_meta_u32(hdr, "qwen35.ssm.inner_size", 1u << 30))
        return fail("feed_forward_length < ssm.inner_size (grouped permute scratch)");
    f->emb_inverse   = names_contain(hdr, PK "inverse_weight_names", "token_embd.weight");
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
    SignTables t;
    memset(&t, 0, sizeof(t));
    char mode[16] = "";
    gguf_meta_str_copy(hdr, PK "sign_mode", mode, sizeof(mode));
    int bad = read_scalars(f, hdr);
    if (!bad && strcmp(mode, "identity")) bad = read_sign_tables(hdr, f->block, store, &t);
    for (size_t i = 0; !bad && i < sizeof(k_sites) / sizeof(k_sites[0]); i++)
        bad = resolve_site(f, &k_sites[i], &t, hdr, mc, n_layers);
    if (!bad) bad = resolve_head(f, &t, hdr);
    if (!bad && f->emb_inverse) f->emb_signs = signs_for_width(&t, tensor_in_width(hdr, "token_embd.weight"));
    if (bad) return TN_ERR_INVALID_WEIGHTS;
    w->q35.prism = f;
    TN_OUT_INF("gguf_q35", "[GGUF-Q35] Prism Hadamard-latent weights: v%d block=%d%s\n", f->version,
               f->block, f->gdn_v_grouped ? " gdn_v_grouped" : "");
    return TN_OK;
}
