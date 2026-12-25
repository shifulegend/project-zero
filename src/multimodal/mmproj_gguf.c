#include "multimodal/mmproj_gguf.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/fp16.h"
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "core/log.h"
#include "memory/mapped_file.h"
#include "memory/safe_alloc.h"

#define MM_LOG "mmproj"
#define MM_PROJECTOR_TYPE "idefics3"

/* Parsed `clip.*` metadata plus the arena being carved up. */
typedef struct {
    const GGUFHeader *hdr;
    const char *path;
    VisionConfig cfg;
    int image_size, patch_size, grid, scale, proj_dim;
    int fc_swapped; /* the file names fc1 `ffn_down` and fc2 `ffn_up` (SmolVLM does) */
    float *cur, *end;
} MmCtx;

int mmproj_file_is_gguf(const char *path) {
    return gguf_file_has_magic(path);
}

/* ── metadata ───────────────────────────────────────────────────────────── */

/* `clip.vision.<key>` as an int in [lo, hi]; -1 (logged) when absent or out of range. */
static int meta_int(const MmCtx *c, const char *key, int lo, int hi) {
    const GGUFMeta *m = gguf_meta_find(c->hdr, key);
    uint32_t v        = gguf_meta_u32(c->hdr, key, 0);
    if (!m || v < (uint32_t)lo || v > (uint32_t)hi) {
        TN_LOG_ERR(MM_LOG, "[mmproj] '%s': %s is missing or outside [%d, %d]\n", c->path, key, lo,
                   hi);
        return -1;
    }
    return (int)v;
}

/* 1 when m is an array of three float32 values with its data present. */
static int float3_array_ok(const GGUFMeta *m) {
    if (m->val_type != GGUF_VAL_ARRAY || m->val.array.elem_type != GGUF_VAL_FLOAT32) return 0;
    return m->val.array.count == 3 && m->val.array.data;
}

/* 0 when the optional float array `key` is absent or every element equals `want`. */
static int check_float_array(const MmCtx *c, const char *key, float want) {
    const GGUFMeta *m = gguf_meta_find(c->hdr, key);
    if (!m) return 0;
    int ok = float3_array_ok(m);
    for (uint64_t i = 0; ok && i < m->val.array.count; i++) {
        float v;
        memcpy(&v, (const char *)m->val.array.data + i * sizeof(v), sizeof(v));
        ok = fabsf(v - want) < 1e-6f;
    }
    if (!ok)
        TN_LOG_ERR(MM_LOG,
                   "[mmproj] '%s': %s is not [%g, %g, %g]; the engine's image path only does "
                   "(x - 0.5) / 0.5\n",
                   c->path, key, want, want, want);
    return ok ? 0 : -1;
}

/* 0 when the file is a CLIP-style vision GGUF with the idefics3 projector and the image
 * normalisation / activation the engine implements. */
static int check_kind(const MmCtx *c) {
    char buf[64];
    int has_arch = gguf_meta_str_copy(c->hdr, "general.architecture", buf, sizeof(buf)) >= 0;
    if (!has_arch || strcmp(buf, "clip") != 0) {
        TN_LOG_ERR(MM_LOG,
                   "[mmproj] '%s' is not a multimodal projector GGUF (architecture != clip)\n",
                   c->path);
        return -1;
    }
    int has_type = gguf_meta_str_copy(c->hdr, "clip.projector_type", buf, sizeof(buf)) >= 0;
    if (!has_type || strcmp(buf, MM_PROJECTOR_TYPE) != 0) {
        TN_LOG_ERR(MM_LOG, "[mmproj] '%s': projector type '%s' is not supported (only %s)\n",
                   c->path, has_type ? buf : "(none)", MM_PROJECTOR_TYPE);
        return -1;
    }
    const GGUFMeta *g = gguf_meta_find(c->hdr, "clip.use_gelu");
    if (g && g->val_type == GGUF_VAL_BOOL && !g->val.boolean) {
        TN_LOG_ERR(MM_LOG, "[mmproj] '%s': only GELU feed-forward towers are supported\n", c->path);
        return -1;
    }
    return check_float_array(c, "clip.vision.image_mean", 0.5f) ||
           check_float_array(c, "clip.vision.image_std", 0.5f);
}

/* Reads and range-checks the tower's widths into the context; 0 on success. */
static int read_dims(MmCtx *c) {
    VisionConfig *v  = &c->cfg;
    v->embed_dim     = meta_int(c, "clip.vision.embedding_length", 1, 8192);
    v->hidden_dim    = meta_int(c, "clip.vision.feed_forward_length", 1, 65536);
    v->n_layers      = meta_int(c, "clip.vision.block_count", 1, 128);
    v->n_heads       = meta_int(c, "clip.vision.attention.head_count", 1, 64);
    c->image_size    = meta_int(c, "clip.vision.image_size", 1, 4096);
    c->patch_size    = meta_int(c, "clip.vision.patch_size", 1, 256);
    c->scale         = meta_int(c, "clip.vision.projector.scale_factor", 1, 16);
    c->proj_dim      = meta_int(c, "clip.vision.projection_dim", 1, 65536);
    const int all[8] = {v->embed_dim,  v->hidden_dim, v->n_layers, v->n_heads,
                        c->image_size, c->patch_size, c->scale,    c->proj_dim};
    for (int i = 0; i < 8; i++)
        if (all[i] < 0) return -1;
    return 0;
}

/* Derives the patch grid and checks the dimensions agree with each other; 0 on success. */
static int derive_config(MmCtx *c) {
    VisionConfig *v = &c->cfg;
    if (v->embed_dim % v->n_heads != 0 || c->image_size % c->patch_size != 0) {
        TN_LOG_ERR(MM_LOG, "[mmproj] '%s': embedding/heads or image/patch sizes do not divide\n",
                   c->path);
        return -1;
    }
    c->grid = c->image_size / c->patch_size;
    if (c->grid % c->scale != 0) {
        TN_LOG_ERR(MM_LOG, "[mmproj] '%s': %d x %d patch grid is not a multiple of scale %d\n",
                   c->path, c->grid, c->grid, c->scale);
        return -1;
    }
    v->patch_dim   = c->patch_size * c->patch_size * 3;
    v->num_patches = c->grid * c->grid;
    v->layer_norm  = 1;
    v->gelu_ffn    = 1;
    v->norm_eps    = gguf_meta_f32(c->hdr, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    if (!(v->norm_eps > 0.0f) || !isfinite(v->norm_eps)) {
        TN_LOG_ERR(MM_LOG, "[mmproj] '%s': bad layer_norm_epsilon\n", c->path);
        return -1;
    }
    return 0;
}

/* ── tensors ────────────────────────────────────────────────────────────── */

/* Floats the whole file widens to, from the validated dimensions. */
static uint64_t arena_floats(const MmCtx *c) {
    uint64_t E = (uint64_t)c->cfg.embed_dim, H = (uint64_t)c->cfg.hidden_dim;
    uint64_t pd = (uint64_t)c->cfg.patch_dim, np = (uint64_t)c->cfg.num_patches;
    uint64_t layer = 4 * E + 4 * (E * E + E) + (E * H + H) + (H * E + E);
    uint64_t fixed = E * pd + E + np * E + 2 * E;
    uint64_t proj  = (uint64_t)c->proj_dim * E * (uint64_t)c->scale * (uint64_t)c->scale;
    return fixed + layer * (uint64_t)c->cfg.n_layers + proj + (uint64_t)c->proj_dim;
}

static float *arena_take(MmCtx *c, size_t n) {
    if (n > (size_t)(c->end - c->cur)) return NULL;
    float *p = c->cur;
    c->cur += n;
    return p;
}

/* n little-endian half floats at data, widened into out. */
static void widen_f16(float *out, const void *data, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint16_t h;
        memcpy(&h, (const char *)data + i * 2, sizeof(h));
        out[i] = tn_fp16_to_f32(h);
    }
}

/* Widens n values of t into out; 0 on success, -1 (logged) on a type that is not supported. */
static int widen(const GGUFTensor *t, float *out, size_t n) {
    size_t be = gguf_type_block_elems(t->type);
    if (t->type == GGUF_TYPE_F32) {
        memcpy(out, t->data, n * sizeof(float));
        return 0;
    }
    if (t->type == GGUF_TYPE_F16) {
        widen_f16(out, t->data, n);
        return 0;
    }
    if (t->type == GGUF_TYPE_BF16) {
        gguf_dequant_bf16(out, t->data, n);
        return 0;
    }
    if (t->type == GGUF_TYPE_Q8_0 && be > 0 && n % be == 0) {
        gguf_dequant_q8_0(out, t->data, n);
        return 0;
    }
    TN_LOG_ERR(MM_LOG, "[mmproj] tensor '%s' is %s; only F32, F16, BF16 and Q8_0 load\n", t->name,
               gguf_type_name(t->type));
    return -1;
}

/* Finds `name`, checks it is {d0} (d1 == 0) or {d0, d1} (and, for 4-D, {d0, d1, d2, d3}) and
 * widens it into the arena. NULL (logged) on any mismatch. */
static float *load_shaped(MmCtx *c, const char *name, const uint64_t *dims, uint32_t n_dims) {
    const GGUFTensor *t = gguf_find_tensor(c->hdr, name);
    if (!t) {
        TN_LOG_ERR(MM_LOG, "[mmproj] '%s': tensor '%s' is missing\n", c->path, name);
        return NULL;
    }
    int ok   = t->n_dims == n_dims && t->data;
    size_t n = 1;
    for (uint32_t i = 0; ok && i < n_dims; i++) {
        ok = t->dims[i] == dims[i];
        n *= (size_t)dims[i];
    }
    if (!ok) {
        TN_LOG_ERR(MM_LOG,
                   "[mmproj] '%s': tensor '%s' has the wrong shape for the file's own metadata "
                   "(or is truncated)\n",
                   c->path, name);
        return NULL;
    }
    float *out = arena_take(c, n);
    if (!out || widen(t, out, n) != 0) return NULL;
    return out;
}

static float *load_vec(MmCtx *c, const char *name, uint64_t n) {
    return load_shaped(c, name, &n, 1);
}

static float *load_mat(MmCtx *c, const char *name, uint64_t in, uint64_t out) {
    const uint64_t d[2] = {in, out};
    return load_shaped(c, name, d, 2);
}

/* The patch-embedding kernel, GGUF {ps, ps, 3, E} = [E][channel][y][x] in memory, permuted per
 * output row to the engine's patch order [E][y][x][channel]. */
static float *load_patch_embd(MmCtx *c) {
    uint64_t ps = (uint64_t)c->patch_size, E = (uint64_t)c->cfg.embed_dim;
    const uint64_t d[4] = {ps, ps, 3, E};
    float *w            = load_shaped(c, "v.patch_embd.weight", d, 4);
    size_t pd           = (size_t)c->cfg.patch_dim;
    float *row          = w ? (float *)malloc(pd * sizeof(float)) : NULL;
    if (!row) return NULL;
    for (size_t o = 0; o < (size_t)E; o++) {
        float *r = w + o * pd;
        memcpy(row, r, pd * sizeof(float));
        for (size_t ch = 0; ch < 3; ch++)
            for (size_t i = 0; i < (size_t)(ps * ps); i++) r[i * 3 + ch] = row[ch * ps * ps + i];
    }
    free(row);
    return w;
}

/* One per-layer tensor `v.blk.<l>.<stem>.weight|bias`: where its table lives in VisionWeights
 * and its shape (rows == 0: a vector of `cols`). */
typedef struct {
    const char *stem;
    int bias;
    size_t table; /* offsetof(VisionWeights, <float **field>) */
    uint64_t cols, rows;
} LayerSpec;

#define SPEC_COUNT 16
#define SPEC(stem, bias, field, cols, rows)                                                        \
    { stem, bias, offsetof(VisionWeights, field), cols, rows }

/* The sixteen per-layer tensors of the tower, with fc1 / fc2 under the file's own names. */
static void layer_specs(const MmCtx *c, LayerSpec s[SPEC_COUNT]) {
    uint64_t E = (uint64_t)c->cfg.embed_dim, H = (uint64_t)c->cfg.hidden_dim;
    const char *fc1               = c->fc_swapped ? "ffn_down" : "ffn_up";
    const char *fc2               = c->fc_swapped ? "ffn_up" : "ffn_down";
    const LayerSpec t[SPEC_COUNT] = {
        SPEC("ln1", 0, rms_att_weight, E, 0),
        SPEC("ln1", 1, ln_att_bias, E, 0),
        SPEC("ln2", 0, rms_ffn_weight, E, 0),
        SPEC("ln2", 1, ln_ffn_bias, E, 0),
        SPEC("attn_q", 0, wq, E, E),
        SPEC("attn_q", 1, bq, E, 0),
        SPEC("attn_k", 0, wk, E, E),
        SPEC("attn_k", 1, bk, E, 0),
        SPEC("attn_v", 0, wv, E, E),
        SPEC("attn_v", 1, bv, E, 0),
        SPEC("attn_out", 0, wo, E, E),
        SPEC("attn_out", 1, bo, E, 0),
        SPEC(fc1, 0, w1, E, H),
        SPEC(fc1, 1, b1, H, 0),
        SPEC(fc2, 0, w2, H, E),
        SPEC(fc2, 1, b2, E, 0),
    };
    memcpy(s, t, sizeof(t));
}

/* 1 when t exists and is a 2-D tensor of {d0, d1}. */
static int is_matrix(const GGUFTensor *t, uint64_t d0, uint64_t d1) {
    if (!t || t->n_dims != 2) return 0;
    return t->dims[0] == d0 && t->dims[1] == d1;
}

/* Which of ffn_up / ffn_down is fc1 (the E -> H one), read off layer 0's shapes; 0 on success. */
static int detect_fc_order(MmCtx *c) {
    const GGUFTensor *up = gguf_find_tensor(c->hdr, "v.blk.0.ffn_up.weight");
    const GGUFTensor *dn = gguf_find_tensor(c->hdr, "v.blk.0.ffn_down.weight");
    uint64_t E = (uint64_t)c->cfg.embed_dim, H = (uint64_t)c->cfg.hidden_dim;
    if (is_matrix(up, E, H)) {
        c->fc_swapped = 0;
        return 0;
    }
    if (is_matrix(dn, E, H)) {
        c->fc_swapped = 1;
        return 0;
    }
    TN_LOG_ERR(MM_LOG, "[mmproj] '%s': no feed-forward tensor maps %d -> %d\n", c->path,
               c->cfg.embed_dim, c->cfg.hidden_dim);
    return -1;
}

/* Loads one layer's sixteen tensors into slot l of their tables; 0 on success. */
static int load_layer(MmCtx *c, VisionWeights *w, const LayerSpec *specs, int l) {
    char name[GGUF_MAX_KEY_LEN];
    for (int i = 0; i < SPEC_COUNT; i++) {
        const LayerSpec *sp = &specs[i];
        snprintf(name, sizeof(name), "v.blk.%d.%s.%s", l, sp->stem, sp->bias ? "bias" : "weight");
        float *t = sp->rows ? load_mat(c, name, sp->cols, sp->rows) : load_vec(c, name, sp->cols);
        if (!t) return -1;
        (*(float ***)((char *)w + sp->table))[l] = t;
    }
    return 0;
}

/* Points every per-layer table of w at its slice of the one pointer block; the sixteen fields
 * are the specs' own, so the table order is the spec order. */
static void bind_tables(VisionWeights *w, float **block, const LayerSpec *specs, int n_layers) {
    for (int i = 0; i < SPEC_COUNT; i++)
        *(float ***)((char *)w + specs[i].table) = block + (size_t)i * (size_t)n_layers;
}

/* The tower's tensors outside the blocks, then every block; 0 on success. */
static int load_tower(MmCtx *c, VisionModel *vm) {
    VisionWeights *w = &vm->weights;
    uint64_t E = (uint64_t)c->cfg.embed_dim, np = (uint64_t)c->cfg.num_patches;
    w->patch_proj_w         = load_patch_embd(c);
    w->patch_proj_b         = load_vec(c, "v.patch_embd.bias", E);
    w->pos_embed            = load_mat(c, "v.position_embd.weight", E, np);
    w->rms_final_weight     = load_vec(c, "v.post_ln.weight", E);
    w->ln_final_bias        = load_vec(c, "v.post_ln.bias", E);
    const void *const got[] = {w->patch_proj_w, w->patch_proj_b, w->pos_embed, w->rms_final_weight,
                               w->ln_final_bias};
    for (size_t i = 0; i < sizeof(got) / sizeof(got[0]); i++)
        if (!got[i]) return -1;
    if (detect_fc_order(c) != 0) return -1;
    LayerSpec specs[SPEC_COUNT];
    layer_specs(c, specs);
    bind_tables(w, vm->owned_tables, specs, c->cfg.n_layers);
    for (int l = 0; l < c->cfg.n_layers; l++)
        if (load_layer(c, w, specs, l) != 0) return -1;
    return 0;
}

/* The pixel-shuffle projector: one linear, {E * scale^2, projection_dim}, optional bias. */
static int load_projector(MmCtx *c, VisionModel *vm) {
    VisionProjector *p = &vm->proj;
    uint64_t in        = (uint64_t)c->cfg.embed_dim * (uint64_t)c->scale * (uint64_t)c->scale;
    p->vision_dim      = c->cfg.embed_dim;
    p->llm_dim         = c->proj_dim;
    p->hidden_dim      = 0;
    p->scale_factor    = c->scale;
    p->w_up            = load_mat(c, "mm.model.fc.weight", in, (uint64_t)c->proj_dim);
    if (gguf_find_tensor(c->hdr, "mm.model.fc.bias"))
        p->bias_up = load_vec(c, "mm.model.fc.bias", (uint64_t)c->proj_dim);
    return p->w_up && (p->bias_up || !gguf_find_tensor(c->hdr, "mm.model.fc.bias")) ? 0 : -1;
}

/* ── entry points ───────────────────────────────────────────────────────── */

void mmproj_gguf_free(VisionModel *vm) {
    if (!vm) return;
    tn_aligned_free(vm->owned_arena);
    free(vm->owned_tables);
    vm->owned_arena  = NULL;
    vm->owned_tables = NULL;
    memset(&vm->weights, 0, sizeof(vm->weights));
    memset(&vm->proj, 0, sizeof(vm->proj));
    vm->vision_loaded = 0;
    vm->proj_loaded   = 0;
}

/* Allocates the arena and the table block for the validated dimensions; 0 on success. */
static int alloc_storage(MmCtx *c, VisionModel *vm) {
    uint64_t total = arena_floats(c);
    if (total > SIZE_MAX / sizeof(float) / 2 || tn_alloc_too_large((size_t)total, sizeof(float))) {
        TN_LOG_ERR(MM_LOG, "[mmproj] '%s': the tower would need more memory than is available\n",
                   c->path);
        return -1;
    }
    vm->owned_arena = (float *)tn_aligned_alloc((size_t)total * sizeof(float), 64);
    vm->owned_tables =
        (float **)calloc((size_t)SPEC_COUNT * (size_t)c->cfg.n_layers, sizeof(float *));
    if (!vm->owned_arena || !vm->owned_tables) {
        TN_LOG_ERR(MM_LOG, "[mmproj] out of memory\n");
        return -1;
    }
    c->cur = vm->owned_arena;
    c->end = vm->owned_arena + total;
    return 0;
}

/* Validates the header, then loads tower and projector; 0 on success (vm filled). */
static int load_from_header(MmCtx *c, VisionModel *vm) {
    if (check_kind(c) != 0 || read_dims(c) != 0 || derive_config(c) != 0) return -1;
    if (alloc_storage(c, vm) != 0) return -1;
    if (load_tower(c, vm) != 0 || load_projector(c, vm) != 0) return -1;
    vm->cfg = c->cfg;
    /* Idefics3's prompt convention for one (unsplit) image; the pipeline only uses it when the
     * tokenizer has these tokens. */
    snprintf(vm->frame_open, sizeof(vm->frame_open), "<fake_token_around_image><global-img>");
    snprintf(vm->frame_close, sizeof(vm->frame_close), "<fake_token_around_image>");
    vm->vision_loaded = 1;
    vm->proj_loaded   = 1;
    return 0;
}

TernaryError vision_model_load_mmproj(VisionModel *vm, const char *path) {
    if (!vm || !path) return TN_ERR_INVALID_ARGS;
    MappedFile mf;
    if (mapped_file_open(&mf, path) != TN_OK) {
        TN_LOG_ERR(MM_LOG, "[mmproj] cannot open %s\n", path);
        return TN_ERR_INVALID_ARGS;
    }
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(*h));
    MmCtx *c      = (MmCtx *)calloc(1, sizeof(*c));
    int ok        = h && c && gguf_read_header(h, mf.data, mf.size) == TN_OK;
    if (!ok)
        TN_LOG_ERR(MM_LOG, "[mmproj] '%s' is not a valid GGUF file\n", path);
    else {
        c->hdr  = h;
        c->path = path;
        ok      = load_from_header(c, vm) == 0;
        gguf_header_free(h);
    }
    free(h);
    free(c);
    mapped_file_close(&mf);
    if (!ok) mmproj_gguf_free(vm);
    return ok ? TN_OK : TN_ERR_INVALID_ARGS;
}
