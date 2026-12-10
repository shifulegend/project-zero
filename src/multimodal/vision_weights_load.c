#include "multimodal/vision_weights_load.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/binary_io.h"
#include "core/log.h"
#include "memory/aligned_alloc.h"

/* Pointer to a float array at byte offset |off| into |base| (the caller checks the bounds). */
static float *fptr(const void *base, size_t off) {
    return (float *)((const char *)base + off);
}

/* True when none of the n pointers is NULL. */
static int all_set(const void *const *p, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (!p[i]) return 0;
    return 1;
}

/* A read position in the mapped vision.bin: `take` hands out the next `count` floats as a pointer
 * into the mapping, or NULL when they would run past the end (size math is overflow-checked, so a
 * hostile header cannot wrap the bound). */
typedef struct {
    const char *base;
    size_t off, size;
} VisionCursor;

static float *cursor_take(VisionCursor *c, size_t count) {
    size_t nbytes;
    if (tn_size_mul_overflow(count, sizeof(float), &nbytes) || nbytes > c->size - c->off)
        return NULL;
    float *p = (float *)(c->base + c->off);
    c->off += nbytes;
    return p;
}

/* Floats in a rows x cols matrix; SIZE_MAX (never fits) when the product overflows. */
static size_t matrix_floats(int rows, int cols) {
    size_t n;
    return tn_size_mul_overflow((size_t)rows, (size_t)cols, &n) ? SIZE_MAX : n;
}

/* 1 when every dimension read from the header is in range. */
static int header_config_valid(const VisionConfig *c) {
    int layers_ok = c->n_layers >= 1 && c->n_layers <= 128;
    int widths_ok = c->embed_dim >= 1 && c->embed_dim <= 8192 && c->hidden_dim >= 1;
    int counts_ok = c->n_heads >= 1 && c->n_heads <= 64 && c->patch_dim >= 1 && c->num_patches >= 1;
    return layers_ok && widths_ok && counts_ok;
}

/* Reads and validates the 64-byte header; false when the file is not a usable vision.bin. */
static int parse_header(const void *d, size_t sz, VisionConfig *cfg) {
    if (sz < 64) {
        TN_LOG_ERR("vision", "[vision] file too small\n");
        return 0;
    }
    uint32_t magic = tn_rd_u32(d, 0);
    if (magic != VISION_BIN_MAGIC) {
        TN_LOG_INF("vision", "[vision] bad magic 0x%08X (expected 0x%08X)\n", magic,
                   VISION_BIN_MAGIC);
        return 0;
    }
    /* uint32_t version = tn_rd_u32(d, 4); -- reserved for future */
    VisionConfig c = *cfg;
    c.n_layers     = tn_rd_i32(d, 8);
    c.embed_dim    = tn_rd_i32(d, 12);
    c.hidden_dim   = tn_rd_i32(d, 16);
    c.n_heads      = tn_rd_i32(d, 20);
    c.patch_dim    = tn_rd_i32(d, 24);
    c.num_patches  = tn_rd_i32(d, 28);
    if (!header_config_valid(&c)) {
        TN_LOG_ERR("vision", "[vision] invalid config in header\n");
        return 0;
    }
    *cfg = c;
    return 1;
}

/* Flat arrays point straight into the mapping, starting after the 64-byte header. */
static int load_flat_arrays(VisionWeights *w, VisionCursor *c, const VisionConfig *cfg) {
    w->patch_proj_w         = cursor_take(c, matrix_floats(cfg->embed_dim, cfg->patch_dim));
    w->patch_proj_b         = cursor_take(c, (size_t)cfg->embed_dim);
    w->pos_embed            = cursor_take(c, matrix_floats(cfg->num_patches, cfg->embed_dim));
    w->rms_final_weight     = cursor_take(c, (size_t)cfg->embed_dim);
    const void *const got[] = {w->patch_proj_w, w->patch_proj_b, w->pos_embed, w->rms_final_weight};
    if (all_set(got, 4)) return 1;
    TN_LOG_INF("vision", "[vision] truncated in the flat arrays\n");
    return 0;
}

/* The nine per-layer pointer-array fields of VisionWeights, by offset. */
#define LAYER_FIELDS(X)                                                                            \
    X(rms_att_weight) X(rms_ffn_weight) X(wq) X(wk) X(wv) X(wo) X(w1) X(w2) X(w3)

static void layer_tables_free(VisionWeights *w) {
#define X(f)                                                                                       \
    free(w->f);                                                                                    \
    w->f = NULL;
    LAYER_FIELDS(X)
#undef X
}

static int layer_tables_alloc(VisionWeights *w, int n_layers) {
#define X(f) w->f = (float **)calloc((size_t)n_layers, sizeof(float *));
    LAYER_FIELDS(X)
#undef X
    const void *const got[] = {
        w->rms_att_weight, w->rms_ffn_weight, w->wq, w->wk, w->wv, w->wo, w->w1, w->w2, w->w3};
    if (all_set(got, 9)) return 1;
    TN_LOG_ERR("vision", "[vision] OOM allocating per-layer pointer arrays\n");
    layer_tables_free(w);
    return 0;
}

/* Points layer `l`'s nine tensors into the mapping, in file order. */
static int load_layer(VisionWeights *w, VisionCursor *c, const VisionConfig *cfg, int l) {
    size_t e = (size_t)cfg->embed_dim, sq = matrix_floats(cfg->embed_dim, cfg->embed_dim);
    size_t up               = matrix_floats(cfg->hidden_dim, cfg->embed_dim);
    w->rms_att_weight[l]    = cursor_take(c, e);
    w->rms_ffn_weight[l]    = cursor_take(c, e);
    w->wq[l]                = cursor_take(c, sq);
    w->wk[l]                = cursor_take(c, sq);
    w->wv[l]                = cursor_take(c, sq);
    w->wo[l]                = cursor_take(c, sq);
    w->w1[l]                = cursor_take(c, up);
    w->w2[l]                = cursor_take(c, up);
    w->w3[l]                = cursor_take(c, up);
    const void *const got[] = {w->rms_att_weight[l],
                               w->rms_ffn_weight[l],
                               w->wq[l],
                               w->wk[l],
                               w->wv[l],
                               w->wo[l],
                               w->w1[l],
                               w->w2[l],
                               w->w3[l]};
    return all_set(got, 9);
}

/* ── Vision encoder loader ──────────────────────────────────────────────── */
TernaryError vision_model_load_encoder(VisionModel *vm, const char *path) {
    if (!vm || !path) return TN_ERR_INVALID_ARGS;

    TernaryError err = mapped_file_open(&vm->vision_mf, path);
    if (err != TN_OK) {
        TN_LOG_ERR("vision", "[vision] cannot open %s\n", path);
        return err;
    }
    VisionWeights *w = &vm->weights;
    VisionCursor cur = {(const char *)vm->vision_mf.data, 64, vm->vision_mf.size};
    if (!parse_header(vm->vision_mf.data, cur.size, &vm->cfg)) goto fail;
    memset(w, 0, sizeof(*w));
    if (!load_flat_arrays(w, &cur, &vm->cfg)) goto fail;
    if (!layer_tables_alloc(w, vm->cfg.n_layers)) goto fail;
    for (int l = 0; l < vm->cfg.n_layers; l++) {
        if (load_layer(w, &cur, &vm->cfg, l)) continue;
        TN_LOG_INF("vision", "[vision] truncated at layer %d\n", l);
        layer_tables_free(w);
        goto fail;
    }
    vm->vision_loaded = 1;
    return TN_OK;

fail:
    mapped_file_close(&vm->vision_mf);
    return TN_ERR_INVALID_ARGS;
}

/* ── Projector loader ───────────────────────────────────────────────────── */
TernaryError vision_model_load_projector(VisionModel *vm, const char *path) {
    if (!vm || !path) return TN_ERR_INVALID_ARGS;

    TernaryError err = mapped_file_open(&vm->proj_mf, path);
    if (err != TN_OK) {
        TN_LOG_ERR("vision", "[vision] cannot open projector %s\n", path);
        return err;
    }

    const void *d = vm->proj_mf.data;
    size_t sz     = vm->proj_mf.size;

    if (sz < 64) {
        TN_LOG_ERR("vision", "[vision] projector file too small\n");
        goto fail;
    }

    uint32_t magic = tn_rd_u32(d, 0);
    if (magic != PROJECTOR_BIN_MAGIC) {
        TN_LOG_INF("vision", "[vision] projector bad magic 0x%08X\n", magic);
        goto fail;
    }

    int vision_dim   = tn_rd_i32(d, 8);
    int llm_dim      = tn_rd_i32(d, 12);
    int hidden_dim   = tn_rd_i32(d, 16);
    int has_bias     = tn_rd_i32(d, 20);
    int scale_factor = tn_rd_i32(d, 24); /* 0 or 1 → no pixel shuffle; >1 → pixel shuffle */
    if (scale_factor <= 0) scale_factor = 1;

    if (vision_dim < 1 || llm_dim < 1 || hidden_dim < 0) {
        TN_LOG_ERR("vision", "[vision] invalid projector config\n");
        goto fail;
    }

    VisionProjector *proj = &vm->proj;
    proj->vision_dim      = vision_dim;
    proj->llm_dim         = llm_dim;
    proj->hidden_dim      = hidden_dim;
    proj->scale_factor    = scale_factor;

    size_t off = 64;

#define PROJ_PTR(field, count)                                                                     \
    do {                                                                                           \
        size_t nbytes = (size_t)(count) * sizeof(float);                                           \
        if (off + nbytes > sz) {                                                                   \
            TN_LOG_INF("vision", "[vision] projector truncated at " #field "\n");                  \
            goto fail;                                                                             \
        }                                                                                          \
        proj->field = fptr(d, off);                                                                \
        off += nbytes;                                                                             \
    } while (0)

    if (hidden_dim == 0) {
        /* Single-linear + pixel-shuffle mode: w_up holds the full linear weight.
         * Input to the linear is vision_dim * scale_factor^2 (post pixel-shuffle). */
        int s2          = scale_factor * scale_factor;
        int shuffle_dim = vision_dim * s2;
        proj->w_down    = NULL;
        proj->bias_down = NULL;
        PROJ_PTR(w_up, (size_t)llm_dim * shuffle_dim);
        if (has_bias) {
            PROJ_PTR(bias_up, llm_dim);
        } else {
            proj->bias_up = NULL;
        }
    } else {
        /* Two-layer MLP mode. */
        PROJ_PTR(w_down, (size_t)hidden_dim * vision_dim);
        if (has_bias) {
            PROJ_PTR(bias_down, hidden_dim);
        } else {
            proj->bias_down = NULL;
        }
        PROJ_PTR(w_up, (size_t)llm_dim * hidden_dim);
        if (has_bias) {
            PROJ_PTR(bias_up, llm_dim);
        } else {
            proj->bias_up = NULL;
        }
    }

#undef PROJ_PTR

    vm->proj_loaded = 1;
    return TN_OK;

fail:
    mapped_file_close(&vm->proj_mf);
    return TN_ERR_INVALID_ARGS;
}

void vision_model_print_info(const VisionModel *vm) {
    printf("Vision Model:\n");
    if (vm->vision_loaded) {
        printf("  Encoder: %d layers, embed=%d, hidden=%d, heads=%d, patches=%d\n",
               vm->cfg.n_layers, vm->cfg.embed_dim, vm->cfg.hidden_dim, vm->cfg.n_heads,
               vm->cfg.num_patches);
        printf("  Patch dim: %d  (patch_size=%d px)\n", vm->cfg.patch_dim,
               (int)(0.5f + __builtin_sqrtf((float)(vm->cfg.patch_dim / 3))));
    } else {
        printf("  Encoder: not loaded\n");
    }
    if (vm->proj_loaded) {
        printf("  Projector: %d → %d (hidden %d)\n", vm->proj.vision_dim, vm->proj.llm_dim,
               vm->proj.hidden_dim);
    } else {
        printf("  Projector: not loaded\n");
    }
}

void vision_model_free(VisionModel *vm) {
    if (!vm) return;
    if (vm->vision_loaded) {
        layer_tables_free(&vm->weights);
        mapped_file_close(&vm->vision_mf);
        vm->vision_loaded = 0;
    }
    if (vm->proj_loaded) {
        mapped_file_close(&vm->proj_mf);
        vm->proj_loaded = 0;
    }
}
