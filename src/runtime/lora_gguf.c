#include "runtime/lora_gguf.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/fp16.h"
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "core/log.h"
#include "memory/mapped_file.h"

#define LORA_GGUF_MAX_RANK 4096

/* One adaptable projection: its GGUF tensor-name stem, where its module array lives and the
 * widths of A's rows (n) and B's rows (d) for the base model. */
typedef struct {
    const char *stem;
    LoRAModule **field;
    int n, d;
} GgufTarget;

typedef struct {
    LoRAWeights *lora;
    const GGUFHeader *hdr;
    int n_layers;
    float alpha;
} GgufCtx;

int lora_file_is_gguf(const char *path) {
    FILE *f = path ? fopen(path, "rb") : NULL;
    if (!f) return 0;
    uint32_t magic = 0;
    int ok         = fread(&magic, sizeof(magic), 1, f) == 1 && magic == GGUF_MAGIC;
    fclose(f);
    return ok;
}

/* Fills the seven targets in LoRaTargetBit order for this base model. */
static void fill_targets(GgufTarget *t, LoRAWeights *lora, const int dims[5]) {
    const int dim = dims[0], q_dim = dims[1], kv_dim = dims[2], hidden_dim = dims[3];
    const int q_out = dims[4];
    const GgufTarget specs[LORA_TARGET_COUNT] = {
        {"attn_q", &lora->q, dim, q_out},           {"attn_k", &lora->k, dim, kv_dim},
        {"attn_v", &lora->v, dim, kv_dim},          {"attn_output", &lora->o, q_dim, dim},
        {"ffn_gate", &lora->gate, dim, hidden_dim}, {"ffn_up", &lora->up, dim, hidden_dim},
        {"ffn_down", &lora->down, hidden_dim, dim},
    };
    memcpy(t, specs, sizeof(specs));
}

/* 0 when the file declares itself a LoRA adapter and carries a usable alpha. */
static int check_metadata(const GGUFHeader *h, const char *path, float *alpha) {
    char kind[32];
    if (gguf_meta_str_copy(h, "general.type", kind, sizeof(kind)) < 0 ||
        strcmp(kind, "adapter") != 0) {
        TN_LOG_ERR("lora", "[lora] '%s' is a GGUF but not an adapter (general.type != adapter)\n",
                   path);
        return -1;
    }
    if (gguf_meta_str_copy(h, "adapter.type", kind, sizeof(kind)) >= 0 &&
        strcmp(kind, "lora") != 0) {
        TN_LOG_ERR("lora", "[lora] '%s' is a '%s' adapter; only 'lora' is supported\n", path, kind);
        return -1;
    }
    if (!gguf_meta_find(h, "adapter.lora.alpha")) {
        TN_LOG_ERR("lora", "[lora] '%s' has no adapter.lora.alpha\n", path);
        return -1;
    }
    *alpha = gguf_meta_f32(h, "adapter.lora.alpha", 0.0f);
    if (!isfinite(*alpha)) {
        TN_LOG_ERR("lora", "[lora] '%s' has a non-finite adapter.lora.alpha\n", path);
        return -1;
    }
    return 0;
}

/* Splits "blk.<layer>.<stem>.weight.lora_a|lora_b". 1 on a match (outputs set), else 0. */
static int parse_name(const char *name, const GgufTarget *tg, int *layer, int *target, int *is_b) {
    if (strncmp(name, "blk.", 4) != 0) return 0;
    char *end;
    long l = strtol(name + 4, &end, 10);
    if (end == name + 4 || *end != '.') return 0;
    if (l < 0 || l > 1000000) return 0;
    for (int t = 0; t < LORA_TARGET_COUNT; t++) {
        size_t n = strlen(tg[t].stem);
        if (strncmp(end + 1, tg[t].stem, n) != 0) continue;
        const char *rest = end + 1 + n;
        int a            = strcmp(rest, ".weight.lora_a") == 0;
        if (!a && strcmp(rest, ".weight.lora_b") != 0) continue;
        *layer  = (int)l;
        *target = t;
        *is_b   = !a;
        return 1;
    }
    return 0;
}

/* 0 when every tensor of the file is a projection LoRA pair of a layer the model has. */
static int check_tensor_names(const GGUFHeader *h, const char *path, const GgufTarget *tg,
                              int n_layers) {
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        int layer, target, is_b;
        if (!parse_name(h->tensors[i].name, tg, &layer, &target, &is_b)) {
            TN_LOG_ERR("lora",
                       "[lora] '%s': tensor '%s' is not an attention/FFN projection "
                       "adapter tensor this loader can apply\n",
                       path, h->tensors[i].name);
            return -1;
        }
        if (layer >= n_layers) {
            TN_LOG_ERR("lora", "[lora] '%s': tensor '%s' is past the base model's %d layers\n",
                       path, h->tensors[i].name, n_layers);
            return -1;
        }
    }
    return 0;
}

/* Widens n little-endian F16 values at src into out. */
static void decode_f16(float *out, const uint8_t *src, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint16_t v;
        memcpy(&v, src + i * 2, sizeof(v));
        out[i] = tn_fp16_to_f32(v);
    }
}

/* Decodes a whole F32/F16/BF16 tensor of n values into a new float array; NULL on an
 * unsupported type or OOM. */
static float *decode_tensor(const GGUFTensor *t, size_t n) {
    float *out = (float *)malloc(n * sizeof(float));
    if (!out) return NULL;
    if (t->type == GGUF_TYPE_F32)
        memcpy(out, t->data, n * sizeof(float));
    else if (t->type == GGUF_TYPE_BF16)
        gguf_dequant_bf16(out, t->data, n);
    else if (t->type == GGUF_TYPE_F16)
        decode_f16(out, (const uint8_t *)t->data, n);
    else {
        free(out);
        return NULL;
    }
    return out;
}

/* 0 when t is a 2-D F32/F16/BF16 tensor of {d0, d1} with its bytes inside the file. */
static int tensor_shape_ok(const GGUFTensor *t, uint64_t d0, uint64_t d1) {
    int type_ok = t->type == GGUF_TYPE_F32 || t->type == GGUF_TYPE_F16 || t->type == GGUF_TYPE_BF16;
    if (!type_ok) {
        TN_LOG_ERR("lora", "[lora] tensor '%s' is %s; only F32, F16 and BF16 adapters load\n",
                   t->name, gguf_type_name(t->type));
        return -1;
    }
    int shape_ok = t->n_dims == 2 && t->dims[0] == d0 && t->dims[1] == d1;
    if (!shape_ok || !t->data) {
        TN_LOG_ERR("lora",
                   "[lora] tensor '%s' has the wrong shape for this base model "
                   "(expected {%llu, %llu}) or is truncated\n",
                   t->name, (unsigned long long)d0, (unsigned long long)d1);
        return -1;
    }
    return 0;
}

/* Decodes the checked pair a/b (rank r, shapes already validated) into *m. */
static int decode_pair(const GgufCtx *c, const GgufTarget *tg, const GGUFTensor *a,
                       const GGUFTensor *b, uint64_t rank, LoRAModule *m) {
    float *A = decode_tensor(a, (size_t)rank * (size_t)tg->n);
    float *B = decode_tensor(b, (size_t)tg->d * (size_t)rank);
    if (!A || !B) {
        free(A);
        free(B);
        TN_LOG_ERR("lora", "[lora] out of memory reading '%s'\n", a->name);
        return -1;
    }
    m->A     = A;
    m->B     = B;
    m->rank  = (int)rank;
    m->scale = c->alpha / (float)rank;
    return 0;
}

/* Finds layer l's A and B of a target. 1 when both exist, 0 when neither does (inactive layer),
 * -1 (logged) when only one does. */
static int find_pair(const GgufCtx *c, const GgufTarget *tg, int l, const GGUFTensor **a,
                     const GGUFTensor **b) {
    char na[GGUF_MAX_KEY_LEN], nb[GGUF_MAX_KEY_LEN];
    snprintf(na, sizeof(na), "blk.%d.%s.weight.lora_a", l, tg->stem);
    snprintf(nb, sizeof(nb), "blk.%d.%s.weight.lora_b", l, tg->stem);
    *a = gguf_find_tensor(c->hdr, na);
    *b = gguf_find_tensor(c->hdr, nb);
    if (!*a && !*b) return 0;
    if (!*a || !*b) {
        TN_LOG_ERR("lora", "[lora] '%s' has no matching A/B partner\n", *a ? nb : na);
        return -1;
    }
    return 1;
}

/* Reads layer l's pair of one target into *m. 0 on success (also when the pair is absent: the
 * module stays inactive); a lone A or B, a shape mismatch or a bad dtype is an error. */
static int load_module(const GgufCtx *c, const GgufTarget *tg, int l, LoRAModule *m) {
    const GGUFTensor *a, *b;
    int found = find_pair(c, tg, l, &a, &b);
    if (found <= 0) return found;
    uint64_t rank = a->n_dims == 2 ? a->dims[1] : 0;
    if (rank < 1 || rank > LORA_GGUF_MAX_RANK) {
        TN_LOG_ERR("lora", "[lora] tensor '%s' has an invalid rank\n", a->name);
        return -1;
    }
    if (tensor_shape_ok(a, (uint64_t)tg->n, rank) != 0) return -1;
    if (tensor_shape_ok(b, rank, (uint64_t)tg->d) != 0) return -1;
    return decode_pair(c, tg, a, b, rank, m);
}

/* Loads every layer of one target; leaves *tg->field NULL when no layer has a tensor of it. */
static int load_target(const GgufCtx *c, const GgufTarget *tg) {
    LoRAModule *arr = (LoRAModule *)calloc((size_t)c->n_layers, sizeof(LoRAModule));
    if (!arr) return -1;
    *tg->field = arr;
    int any    = 0;
    for (int l = 0; l < c->n_layers; l++) {
        if (load_module(c, tg, l, &arr[l]) != 0) return -1;
        if (arr[l].rank > c->lora->rank) c->lora->rank = arr[l].rank;
        any |= arr[l].rank != 0;
    }
    if (!any) {
        free(arr);
        *tg->field = NULL;
    }
    return 0;
}

static TernaryError load_from_header(LoRAWeights *lora, const GGUFHeader *h, const char *path,
                                     const int dims[5], int n_layers) {
    GgufTarget tg[LORA_TARGET_COUNT];
    GgufCtx c = {lora, h, n_layers, 0.0f};
    fill_targets(tg, lora, dims);
    if (check_metadata(h, path, &c.alpha) || check_tensor_names(h, path, tg, n_layers))
        return TN_ERR_INVALID_ARGS;
    lora->n_layers   = n_layers;
    lora->alpha      = c.alpha;
    lora->dim        = dims[0];
    lora->hidden_dim = dims[3];
    for (int t = 0; t < LORA_TARGET_COUNT; t++) {
        if (load_target(&c, &tg[t]) != 0) return TN_ERR_INVALID_ARGS;
    }
    if (lora->rank == 0) {
        TN_LOG_ERR("lora", "[lora] '%s' holds no adapter tensors\n", path);
        return TN_ERR_INVALID_ARGS;
    }
    return TN_OK;
}

/* Maps path, parses its GGUF header and loads the adapter from it. */
static TernaryError load_mapped(LoRAWeights *lora, const char *path, const int dims[5],
                                int n_layers) {
    MappedFile mf;
    TernaryError err = mapped_file_open(&mf, path);
    if (err != TN_OK) {
        TN_LOG_ERR("lora", "[lora] cannot open %s\n", path);
        return err;
    }
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(*h));
    if (!h) {
        mapped_file_close(&mf);
        return TN_ERR_OOM;
    }
    err = gguf_read_header(h, mf.data, mf.size);
    if (err != TN_OK) {
        TN_LOG_ERR("lora", "[lora] '%s' is not a valid GGUF file\n", path);
    } else {
        err = load_from_header(lora, h, path, dims, n_layers);
        if (err != TN_OK) lora_free(lora);
        gguf_header_free(h);
    }
    free(h);
    mapped_file_close(&mf);
    return err;
}

/* 1 when every width of the base model is positive. */
static int model_dims_valid(const int dims[5], int n_layers) {
    for (int i = 0; i < 5; i++)
        if (dims[i] <= 0) return 0;
    return n_layers > 0;
}

TernaryError lora_load_gguf_q(LoRAWeights *lora, const char *path, int dim, int q_dim,
                              int q_out_dim, int kv_dim, int hidden_dim, int n_layers) {
    if (!lora || !path) return TN_ERR_INVALID_ARGS;
    memset(lora, 0, sizeof(*lora));
    const int q       = q_dim > 0 ? q_dim : dim;
    const int dims[5] = {dim, q, kv_dim, hidden_dim, q_out_dim > 0 ? q_out_dim : q};
    if (!model_dims_valid(dims, n_layers)) return TN_ERR_INVALID_ARGS;
    return load_mapped(lora, path, dims, n_layers);
}

TernaryError lora_load_gguf(LoRAWeights *lora, const char *path, int dim, int q_dim, int kv_dim,
                            int hidden_dim, int n_layers) {
    return lora_load_gguf_q(lora, path, dim, q_dim, 0, kv_dim, hidden_dim, n_layers);
}

TernaryError lora_load_auto_q(LoRAWeights *lora, const char *path, int dim, int q_dim,
                              int q_out_dim, int kv_dim, int hidden_dim, int n_layers) {
    if (lora_file_is_gguf(path))
        return lora_load_gguf_q(lora, path, dim, q_dim, q_out_dim, kv_dim, hidden_dim, n_layers);
    return lora_load_q(lora, path, dim, q_dim, q_out_dim, kv_dim, hidden_dim, n_layers);
}

TernaryError lora_load_auto(LoRAWeights *lora, const char *path, int dim, int q_dim, int kv_dim,
                            int hidden_dim, int n_layers) {
    return lora_load_auto_q(lora, path, dim, q_dim, 0, kv_dim, hidden_dim, n_layers);
}
