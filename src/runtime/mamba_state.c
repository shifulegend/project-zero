/*
 * src/core/mamba_state.c
 *
 * Allocation of the Mamba weight tables and recurrent state. Split out of transformer/mamba.c so
 * the core weight and run-state code can free them without including the transformer module; the
 * code is unchanged.
 */

#include "runtime/mamba_state.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "core/platform.h"
#include "memory/aligned_alloc.h"
#include "memory/safe_alloc.h"

/* The per-layer tables of MambaWeights: where each pointer lives and the size of its elements. */
typedef struct {
    size_t offset, elem;
} WeightSlot;

#define PTR_SLOT(f)                                                                                \
    { offsetof(MambaWeights, f), sizeof(void *) }
#define INT_SLOT(f)                                                                                \
    { offsetof(MambaWeights, f), sizeof(int) }
static const WeightSlot WEIGHT_SLOTS[] = {
    PTR_SLOT(norm),    PTR_SLOT(conv_w),  PTR_SLOT(conv_b),  PTR_SLOT(dt_b),     PTR_SLOT(A),
    PTR_SLOT(D),       PTR_SLOT(in_proj), PTR_SLOT(x_proj),  PTR_SLOT(dt_proj),  PTR_SLOT(out_proj),
    INT_SLOT(in_type), INT_SLOT(x_type),  INT_SLOT(dt_type), INT_SLOT(out_type),
};
#define N_WEIGHT_SLOTS (sizeof(WEIGHT_SLOTS) / sizeof(WEIGHT_SLOTS[0]))

/* Reads / writes one table pointer by its slot (the tables have different pointer types). */
static void *slot_get(const MambaWeights *mw, const WeightSlot *s) {
    void *p;
    memcpy(&p, (const char *)mw + s->offset, sizeof p);
    return p;
}

static void slot_set(MambaWeights *mw, const WeightSlot *s, void *p) {
    memcpy((char *)mw + s->offset, &p, sizeof p);
}

TernaryError mamba_weights_alloc(MambaWeights **out, int n_layers) {
    if (!out || n_layers <= 0) return TN_ERR_INVALID_ARGS;
    MambaWeights *mw = (MambaWeights *)calloc(1, sizeof(*mw));
    if (!mw) return TN_ERR_OOM;
    mw->n_layers = n_layers;
    for (size_t i = 0; i < N_WEIGHT_SLOTS; i++) {
        slot_set(mw, &WEIGHT_SLOTS[i], calloc((size_t)n_layers, WEIGHT_SLOTS[i].elem));
        if (slot_get(mw, &WEIGHT_SLOTS[i])) continue;
        mamba_weights_free(mw);
        return TN_ERR_OOM;
    }
    *out = mw;
    return TN_OK;
}

void mamba_weights_free(MambaWeights *mw) {
    if (!mw) return;
    /* Tensor data is owned by the mmap / GGUF weight store, not by us. */
    for (size_t i = 0; i < N_WEIGHT_SLOTS; i++) free(slot_get(mw, &WEIGHT_SLOTS[i]));
    free(mw);
}

/* 1 when the layer count and every SSM dimension are usable. */
static int state_dims_valid(int n_layers, const MoEConfig *mc) {
    return n_layers > 0 && mc->ssm_inner_size > 0 && mc->ssm_state_size > 0 &&
           mc->ssm_conv_kernel > 0 && mc->ssm_time_step_rank > 0;
}

static float *zeroed_floats(size_t n) {
    return (float *)tn_aligned_calloc(n, sizeof(float), TN_SIMD_ALIGN);
}

/* The recurrent state: convolution window and SSM state for every layer (zeroed). */
static TernaryError state_tables_alloc(MambaState *ms) {
    size_t conv_n, ssm_n;
    if (tn_size_mul3((size_t)ms->n_layers, (size_t)ms->d_inner,
                     (size_t)(ms->d_conv > 1 ? ms->d_conv - 1 : 1), &conv_n) ||
        tn_size_mul3((size_t)ms->n_layers, (size_t)ms->d_inner, (size_t)ms->d_state, &ssm_n))
        return TN_ERR_OOM;
    ms->conv_state = zeroed_floats(conv_n);
    ms->ssm_state  = zeroed_floats(ssm_n);
    return ms->conv_state && ms->ssm_state ? TN_OK : TN_ERR_OOM;
}

/* The per-token scratch (zeroed). */
static TernaryError state_scratch_alloc(MambaState *ms) {
    ms->xz  = zeroed_floats((size_t)ms->d_inner * 2);
    ms->xc  = zeroed_floats((size_t)ms->d_inner);
    ms->xdb = zeroed_floats((size_t)ms->dt_rank + 2u * (size_t)ms->d_state);
    ms->dt  = zeroed_floats((size_t)ms->d_inner);
    ms->y   = zeroed_floats((size_t)ms->d_inner);
    return ms->xz && ms->xc && ms->xdb && ms->dt && ms->y ? TN_OK : TN_ERR_OOM;
}

/* Allocates the state and scratch for the dimensions in `ms`. Whatever was allocated stays in `ms`
 * on failure, for mamba_state_free(). */
static TernaryError state_buffers_alloc(MambaState *ms) {
    TernaryError err = state_tables_alloc(ms);
    return err != TN_OK ? err : state_scratch_alloc(ms);
}

TernaryError mamba_state_alloc(MambaState **out, int n_layers, const MoEConfig *mc) {
    if (!out || !mc || !state_dims_valid(n_layers, mc)) return TN_ERR_INVALID_ARGS;
    MambaState *ms = (MambaState *)calloc(1, sizeof(*ms));
    if (!ms) return TN_ERR_OOM;
    ms->n_layers     = n_layers;
    ms->d_inner      = mc->ssm_inner_size;
    ms->d_state      = mc->ssm_state_size;
    ms->d_conv       = mc->ssm_conv_kernel;
    ms->dt_rank      = mc->ssm_time_step_rank;
    TernaryError err = state_buffers_alloc(ms);
    if (err != TN_OK) {
        mamba_state_free(ms);
        return err;
    }
    *out = ms;
    return TN_OK;
}

void mamba_state_free(MambaState *ms) {
    if (!ms) return;
    tn_aligned_free(ms->conv_state);
    tn_aligned_free(ms->ssm_state);
    tn_aligned_free(ms->xz);
    tn_aligned_free(ms->xc);
    tn_aligned_free(ms->xdb);
    tn_aligned_free(ms->dt);
    tn_aligned_free(ms->y);
    free(ms);
}

void mamba_state_reset(MambaState *ms) {
    if (!ms) return;
    int cw = ms->d_conv > 1 ? ms->d_conv - 1 : 1;
    memset(ms->conv_state, 0, (size_t)ms->n_layers * ms->d_inner * cw * sizeof(float));
    memset(ms->ssm_state, 0, (size_t)ms->n_layers * ms->d_inner * ms->d_state * sizeof(float));
}
