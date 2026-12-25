/*
 * tests/test_mamba_block_golden.c -- mamba_block_forward against a copy of its body from
 * before it was split into the reset, convolution and scan helpers. Both run on the same inputs
 * in this process, so the comparison is bit for bit and needs no recorded float hash (expf and
 * log1pf results may differ between compilers). Geometries cover kernel widths 1..5, a state
 * size 1..4, dt ranks 1..3, with and without the convolution and dt biases, two layers (the
 * second must not disturb the first), several steps in a row, a pos 0 reset in the middle, and
 * a non-zero start position. Outputs, residual stream and every state buffer must match.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/weights.h"
#include "math/simd_core_ops.h"
#include "math/simd_dispatch.h"
#include "math/simd_vec_ops.h"
#include "memory/aligned_alloc.h"
#include "sampling/rng.h"
#include "test_harness.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/mamba.h"

static inline float silu(float v) {
    return v / (1.0f + expf(-v));
}
static inline float softplus(float v) {
    return v > 20.0f ? v : log1pf(expf(v));
}

/* The optional-bias select, as a helper only to keep this copy under the complexity limit. */
static float opt_at(const float *p, int i) {
    return p ? p[i] : 0.0f;
}

/* ---- the body of the function before the split (the two bias selects go through opt_at) ---- */
static void old_mamba_block_forward(float *x, float *xb, float *xb2, MambaState *ms,
                                    const MambaWeights *mw, const Config *cfg, const MoEConfig *mc,
                                    int layer, int pos, ThreadPool *tp) {
    (void)mc;
    const int dim = cfg->dim, di = ms->d_inner, ds = ms->d_state;
    const int dc = ms->d_conv, dr = ms->dt_rank, cw = dc > 1 ? dc - 1 : 1;
    /* Each layer resets its own state at position 0 (2026-10-18: was "layer 0
     * resets all", which a distributed worker running layers a..b, a > 0,
     * would never trigger). */
    if (pos == 0) {
        memset(ms->conv_state + (size_t)layer * di * cw, 0, (size_t)di * cw * sizeof(float));
        memset(ms->ssm_state + (size_t)layer * di * ds, 0, (size_t)di * ds * sizeof(float));
    }

    /* norm + in-projection -> [u | z] */
    tn_rmsnorm(xb, x, mw->norm[layer], dim, cfg->rms_norm_eps);
    tn_dense_matmul_dispatch(ms->xz, xb, mw->in_proj[layer], mw->in_type[layer], dim, 2 * di, tp);
    const float *u = ms->xz, *z = ms->xz + di;

    /* depthwise causal conv1d with rolling state, then SiLU */
    float *cst        = ms->conv_state + (size_t)layer * di * cw;
    const float *cwgt = mw->conv_w[layer], *cb = mw->conv_b[layer];
    for (int c = 0; c < di; c++) {
        float *st       = cst + (size_t)c * cw;
        const float *wc = cwgt + (size_t)c * dc;
        float acc       = opt_at(cb, c);
        for (int k = 0; k < dc - 1; k++) acc += wc[k] * st[k];
        acc += wc[dc - 1] * u[c];
        for (int k = 0; k < dc - 2; k++) st[k] = st[k + 1];
        if (dc > 1) st[dc - 2] = u[c];
        ms->xc[c] = silu(acc);
    }

    /* x-projection -> [dt_r | B | C]; dt = softplus(W_dt dt_r + b) */
    tn_dense_matmul_dispatch(ms->xdb, ms->xc, mw->x_proj[layer], mw->x_type[layer], di, dr + 2 * ds,
                             tp);
    tn_dense_matmul_dispatch(ms->dt, ms->xdb, mw->dt_proj[layer], mw->dt_type[layer], dr, di, tp);
    const float *B = ms->xdb + dr, *C = ms->xdb + dr + ds;
    const float *A = mw->A[layer], *Dv = mw->D[layer], *dtb = mw->dt_b[layer];

    /* selective scan (one step), gated by SiLU(z) */
    float *sst = ms->ssm_state + (size_t)layer * di * ds;
    for (int c = 0; c < di; c++) {
        float dt       = softplus(ms->dt[c] + opt_at(dtb, c));
        float xu       = ms->xc[c];
        float *s       = sst + (size_t)c * ds;
        const float *a = A + (size_t)c * ds;
        float yc       = 0.0f;
        for (int n = 0; n < ds; n++) {
            s[n] = s[n] * expf(dt * a[n]) + dt * B[n] * xu;
            yc += s[n] * C[n];
        }
        yc += Dv[c] * xu;
        ms->y[c] = yc * silu(z[c]);
    }

    tn_dense_matmul_dispatch(xb2, ms->y, mw->out_proj[layer], mw->out_type[layer], di, dim, tp);
    tn_vec_add(x, x, xb2, dim);
}

/* ---- test ---- */

#define NL 2

typedef struct {
    int dim, di, ds, dc, dr;
    int conv_bias, dt_bias;
} Geo;

typedef struct {
    float *norm[NL], *in[NL], *cw[NL], *cb[NL], *xw[NL], *dtw[NL], *dtb[NL], *A[NL], *D[NL],
        *out[NL];
} Tensors;

static unsigned long long g_rng;

static float *rand_floats(size_t n, float scale) {
    float *p = (float *)calloc(n ? n : 1, sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = (rng_float(&g_rng) - 0.5f) * scale;
    return p;
}

static void make_tensors(Tensors *t, MambaWeights *mw, const Geo *g) {
    int dim = g->dim, di = g->di, ds = g->ds, dc = g->dc, dr = g->dr;
    for (int l = 0; l < NL; l++) {
        t->norm[l] = rand_floats((size_t)dim, 2.0f);
        t->in[l]   = rand_floats((size_t)2 * di * dim, 0.8f);
        t->cw[l]   = rand_floats((size_t)di * dc, 1.0f);
        t->cb[l]   = rand_floats((size_t)di, 0.5f);
        t->xw[l]   = rand_floats((size_t)(dr + 2 * ds) * di, 0.8f);
        t->dtw[l]  = rand_floats((size_t)di * dr, 1.5f);
        t->dtb[l]  = rand_floats((size_t)di, 3.0f);
        t->A[l]    = rand_floats((size_t)di * ds, 2.0f);
        for (int i = 0; i < di * ds; i++) t->A[l][i] = -fabsf(t->A[l][i]) - 0.1f;
        t->D[l]   = rand_floats((size_t)di, 1.0f);
        t->out[l] = rand_floats((size_t)dim * di, 0.8f);

        mw->norm[l]     = t->norm[l];
        mw->in_proj[l]  = (tn_i8 *)t->in[l];
        mw->in_type[l]  = WEIGHT_TYPE_F32;
        mw->conv_w[l]   = t->cw[l];
        mw->conv_b[l]   = g->conv_bias ? t->cb[l] : NULL;
        mw->x_proj[l]   = (tn_i8 *)t->xw[l];
        mw->x_type[l]   = WEIGHT_TYPE_F32;
        mw->dt_proj[l]  = (tn_i8 *)t->dtw[l];
        mw->dt_type[l]  = WEIGHT_TYPE_F32;
        mw->dt_b[l]     = g->dt_bias ? t->dtb[l] : NULL;
        mw->A[l]        = t->A[l];
        mw->D[l]        = t->D[l];
        mw->out_proj[l] = (tn_i8 *)t->out[l];
        mw->out_type[l] = WEIGHT_TYPE_F32;
    }
}

static void free_tensors(Tensors *t) {
    for (int l = 0; l < NL; l++) {
        free(t->norm[l]);
        free(t->in[l]);
        free(t->cw[l]);
        free(t->cb[l]);
        free(t->xw[l]);
        free(t->dtw[l]);
        free(t->dtb[l]);
        free(t->A[l]);
        free(t->D[l]);
        free(t->out[l]);
    }
}

static size_t conv_len(const MambaState *ms) {
    return (size_t)ms->n_layers * ms->d_inner * (size_t)(ms->d_conv > 1 ? ms->d_conv - 1 : 1);
}

static int same_state(const MambaState *a, const MambaState *b) {
    size_t ssm = (size_t)a->n_layers * a->d_inner * a->d_state;
    size_t xdb = (size_t)a->dt_rank + 2u * (size_t)a->d_state;
    return memcmp(a->conv_state, b->conv_state, conv_len(a) * sizeof(float)) == 0 &&
           memcmp(a->ssm_state, b->ssm_state, ssm * sizeof(float)) == 0 &&
           memcmp(a->xz, b->xz, (size_t)2 * a->d_inner * sizeof(float)) == 0 &&
           memcmp(a->xc, b->xc, (size_t)a->d_inner * sizeof(float)) == 0 &&
           memcmp(a->xdb, b->xdb, xdb * sizeof(float)) == 0 &&
           memcmp(a->dt, b->dt, (size_t)a->d_inner * sizeof(float)) == 0 &&
           memcmp(a->y, b->y, (size_t)a->d_inner * sizeof(float)) == 0;
}

/* One geometry: both implementations over the same step sequence; returns 1 when all agree. */
static int run_geo(const Geo *g, unsigned seed) {
    g_rng = 0x9e3779b97f4a7c15ull ^ seed;
    Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.dim          = g->dim;
    cfg.n_layers     = NL;
    cfg.rms_norm_eps = 1e-5f;
    MoEConfig mc;
    memset(&mc, 0, sizeof(mc));
    mc.is_ssm             = 1;
    mc.ssm_inner_size     = g->di;
    mc.ssm_state_size     = g->ds;
    mc.ssm_conv_kernel    = g->dc;
    mc.ssm_time_step_rank = g->dr;
    MambaWeights *mw      = NULL;
    MambaState *sa = NULL, *sb = NULL;
    Tensors t;
    memset(&t, 0, sizeof(t));
    if (mamba_weights_alloc(&mw, NL) != TN_OK || mamba_state_alloc(&sa, NL, &mc) != TN_OK ||
        mamba_state_alloc(&sb, NL, &mc) != TN_OK)
        return 0;
    make_tensors(&t, mw, g);
    float *xa = rand_floats((size_t)g->dim, 2.0f), *xb_ = (float *)calloc((size_t)g->dim, 4);
    float *xb2 = (float *)calloc((size_t)g->dim, 4), *ya = (float *)calloc((size_t)g->dim, 4);
    float *yb = (float *)calloc((size_t)g->dim, 4), *yb2 = (float *)calloc((size_t)g->dim, 4);
    /* start at a non-zero position (state not reset), then a reset, then more steps */
    static const int POS[] = {3, 4, 5, 0, 1, 2, 3, 0, 1};
    int ok                 = 1;
    for (size_t step = 0; step < sizeof(POS) / sizeof(POS[0]) && ok; step++) {
        int layer    = (int)(step % NL);
        float *x_new = rand_floats((size_t)g->dim, 2.0f);
        memcpy(xa, x_new, (size_t)g->dim * sizeof(float));
        float *xc = (float *)malloc((size_t)g->dim * sizeof(float));
        memcpy(xc, x_new, (size_t)g->dim * sizeof(float));
        old_mamba_block_forward(xa, xb_, xb2, sa, mw, &cfg, &mc, layer, POS[step], NULL);
        mamba_block_forward(xc, yb, yb2, sb, mw, &cfg, &mc, layer, POS[step], NULL);
        ok = memcmp(xa, xc, (size_t)g->dim * sizeof(float)) == 0 && same_state(sa, sb) &&
             memcmp(xb_, yb, (size_t)g->dim * sizeof(float)) == 0 &&
             memcmp(xb2, yb2, (size_t)g->dim * sizeof(float)) == 0;
        free(xc);
        free(x_new);
    }
    free(xa);
    free(xb_);
    free(xb2);
    free(ya);
    free(yb);
    free(yb2);
    free_tensors(&t);
    mamba_state_free(sa);
    mamba_state_free(sb);
    mamba_weights_free(mw);
    return ok;
}

static void test_geometries(void) {
    int agree = 1, n = 0;
    for (int dc = 1; dc <= 5; dc++)
        for (int ds = 1; ds <= 4; ds++)
            for (int flags = 0; flags < 4; flags++) {
                Geo g = {5 + ds,    1 + (dc + ds) % 7, ds, dc, 1 + (dc * ds) % 3,
                         flags & 1, (flags >> 1) & 1};
                agree = run_geo(&g, (unsigned)(++n)) && agree;
            }
    TEST_ASSERT(agree, "mamba_block_forward equals the pre-split body bit for bit");
}

int main(void) {
    tn_simd_init();
    printf("=== mamba_block_forward golden ===\n");
    RUN_TEST(test_geometries);
    TEST_SUMMARY();
}
