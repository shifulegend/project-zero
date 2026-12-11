/* Batched forward of a Qwen3.5 hybrid model (several consecutive positions in one pass over the
 * weights) must reproduce running the same tokens one at a time. Needs a real model: set
 * PZ_TEST_Q35_MODEL to a Q2_0 Qwen3.5/3.6 GGUF (e.g. Ternary-Bonsai-2-2B); skipped otherwise. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/model_load.h"
#include "runtime/spec_scratch.h"
#include "test_harness.h"
#include "transformer/forward.h"
#include "transformer/qwen35_batch.h"

enum { N_TOK = 5 };

static float max_abs_diff(const float *a, const float *b, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; i++) m = fmaxf(m, fabsf(a[i] - b[i]));
    return m;
}

static int argmax_of(const float *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[best]) best = i;
    return best;
}

static void run_sequential(LoadedModel *m, ThreadPool *tp, const int *tok, float *logits) {
    int v = m->config.vocab_size;
    for (int k = 0; k < N_TOK; k++) {
        float *l =
            transformer_forward(tok[k], k, &m->config, &m->weights, m->state, &m->moe_config, tp);
        memcpy(logits + (size_t)k * v, l, (size_t)v * sizeof(float));
    }
}

static void check_split(LoadedModel *m, ThreadPool *tp, const int *tok, const float *want,
                        const int *split) {
    int v = m->config.vocab_size;
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    TEST_ASSERT_EQ(spec_batch_scratch_alloc(&sb, &m->config, N_TOK), TN_OK, "scratch");
    float *got = (float *)malloc((size_t)N_TOK * v * sizeof(float));
    int pos    = 0;
    for (int part = 0; split[part] > 0; part++) {
        TernaryError e =
            transformer_forward_batch(tok + pos, pos, split[part], &m->config, &m->weights,
                                      m->state, &sb, &m->moe_config, tp, got + (size_t)pos * v);
        TEST_ASSERT_EQ(e, TN_OK, "batched forward runs");
        pos += split[part];
    }
    for (int k = 0; k < N_TOK; k++) {
        const float *g = got + (size_t)k * v, *w = want + (size_t)k * v;
        TEST_ASSERT(argmax_of(g, v) == argmax_of(w, v), "same next token");
        float diff = max_abs_diff(g, w, v);
        if (getenv("PZ_TEST_VERBOSE")) printf("    row %d max |diff| %g\n", k, diff);
        TEST_ASSERT(diff < 1e-5f, "logits match the sequential run");
    }
    free(got);
    spec_batch_scratch_free(&sb);
}

static void test_batch_matches_sequential(void) {
    const char *path = getenv("PZ_TEST_Q35_MODEL");
    if (!path) {
        printf("  (skipped: PZ_TEST_Q35_MODEL not set)\n");
        return;
    }
    ThreadPool *tp = threadpool_create(4);
    LoadedModel m;
    memset(&m, 0, sizeof(m));
    TEST_ASSERT_EQ(load_gguf_model(&m, path, false, 64, tp, false, NULL), TN_OK, "model loads");
    TEST_ASSERT(qwen35_batch_supported(&m.weights, &m.moe_config, m.state), "batch supported");
    int tok[N_TOK] = {760, 6511, 314, 9338, 369}; /* arbitrary in-vocab ids */
    float *want    = (float *)malloc((size_t)N_TOK * m.config.vocab_size * sizeof(float));
    run_sequential(&m, tp, tok, want);
    int whole[] = {N_TOK, 0}, split[] = {3, 2, 0}, single[] = {1, 1, 1, 1, 1, 0};
    check_split(&m, tp, tok, want, whole);
    check_split(&m, tp, tok, want, split);
    check_split(&m, tp, tok, want, single);
    free(want);
    loaded_model_free(&m);
    threadpool_destroy(tp);
}

int main(void) {
    RUN_TEST(test_batch_matches_sequential);
    TEST_SUMMARY();
}
