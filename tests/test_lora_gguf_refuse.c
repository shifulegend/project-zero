/*
 * tests/test_lora_gguf_refuse.c — GGUF LoRA adapters with gaps or defects (issue #132): layers and
 * targets without tensors stay inactive; a non-adapter GGUF, a missing alpha, a lone A, a wrong
 * shape, an embedding tensor, a layer past the model, an unsupported dtype and a truncated file
 * are refused. Fixture writers: lora_gguf_fixture.h.
 */
#include "lora_gguf_fixture.h"

/* Only the output of paths() is used here. */
static void paths(char *bin, char *gg, char *py, size_t n, const char *tag) {
    snprintf(bin, n, "/tmp/tn_lgr_%d_%s.lora.bin", (int)getpid(), tag);
    snprintf(gg, n, "/tmp/tn_lgr_%d_%s.gguf", (int)getpid(), tag);
    snprintf(py, n, "/tmp/tn_lgr_%d_%s_py.gguf", (int)getpid(), tag);
}

static void test_partial_layers(void) {
    Config c = tiny_cfg();
    Values x;
    values_make(&x, &c);
    GSpec g;
    spec_full(&g, &c, &x, 1);
    /* drop every layer-1 tensor of attn_v (the last two V entries) and all FFN-up tensors */
    int keep = 0;
    for (int i = 0; i < g.n; i++) {
        int drop = strstr(g.t[i].name, "blk.1.attn_v") || strstr(g.t[i].name, "ffn_up");
        if (drop)
            free(g.t[i].data);
        else
            g.t[keep++] = g.t[i];
    }
    g.n = keep;
    char bin[96], gg[96], py[96];
    paths(bin, gg, py, sizeof(bin), "part");
    write_gguf(gg, &g);
    LoRAWeights l;
    TernaryError e = lora_load_gguf(&l, gg, c.dim, c.dim, config_kv_dim(&c), c.hidden_dim, NL);
    TEST_ASSERT(e == TN_OK, "adapter missing some layers/targets loads");
    TEST_ASSERT(l.up == NULL, "target with no tensors stays NULL");
    TEST_ASSERT(l.v && l.v[0].rank == RANK && l.v[1].rank == 0, "missing layer stays inactive");
    TEST_ASSERT_FLOAT_EQ(l.q[0].scale, ALPHA / RANK, 1e-6f, "scale is alpha / rank");
    lora_free(&l);
    spec_free(&g);
    values_free(&x);
    remove(gg);
}

/* Loads gg as a model-sized adapter; 1 when the loader refused it. */
static int refused(const Config *c, const char *gg) {
    LoRAWeights l;
    int r = lora_load_gguf(&l, gg, c->dim, c->dim, config_kv_dim(c), c->hidden_dim, NL) != TN_OK;
    if (!r) lora_free(&l);
    return r;
}

static void test_refusals(void) {
    Config c = tiny_cfg();
    Values x;
    values_make(&x, &c);
    char bin[96], gg[96], py[96];
    paths(bin, gg, py, sizeof(bin), "bad");
    GSpec g;
    spec_full(&g, &c, &x, 1);
    write_gguf(gg, &g);
    TEST_ASSERT(!refused(&c, gg), "control: the unmodified adapter loads");

    g.gtype = "model";
    write_gguf(gg, &g);
    TEST_ASSERT(refused(&c, gg), "a GGUF whose general.type is not adapter is refused");
    g.gtype = NULL;
    write_gguf(gg, &g);
    TEST_ASSERT(refused(&c, gg), "a GGUF with no general.type is refused");
    g.gtype     = "adapter";
    g.has_alpha = 0;
    write_gguf(gg, &g);
    TEST_ASSERT(refused(&c, gg), "an adapter without adapter.lora.alpha is refused");
    g.has_alpha = 1;

    g.t[0].d0 += 1; /* wrong n for blk.0.attn_q A (also shifts its byte size) */
    write_gguf(gg, &g);
    TEST_ASSERT(refused(&c, gg), "an A with the wrong input width is refused");
    g.t[0].d0 -= 1;

    g.t[1].type = GGUF_TYPE_Q8_0;
    write_gguf(gg, &g);
    TEST_ASSERT(refused(&c, gg), "an unsupported tensor dtype is refused");
    g.t[1].type = 1;

    free(g.t[1].data);
    memmove(&g.t[1], &g.t[2], sizeof(TSpec) * (size_t)(g.n - 2)); /* drop attn_q B of layer 0 */
    g.n -= 1;
    write_gguf(gg, &g);
    TEST_ASSERT(refused(&c, gg), "an A without its B is refused");
    spec_free(&g);

    spec_full(&g, &c, &x, 1);
    snprintf(g.t[0].name, sizeof(g.t[0].name), "token_embd.weight.lora_a");
    write_gguf(gg, &g);
    TEST_ASSERT(refused(&c, gg), "an embedding LoRA tensor is refused, not dropped");
    snprintf(g.t[0].name, sizeof(g.t[0].name), "blk.0.attn_q.weight.lora_a");
    spec_add(&g, "blk.7.attn_q.weight.lora_a", (uint64_t)c.dim, RANK, 1, x.v[0][0][0]);
    spec_add(&g, "blk.7.attn_q.weight.lora_b", RANK, (uint64_t)c.dim, 1, x.v[0][0][1]);
    write_gguf(gg, &g);
    TEST_ASSERT(refused(&c, gg), "a layer past the base model is refused");
    spec_free(&g);

    spec_full(&g, &c, &x, 1);
    write_gguf(gg, &g);
    Config other = c;
    other.dim    = 32;
    TEST_ASSERT(refused(&other, gg), "an adapter for a different-width model is refused");
    spec_free(&g);

    FILE *f = fopen(gg, "rb");
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fclose(f);
    TEST_ASSERT(truncate(gg, sz - 40) == 0, "truncate fixture");
    TEST_ASSERT(refused(&c, gg), "a truncated adapter is refused");
    values_free(&x);
    remove(gg);
}

int main(void) {
    RUN_TEST(test_partial_layers);
    RUN_TEST(test_refusals);
    TEST_SUMMARY();
}
