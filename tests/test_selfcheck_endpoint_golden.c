/*
 * tests/test_selfcheck_endpoint_golden.c -- api_selfcheck (the source file is included here; the
 * model run is replaced by a stub that records the options it was given and answers from a
 * script): a context missing each of its four model pointers, request bodies with the tolerance
 * and token count absent, in range, on the limits, past them, negative, fractional, exponent
 * notation and not a number, server defaults inside and outside the range, and a probe that
 * passes, fails, is skipped or fails to run. The reply text, the status and the options the stub
 * saw are hashed. Recorded from the function before it was split. PZ_GOLDEN_PRINT=1 prints it.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/api_server.h"
#include "eval/selfcheck.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x204ea4d1fa1b0302ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static int g_script; /* which answer the stub gives */
static SelfCheckOptions g_seen;
static int g_runs;

static TernaryError stub_selfcheck_run(const SelfCheckOptions *opt, const Config *cfg,
                                       const TransformerWeights *w, RunState *s,
                                       const MoEConfig *mc, Tokenizer *tok, ThreadPool *tp,
                                       SelfCheckResult *out) {
    (void)cfg, (void)w, (void)s, (void)mc, (void)tok, (void)tp;
    g_seen = *opt;
    g_runs++;
    if (g_script == 3) return TN_ERR_INVALID_ARGS;
    memset(out, 0, sizeof *out);
    out->verdict = g_script == 0 ? SC_PASS : (g_script == 1 ? SC_FAIL : SC_SKIPPED);
    strcpy(out->act_quant, g_script == 2 ? "n/a" : "int8");
    strcpy(out->classifier, "bf16");
    out->ppl_ref       = 12.5 + g_script;
    out->ppl_cand      = 12.75 + g_script;
    out->delta_pct     = 2.0;
    out->tolerance_pct = opt->tolerance_pct;
    out->n_scored      = opt->n_tokens - 1;
    out->seconds       = 0.25;
    strcpy(out->note, g_script == 2 ? "skipped \"quoted\"\nnote" : "int8 vs float");
    return TN_OK;
}

#define selfcheck_run stub_selfcheck_run
#define api_selfcheck under_test_selfcheck
#include "../src/api/selfcheck_endpoint.c"

static void one(int hole, const char *body, double dtol, int dtok, int script) {
    ApiContext ctx;
    memset(&ctx, 0, sizeof ctx);
    Config cfg;
    TransformerWeights w;
    RunState rs;
    Tokenizer tok;
    ctx.cfg                                      = (hole == 0) ? NULL : &cfg;
    ctx.weights                                  = (hole == 1) ? NULL : &w;
    ctx.run_state                                = (hole == 2) ? NULL : &rs;
    ctx.tok                                      = (hole == 3) ? NULL : &tok;
    ctx.server_config.numerics.quality_tolerance = dtol;
    ctx.server_config.numerics.self_check_tokens = dtok;
    g_script                                     = script;
    g_runs                                       = 0;
    memset(&g_seen, 0, sizeof g_seen);
    int status = -1;
    char *r    = under_test_selfcheck(&ctx, body, &status);
    mix(&status, sizeof status);
    mix(&g_runs, sizeof g_runs);
    mix(&g_seen.tolerance_pct, sizeof g_seen.tolerance_pct); /* not the padding after n_tokens */
    mix(&g_seen.n_tokens, sizeof g_seen.n_tokens);
    if (r) mix(r, strlen(r) + 1);
    free(r);
}

static void sweep_defaults(const char *body) {
    static const double TOLS[] = {0.0, 1.0, 5.0, 100.0, 101.0, -1.0};
    static const int TOKS[]    = {0, 16, 128, 4096, 5000, -1};
    for (size_t t = 0; t < sizeof TOLS / sizeof *TOLS; t++)
        for (size_t k = 0; k < sizeof TOKS / sizeof *TOKS; k++)
            for (int script = 0; script < 4; script++) one(-1, body, TOLS[t], TOKS[k], script);
}

static void test_all(void) {
    static const char *const BODIES[] = {
        NULL,
        "",
        "{}",
        "{\"tolerance\":5}",
        "{\"tokens\":64}",
        "{\"tolerance\":0,\"tokens\":16}",
        "{\"tolerance\":100,\"tokens\":4096}",
        "{\"tolerance\":100.5}",
        "{\"tolerance\":-0.5}",
        "{\"tokens\":15}",
        "{\"tokens\":4097}",
        "{\"tokens\":200.9}",
        "{\"tolerance\":1e1,\"tokens\":1e2}",
        "{\"tolerance\":\"abc\"}",
        "{\"tolerance\":\"5\",\"tokens\":\"64\"}",
        "{\"tolerance\":2.5,\"tokens\":-3}",
        "{\"tokens\":0}",
        "{\"other\":1}",
        "not json",
    };
    for (size_t b = 0; b < sizeof BODIES / sizeof *BODIES; b++) sweep_defaults(BODIES[b]);
    for (int hole = 0; hole < 4; hole++) one(hole, "{}", 5.0, 128, 0);
    one(0, NULL, 5.0, 128, 0);
    int status = -1;
    char *r    = under_test_selfcheck(NULL, "{}", &status); /* no context at all */
    mix(&status, sizeof status);
    if (r) mix(r, strlen(r) + 1);
    free(r);
    if (getenv("PZ_GOLDEN_PRINT"))
        fprintf(stderr, "hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "api_selfcheck matches the recorded hash");
}

int main(void) {
    printf("=== selfcheck endpoint golden ===\n");
    RUN_TEST(test_all);
    TEST_SUMMARY();
}
