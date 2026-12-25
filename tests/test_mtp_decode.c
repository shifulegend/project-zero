/* Greedy decoding through the model's own MTP block must print exactly what plain greedy decoding
 * prints, including after rejected drafts (the recurrent state is rolled back). Needs a real
 * model: set PZ_TEST_MTP_MODEL to a Qwen 3.5 Q2_0 GGUF that carries an MTP block
 * (Ternary-Bonsai-2.5-27B-mtp); skipped otherwise. PZ_TEST_MTP_NONE names one without a block
 * (Ternary-Bonsai-2-2B), which mtp_load must refuse. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/gguf_load_mtp.h"
#include "runtime/model_load.h"
#include "speculative/mtp_decode.h"
#include "test_harness.h"
#include "tokenizer/tokenizer_gguf.h"

enum { N_GEN = 20 };
static char g_out[2][4096];

static int collect(const char *piece, void *userdata) {
    char *dst = g_out[*(int *)userdata];
    strncat(dst, piece, sizeof(g_out[0]) - strlen(dst) - 1);
    return 0;
}

static void test_mtp_matches_plain(void) {
    const char *path = getenv("PZ_TEST_MTP_MODEL");
    if (!path) {
        printf("  (skipped: PZ_TEST_MTP_MODEL not set)\n");
        return;
    }
    ThreadPool *tp = threadpool_create(4);
    LoadedModel m;
    memset(&m, 0, sizeof(m));
    TEST_ASSERT_EQ(load_gguf_model(&m, path, false, 256, tp, false, NULL), TN_OK, "model loads");
    Tokenizer tok;
    memset(&tok, 0, sizeof(tok));
    TEST_ASSERT_EQ(tokenizer_load_from_gguf(&tok, &m.gguf_hdr), TN_OK, "tokenizer loads");
    MtpHead mtp;
    TEST_ASSERT_EQ(mtp_load(&mtp, &m.gguf_hdr, &m.config, &m.moe_config, 256), TN_OK, "mtp block");
    int plain = 0, spec = 1;
    MtpStats st;
    generate_with_callback(&m.config, &m.weights, m.state, &m.moe_config, &tok, tp,
                           "The capital of France is", N_GEN, 0.0f, 1.0f, false, collect, &plain);
    int rc = mtp_generate(&m.config, &m.weights, m.state, &m.moe_config, &tok, tp, &mtp,
                          "The capital of France is", N_GEN, collect, &spec, &st);
    TEST_ASSERT_EQ(rc, 0, "mtp_generate succeeds");
    TEST_ASSERT(strlen(g_out[0]) > 0, "plain run produced text");
    TEST_ASSERT(strcmp(g_out[0], g_out[1]) == 0, "MTP output equals plain greedy output");
    TEST_ASSERT(st.cycles > 0 && st.accepted > 0, "some drafts accepted");
    mtp_free(&mtp);
    tokenizer_free(&tok);
    loaded_model_free(&m);
    threadpool_destroy(tp);
}

static void test_mtp_refused_without_block(void) {
    const char *path = getenv("PZ_TEST_MTP_NONE");
    if (!path) {
        printf("  (skipped: PZ_TEST_MTP_NONE not set)\n");
        return;
    }
    ThreadPool *tp = threadpool_create(2);
    LoadedModel m;
    memset(&m, 0, sizeof(m));
    TEST_ASSERT_EQ(load_gguf_model(&m, path, false, 64, tp, false, NULL), TN_OK, "model loads");
    MtpHead mtp;
    TEST_ASSERT(mtp_load(&mtp, &m.gguf_hdr, &m.config, &m.moe_config, 64) != TN_OK,
                "no MTP block is refused");
    loaded_model_free(&m);
    threadpool_destroy(tp);
}

int main(void) {
    RUN_TEST(test_mtp_matches_plain);
    RUN_TEST(test_mtp_refused_without_block);
    TEST_SUMMARY();
}
