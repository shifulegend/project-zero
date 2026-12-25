/*
 * test_q35_state_reset.c — a Qwen3.5 sequence must start from clean linear-attention state. The
 * conv history and recurrent state live in the RunState and used to carry over into the next
 * sequence (a perplexity chunk, a reused REPL/server state) because nothing cleared them at
 * position 0; a model with one carried-over chunk scored 3x worse perplexity than llama.cpp.
 * q35_run_state_reset_layer() is the hook qwen35_attention_forward() calls at position 0.
 */
#include <string.h>

#include "core/config.h"
#include "core/moe_config.h"
#include "runtime/run_state.h"
#include "test_harness.h"

static int all_zero(const float *p, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (p[i] != 0.0f) return 0;
    return 1;
}

static void test_reset_clears_linear_layers_only(void) {
    Config cfg;
    MoEConfig mc;
    memset(&cfg, 0, sizeof cfg);
    memset(&mc, 0, sizeof mc);
    cfg.n_layers               = 4; /* layers 0-2 linear, layer 3 full attention */
    cfg.n_heads                = 2;
    cfg.n_kv_heads             = 2;
    cfg.rope_theta             = 10000.0f;
    mc.has_linear_attn         = 1;
    mc.full_attention_interval = 4;
    mc.attn_head_dim           = 8;
    mc.ssm_conv_kernel         = 4;
    mc.ssm_group_count         = 2;
    mc.ssm_state_size          = 4;
    mc.ssm_time_step_rank      = 2;
    mc.ssm_inner_size          = 8;
    RunState s;
    memset(&s, 0, sizeof s);
    TEST_ASSERT(q35_run_state_alloc(&s, &cfg, &mc, 32) == TN_OK, "alloc");
    size_t conv_dim = 2 * 4 * 2 + 8, conv = 3 * conv_dim, recur = 2 * 4 * 4;
    for (int l = 0; l < 3; l++) {
        for (size_t i = 0; i < conv; i++) s.q35.conv_state[l][i] = 1.0f;
        for (size_t i = 0; i < recur; i++) s.q35.recur_state[l][i] = 2.0f;
    }
    s.q35.key_cache[3][0] = 5.0f;
    q35_run_state_reset_layer(&s, &mc, 1);
    TEST_ASSERT(all_zero(s.q35.conv_state[1], conv) && all_zero(s.q35.recur_state[1], recur),
                "layer 1 conv + recurrent state cleared");
    TEST_ASSERT(s.q35.conv_state[0][conv - 1] == 1.0f && s.q35.recur_state[2][recur - 1] == 2.0f,
                "other layers untouched");
    q35_run_state_reset_layer(&s, &mc, 3); /* full-attention layer: no linear state, no-op */
    TEST_ASSERT(s.q35.key_cache[3][0] == 5.0f, "full-attention layer left alone");
    q35_run_state_free(&s, &cfg, &mc);
}

int main(void) {
    RUN_TEST(test_reset_clears_linear_layers_only);
    TEST_SUMMARY();
}
