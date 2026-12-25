#ifndef TN_SPECULATIVE_MTP_DECODE_H
#define TN_SPECULATIVE_MTP_DECODE_H
/*
 * Greedy speculative decoding with the model's own multi-token-prediction block (Qwen 3.5 `nextn`).
 * Each cycle drafts one token with the MTP block, verifies it and extends by one more token in a
 * single batched main-model pass, and rolls the recurrent state back on a rejection, so the output
 * is token-for-token what plain greedy decoding produces. Needs a Qwen 3.5 hybrid with Q2_0 weights
 * (the batched path), no LoRA and temperature 0.
 */
#include "core/config.h"
#include "core/moe_config.h"
#include "core/mtp.h"
#include "core/weights.h"
#include "runtime/run_state.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer.h"
#include "transformer/generate.h"

typedef struct MtpStats {
    int generated, cycles, accepted;
} MtpStats;

/* 0 on success, -1 on failure (nothing generated, e.g. unsupported model or out of memory). */
int mtp_generate(const Config *cfg, const TransformerWeights *w, RunState *s, const MoEConfig *mc,
                 Tokenizer *tok, ThreadPool *tp, MtpHead *mtp, const char *prompt, int max_tokens,
                 TokenCallback callback, void *userdata, MtpStats *stats);

#endif /* TN_SPECULATIVE_MTP_DECODE_H */
