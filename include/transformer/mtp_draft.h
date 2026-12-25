#ifndef TN_TRANSFORMER_MTP_DRAFT_H
#define TN_TRANSFORMER_MTP_DRAFT_H

#include "core/config.h"
#include "core/mtp.h"
#include "core/weights.h"
#include "runtime/run_state.h"
#include "threading/thread_pool.h"

/* One MTP draft step. `token` was just sampled for position pos; h_prev is the main model's
 * final-norm hidden state at pos - 1 (the one whose logits produced `token`), in the primal basis.
 * The block keeps its own KV cache, so it must be called for consecutive positions. Returns the
 * logits for position pos + 1 (s->logits; s->x is overwritten too), or NULL without computing the
 * head when want_logits is 0 (catch-up of the block's cache for positions that are not drafted). */
float *mtp_draft_step(MtpHead *m, RunState *s, const TransformerWeights *w, const Config *cfg,
                      int token, const float *h_prev, int pos, int want_logits, ThreadPool *tp);

#endif /* TN_TRANSFORMER_MTP_DRAFT_H */
