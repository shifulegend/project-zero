#ifndef TN_CLI_REPL_H
#define TN_CLI_REPL_H

#include "cli/args.h"
#include "core/config.h"
#include "core/moe_config.h"
#include "core/weights.h"
#include "multimodal/vision_encoder.h"
#include "multimodal/vision_projector.h"
#include "rag/rag_context.h" /* Phase 15 */
#include "runtime/run_state.h"
#include "speculative/draft_model.h" /* Phase 18 */
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer.h"

/* A REPL line is a command when it starts with a single "/"; commands never reach the model. A line
 * starting with "//" is a prompt, and repl_prompt_text() drops one slash from it. */
int repl_is_command_line(const char *line);
const char *repl_prompt_text(const char *line);

/**
 * Run the interactive Read-Eval-Print-Loop (REPL).
 *
 * @param mc     MoE config — NULL or zero-init for dense models.
 * @param rag    Optional RAG context (Phase 15).  Pass NULL to disable memory.
 * @param draft  Optional draft model (Phase 18, speculative decoding).
 *               Pass NULL to use plain generation (the default —
 *               speculative decoding is opt-in only via --draft-model).
 */
void run_repl(Config *p, TransformerWeights *w, const MoEConfig *mc, VisionConfig *vc,
              VisionWeights *vw, VisionProjector *vp, RunState *s, Tokenizer *t, ThreadPool *tp,
              CliArgs *args, RagContext *rag, DraftModel *draft);

#endif // TN_CLI_REPL_H
