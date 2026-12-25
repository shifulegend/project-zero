/*
 * src/cli/session_image.c
 *
 * --image with the model's chat template: the rendered prompt is cut at the image, so the KV cache
 * reads [text before][image][text after]. The API does the same per request (api/chat_image.c).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cli/session.h"
#include "core/log.h"
#include "multimodal/vision_pipeline.h"
#include "transformer/gen_prompt.h"

int session_image_templated(const PzSession *ses) {
    const CliArgs *a = &ses->args;
    return a->input.image_path && a->input.prompt && !a->sampling.raw_prompt &&
           ses->t.chat_template && !ses->draft.active && !ses->mtp.active &&
           a->search.mcts.simulations <= 0 && a->sampling.best_of <= 1;
}

int session_prefill_image(PzSession *ses, GenerationParams *gp, char **tail) {
    PromptSplit split;
    gp->image_at = 1; /* the one user turn */
    if (gen_prompt_split_image(&ses->t, gp, ses->args.input.prompt, &split) != 0) {
        TN_LOG_ERR("vision", "[vision] this model's chat template could not place the image\n");
        return 0;
    }
    TernaryError err = vision_pipeline_run_after(
        ses->args.input.image_path, ses->args.input.vision_path, ses->args.input.proj_path, &ses->p,
        &ses->w, ses->s, &ses->mc, &ses->t, ses->tp, split.head);
    free(split.head);
    if (err != TN_OK) {
        free(split.tail);
        return 0;
    }
    *tail               = split.tail;
    gp->continue_prompt = true;
    gp->image_at        = 0;
    return 1;
}
