/* Loading a model into a session that started without one (issue #153): the phases main() runs
 * for --model, and the way back when one of them fails. */

#include <stdio.h>
#include <string.h>

#include "cli/session.h"
#include "core/progress.h"

/* Forgets the released model, so the session is as it was before the load. */
static void clear_model(PzSession *ses) {
    ses->is_gguf                 = 0;
    ses->s                       = NULL;
    ses->gguf_store              = NULL;
    ses->chat_template_from_file = 0;
    ses->chat_template_builtin   = 0;
    ses->lora_active             = false;
    ses->rag_ok                  = 0;
    memset(&ses->p, 0, sizeof(ses->p));
    memset(&ses->w, 0, sizeof(ses->w));
    memset(&ses->mc, 0, sizeof(ses->mc));
    memset(&ses->gguf_hdr, 0, sizeof(ses->gguf_hdr));
    memset(&ses->mf, 0, sizeof(ses->mf));
    memset(&ses->t, 0, sizeof(ses->t));
    memset(&ses->draft, 0, sizeof(ses->draft));
    memset(&ses->mtp, 0, sizeof(ses->mtp));
    memset(&ses->prm, 0, sizeof(ses->prm));
    memset(&ses->lora, 0, sizeof(ses->lora));
    memset(&ses->rag, 0, sizeof(ses->rag));
    ses->args.input.model_path = NULL;
}

/* The phases after the weights: tokenizer, optional parts, settings, accuracy checks. */
static int finish_load(PzSession *ses) {
    if (session_setup_tokenizer(ses) != 0) return -1;
    tn_progress_stage(4, 4, "Ready.", ses->stdout_is_tty);
    tn_progress_done(ses->stdout_is_tty);
    if (session_load_extras(ses) != 0) return -1;
    session_apply_runtime_options(ses);
    session_accuracy_checks(ses);
    return 0;
}

int session_load_runtime(PzSession *ses, const char *path) {
    int n = snprintf(ses->picked_model, sizeof(ses->picked_model), "%s", path);
    if (n < 0 || (size_t)n >= sizeof(ses->picked_model)) return -1;
    ses->args.input.model_path = ses->picked_model;
    if (session_probe_format(ses) != 0 || session_load_model(ses) != 0) {
        clear_model(ses);
        return -1;
    }
    if (finish_load(ses) == 0) return 0;
    session_release_model(ses);
    clear_model(ses);
    return -1;
}
