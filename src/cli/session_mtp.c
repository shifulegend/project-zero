#include "cli/session_mtp.h"

#include <stdio.h>

#include "core/log.h"
#include "core/timer.h"
#include "runtime/gguf_load_mtp.h"
#include "speculative/mtp_decode.h"

static int piece_out(const char *piece, void *userdata) {
    (void)userdata;
    fputs(piece, stdout);
    fflush(stdout);
    return 0;
}

/* The reason --mtp cannot run here, or NULL. */
static const char *mtp_refusal(const PzSession *ses) {
    if (!ses->is_gguf || !ses->w.q35.is_q2_0_model || !ses->mc.has_linear_attn)
        return "needs a Qwen 3.5 Q2_0 GGUF model";
    if (ses->args.sampling.temperature > 0.0f) return "needs --temperature 0 (greedy decoding)";
    if (!ses->args.input.prompt || ses->args.server.server_mode) return "works with --prompt only";
    if (ses->args.input.lora_path || ses->draft.active)
        return "cannot be combined with --lora or --draft-model";
    return NULL;
}

int session_load_mtp(PzSession *ses) {
    if (!ses->args.search.mtp) return 0;
    const char *why = mtp_refusal(ses);
    if (why) {
        TN_LOG_ERR("session_mtp", "Error: --mtp %s.\n", why);
        return 1;
    }
    if (mtp_load(&ses->mtp.head, &ses->gguf_hdr, &ses->p, &ses->mc, ses->s->max_seq_len) != TN_OK) {
        TN_LOG_ERR("session_mtp", "Error: this model file has no usable MTP block for --mtp.\n");
        return 1;
    }
    ses->mtp.active = true;
    return 0;
}

void session_run_mtp(PzSession *ses) {
    MtpStats st;
    printf("\n");
    int64_t t0 = timer_now_us();
    if (mtp_generate(&ses->p, &ses->w, ses->s, &ses->mc, &ses->t, ses->tp, &ses->mtp.head,
                     ses->args.input.prompt, ses->args.sampling.max_tokens, piece_out, NULL,
                     &st) != 0) {
        ses->exit_code = 1;
        return;
    }
    double secs = (double)(timer_now_us() - t0) / 1e6;
    TN_LOG_INF("mtp", "\n[mtp] %.2f tok/s (%d tokens incl. prompt pass), %d/%d drafts accepted\n",
               secs > 0 ? st.generated / secs : 0.0, st.generated, st.accepted, st.cycles);
}
