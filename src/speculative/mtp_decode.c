#include "speculative/mtp_decode.h"

#include <stdlib.h>
#include <string.h>

#include "math/prism_fold.h"
#include "runtime/qwen35_ckpt.h"
#include "runtime/spec_scratch.h"
#include "sampling/sampling.h"
#include "speculative/spec_decode.h"
#include "transformer/forward.h"
#include "transformer/mtp_draft.h"

typedef struct MtpRun {
    const Config *cfg;
    const TransformerWeights *w;
    RunState *s;
    const MoEConfig *mc;
    Tokenizer *tok;
    ThreadPool *tp;
    MtpHead *mtp;
    SpecBatchScratch sb;
    Q35Ckpt ckpt;
    float *logits2; /* [2][vocab] */
    float *hid;     /* [3][dim]: hprev, row 0, row 1 (primal basis) */
    int prev, stop, max_tokens;
    TokenCallback cb;
    void *ud;
    MtpStats *st;
} MtpRun;

static void run_free(MtpRun *r) {
    spec_batch_scratch_free(&r->sb);
    q35_ckpt_free(&r->ckpt);
    r->s->q35.ckpt = NULL;
    free(r->logits2);
    free(r->hid);
}

static int run_init(MtpRun *r, int vocab) {
    if (spec_batch_scratch_alloc(&r->sb, r->cfg, 2) != TN_OK) return -1;
    if (q35_ckpt_alloc(&r->ckpt, r->cfg, r->mc) != TN_OK) return -1;
    r->logits2 = (float *)malloc(2 * (size_t)vocab * sizeof(float));
    r->hid     = (float *)malloc(3 * (size_t)r->cfg->dim * sizeof(float));
    return r->logits2 && r->hid ? 0 : -1;
}

/* Emits one token; sets r->stop on end-of-generation, on the length limit or a callback request. */
static void emit(MtpRun *r, int token) {
    const Config *c = r->cfg;
    if ((c->eos_token_id > 0 && token == c->eos_token_id) ||
        tokenizer_is_eog(r->tok, token, NULL)) {
        r->stop = 1;
        return;
    }
    const char *piece = tokenizer_decode(r->tok, r->prev, token);
    if (piece && r->cb && r->cb(piece, r->ud)) r->stop = 1;
    r->prev = token;
    if (++r->st->generated >= r->max_tokens) r->stop = 1;
}

/* Main-model final-norm hidden of the last forward, back in the primal basis. */
static void unfold_row(const MtpRun *r, const float *x, float *dst) {
    memcpy(dst, x, (size_t)r->cfg->dim * sizeof(float));
    if (r->w->q35.prism) prism_site_unapply(r->w->q35.prism, PRISM_SITE_HEAD, dst, r->cfg->dim);
}

/* Teacher-forced prompt: fills the main caches and the MTP cache; leaves the last position's
 * hidden in hid[0] and returns the first generated token (argmax of its logits). */
static int prefill(MtpRun *r, const int *toks, int n) {
    int dim   = r->cfg->dim;
    float *lg = NULL;
    for (int i = 0; i < n; i++) {
        lg = transformer_forward(toks[i], i, r->cfg, r->w, r->s, r->mc, r->tp);
        if (!lg) return -1;
        if (i + 1 < n) {
            /* hidden of position i feeds the MTP step of position i + 1 */
            unfold_row(r, r->s->x, r->hid + 2 * dim);
            mtp_draft_step(r->mtp, r->s, r->w, r->cfg, toks[i + 1], r->hid + 2 * dim, i + 1, 0,
                           r->tp);
        }
    }
    unfold_row(r, r->s->x, r->hid);
    return sample_argmax(lg, r->cfg->vocab_size);
}

/* One verify pass over [t, d] at p: row 0 decides whether the draft was right. */
static int verify(MtpRun *r, int t, int d, int p, int *a, int *b) {
    int toks[2]        = {t, d};
    int vocab          = r->cfg->vocab_size;
    r->s->q35.ckpt     = &r->ckpt;
    r->s->q35.ckpt_row = 0;
    TernaryError e =
        transformer_forward_batch(toks, p, 2, r->cfg, r->w, r->s, &r->sb, r->mc, r->tp, r->logits2);
    r->s->q35.ckpt = NULL;
    if (e != TN_OK) return -1;
    *a = sample_argmax(r->logits2, vocab);
    *b = sample_argmax(r->logits2 + vocab, vocab);
    return 0;
}

/* One draft/verify cycle at position p with pending token t (not yet emitted); returns the next
 * pending token and advances *p, or -1 on failure. */
static int cycle(MtpRun *r, int t, int *p) {
    int dim = r->cfg->dim, a, b;
    emit(r, t);
    if (r->stop) return t;
    float *dl = mtp_draft_step(r->mtp, r->s, r->w, r->cfg, t, r->hid, *p, 1, r->tp);
    if (!dl || *p + 2 >= r->cfg->seq_len) return -1;
    int d = sample_argmax(dl, r->cfg->vocab_size);
    if (verify(r, t, d, *p, &a, &b) < 0) return -1;
    r->st->cycles++;
    unfold_row(r, r->sb.x, r->hid + dim);
    if (a != d) {
        q35_ckpt_restore(&r->ckpt, r->s);
        memcpy(r->hid, r->hid + dim, (size_t)dim * sizeof(float));
        *p += 1;
        return a;
    }
    r->st->accepted++;
    emit(r, d);
    unfold_row(r, r->sb.x + dim, r->hid + 2 * dim);
    mtp_draft_step(r->mtp, r->s, r->w, r->cfg, d, r->hid + dim, *p + 1, 0, r->tp);
    memcpy(r->hid, r->hid + 2 * dim, (size_t)dim * sizeof(float));
    *p += 2;
    return b;
}

int mtp_generate(const Config *cfg, const TransformerWeights *w, RunState *s, const MoEConfig *mc,
                 Tokenizer *tok, ThreadPool *tp, MtpHead *mtp, const char *prompt, int max_tokens,
                 TokenCallback callback, void *userdata, MtpStats *stats) {
    MtpRun r;
    memset(&r, 0, sizeof(r));
    r.cfg        = cfg;
    r.w          = w;
    r.s          = s;
    r.mc         = mc;
    r.tok        = tok;
    r.tp         = tp;
    r.mtp        = mtp;
    r.cb         = callback;
    r.ud         = userdata;
    r.st         = stats;
    r.max_tokens = max_tokens;
    r.prev       = -1;
    memset(stats, 0, sizeof(*stats));
    int *toks = (int *)malloc(((size_t)cfg->seq_len + 1) * sizeof(int));
    int n     = toks ? spec_encode_prompt(cfg, tok, prompt, toks) : -1;
    int t = -1, p = n;
    if (n > 0 && n + 2 < cfg->seq_len && run_init(&r, cfg->vocab_size) == 0)
        t = prefill(&r, toks, n);
    while (t >= 0 && !r.stop) t = cycle(&r, t, &p);
    run_free(&r);
    free(toks);
    return n > 0 && stats->generated > 0 ? 0 : -1;
}
