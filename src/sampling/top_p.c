#include <math.h>
#include <stdlib.h>

#include "sampling/rng.h"
#include "sampling/sampling.h"

/* Sort helper: index + probability pair for descending sort */
typedef struct {
    float prob;
    int index;
} ProbIndex;

static int compare_prob_desc(const void *a, const void *b) {
    float pa = ((const ProbIndex *)a)->prob;
    float pb = ((const ProbIndex *)b)->prob;
    if (pa > pb) return -1;
    if (pa < pb) return 1;
    return 0;
}

/*
 * Candidate buffer: the nucleus pre-filter below keeps only tokens within 20 nats of the maximum,
 * which is a few dozen in practice, so a small stack array covers the normal case without any
 * allocation. A flat distribution (every token a candidate) falls back to one malloc for that
 * call. There is no shared state, so concurrent samplers (parallel slots, several connection
 * threads) cannot interfere.
 */
#define TOP_P_STACK_CANDIDATES 4096

/* Largest logit, for numerical stability. */
static float logits_max(const float *logits, int vocab_size) {
    float max_val = logits[0];
    for (int i = 1; i < vocab_size; i++) {
        if (logits[i] > max_val) max_val = logits[i];
    }
    return max_val;
}

/* Number of tokens at or above `threshold`. */
static int count_candidates(const float *logits, int vocab_size, float threshold) {
    int n = 0;
    for (int i = 0; i < vocab_size; i++) n += (logits[i] >= threshold);
    return n;
}

/* Collects the tokens at or above `threshold` as exp(logit - max_val); returns their count and
 * the sum of the weights through *sum. */
static int collect_candidates(const float *logits, int vocab_size, float threshold, float max_val,
                              ProbIndex *cand, float *sum) {
    int n = 0;
    *sum  = 0.0f;
    for (int i = 0; i < vocab_size; i++) {
        if (logits[i] >= threshold) {
            float e       = expf(logits[i] - max_val);
            cand[n].prob  = e;
            cand[n].index = i;
            *sum += e;
            n++;
        }
    }
    return n;
}

/* Number of leading (sorted) candidates whose cumulative probability first reaches top_p. */
static int nucleus_cutoff(const ProbIndex *cand, int n, float top_p) {
    float cumulative = 0.0f;
    for (int i = 0; i < n; i++) {
        cumulative += cand[i].prob;
        if (cumulative >= top_p) return i + 1;
    }
    return n;
}

/* Draws from the first `cutoff` candidates, re-normalised. */
static int draw_from_nucleus(const ProbIndex *cand, int cutoff, unsigned long long *rng_state) {
    float trunc_sum = 0.0f;
    for (int i = 0; i < cutoff; i++) trunc_sum += cand[i].prob;

    float r    = rng_float(rng_state) * trunc_sum;
    float cdf  = 0.0f;
    int result = cand[0].index; /* default to top */
    for (int i = 0; i < cutoff; i++) {
        cdf += cand[i].prob;
        if (r < cdf) return cand[i].index;
    }
    return result;
}

/* Normalises, sorts and samples the candidates (steps 3-6). */
static int sample_candidates(ProbIndex *cand, int n, float sum, float top_p,
                             unsigned long long *rng_state) {
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < n; i++) cand[i].prob *= inv_sum;

    /* Sort only the filtered candidates (n << vocab_size typically) */
    qsort(cand, n, sizeof(ProbIndex), compare_prob_desc);
    return draw_from_nucleus(cand, nucleus_cutoff(cand, n, top_p), rng_state);
}

int sample_top_p(float *logits, int vocab_size, float top_p, unsigned long long *rng_state) {
    if (vocab_size <= 0) return 0;

    float max_val = logits_max(logits, vocab_size);

    /*
     * Pre-filter tokens unlikely to be in the top-p nucleus.
     *
     * Tokens where exp(logit - max) < exp(-20) ~ 2e-9 contribute negligibly
     * (< 2e-9 / sum) to any reasonable distribution.  Skipping them avoids
     * ~90-95% of expf() calls and proportionally reduces qsort() cost.
     *
     * The filter is conservative: with top_p=0.9 and temperature=0.7, any token
     * that could ever enter the top-p nucleus must have logit >= max - 20.
     */
    float log_threshold = max_val - 20.0f;
    int n_candidates    = count_candidates(logits, vocab_size, log_threshold);

    /* Edge case: all logits below threshold (shouldn't happen in practice) */
    if (n_candidates == 0) return sample_argmax(logits, vocab_size);

    ProbIndex stack_candidates[TOP_P_STACK_CANDIDATES];
    ProbIndex *cand = stack_candidates;
    if (n_candidates > TOP_P_STACK_CANDIDATES) {
        cand = (ProbIndex *)malloc((size_t)n_candidates * sizeof(ProbIndex));
        if (!cand) return sample_argmax(logits, vocab_size); /* out of memory: stay deterministic */
    }

    float sum;
    int n = collect_candidates(logits, vocab_size, log_threshold, max_val, cand, &sum);

    /* A +inf logit makes exp(logit - max) NaN: no usable distribution, so stay deterministic
     * (2026-11-19). Finite logits always give sum >= 1 (the max itself contributes exp(0)). */
    int result = (!(sum > 0.0f) || !isfinite(sum))
                     ? sample_argmax(logits, vocab_size)
                     : sample_candidates(cand, n, sum, top_p, rng_state);

    if (cand != stack_candidates) free(cand);
    return result;
}
