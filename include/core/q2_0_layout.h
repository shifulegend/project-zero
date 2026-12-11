#ifndef TN_CORE_Q2_0_LAYOUT_H
#define TN_CORE_Q2_0_LAYOUT_H
/*
 * Q2_0 packing descriptors. GGUF type 42 carries two incompatible packings; the group size is not
 * recoverable from the type id, only from tensor bytes / elements:
 *   group-128: 34 B / 128 elems (2.125 bpw) — original PrismML Bonsai / Ternary-Bonsai-27B
 *   group-64 : 18 B /  64 elems (2.25  bpw) — ggml block_q2_0, Ternary-Bonsai 2.x
 * Both: [d: fp16][qs: 2-bit codes, 4/byte, LSB first], value = (code - 1) * d.
 */
#include <stddef.h>

#define TN_Q2_0_G128 128
#define TN_Q2_0_G64 64

static inline int tn_q2_0_block_bytes(int group) {
    return 2 + group / 4;
}

/* GGUF tensor data starts on a 32-byte boundary (default `general.alignment`), so a tensor's
 * on-disk span (gap to the next tensor offset) exceeds its exact size by at most this much. */
#define TN_Q2_0_SPAN_SLACK 32

/* Group size (128 or 64) implied by a tensor's on-disk span in bytes (next offset - offset; the
 * reader's size_bytes cannot be used: it assumes group-128 for every type-42 tensor). The packing
 * whose exact size fits the span with the smallest alignment remainder wins; 0 if neither fits. */
static inline int tn_q2_0_group_from_span(size_t span_bytes, size_t n_elems) {
    int best            = 0;
    size_t best_rem     = TN_Q2_0_SPAN_SLACK;
    const int groups[2] = {TN_Q2_0_G128, TN_Q2_0_G64};
    for (int i = 0; i < 2 && n_elems; i++) {
        int g = groups[i];
        if (n_elems % (size_t)g) continue;
        size_t exact = n_elems / (size_t)g * (size_t)tn_q2_0_block_bytes(g);
        if (span_bytes < exact || span_bytes - exact >= best_rem) continue;
        best_rem = span_bytes - exact;
        best     = g;
    }
    return best;
}

/* Bytes per element as a double (for bandwidth reporting). */
static inline double tn_q2_0_bytes_per_elem(int group) {
    return (double)tn_q2_0_block_bytes(group) / (double)group;
}

#endif /* TN_CORE_Q2_0_LAYOUT_H */
