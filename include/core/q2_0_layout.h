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

/* Group size (128 or 64) implied by a tensor's byte size, or 0 if neither packing fits. */
static inline int tn_q2_0_group_from_size(size_t size_bytes, size_t n_elems) {
    if (n_elems && n_elems % TN_Q2_0_G128 == 0 &&
        size_bytes == n_elems / TN_Q2_0_G128 * (size_t)tn_q2_0_block_bytes(TN_Q2_0_G128))
        return TN_Q2_0_G128;
    if (n_elems && n_elems % TN_Q2_0_G64 == 0 &&
        size_bytes == n_elems / TN_Q2_0_G64 * (size_t)tn_q2_0_block_bytes(TN_Q2_0_G64))
        return TN_Q2_0_G64;
    return 0;
}

/* Bytes per element as a double (for bandwidth reporting). */
static inline double tn_q2_0_bytes_per_elem(int group) {
    return (double)tn_q2_0_block_bytes(group) / (double)group;
}

#endif /* TN_CORE_Q2_0_LAYOUT_H */
