#ifndef TN_RUNTIME_GGUF_LOAD_Q35_FMT_H
#define TN_RUNTIME_GGUF_LOAD_Q35_FMT_H
/*
 * Qwen3.5 loader helpers: per-tensor Q2_0 packing detection (core/q2_0_layout.h) and the
 * per-model format probe (Q2_0 group size, F32 ssm_alpha/beta). Header-only and tiny so the
 * loader keeps one concern per file.
 */
#include <stddef.h>

#include "core/gguf_reader.h"
#include "core/q2_0_layout.h"
#include "core/weights.h"

/* On-disk bytes of tensor `t`: distance to the next tensor's data offset (or the end of the data
 * region for the last one). */
static inline size_t q35_tensor_span(const GGUFHeader *hdr, const GGUFTensor *t) {
    uint64_t end = hdr->data_region_size;
    for (uint64_t i = 0; i < hdr->n_tensors; i++) {
        uint64_t o = hdr->tensors[i].offset;
        if (o > t->offset && o < end) end = o;
    }
    return end > t->offset ? (size_t)(end - t->offset) : 0;
}

/* Q2_0 group (128/64) of a 2-D Q2_0 tensor from its on-disk span; 0 if not Q2_0 / unrecognised. */
static inline int q35_tensor_q2_0_group(const GGUFHeader *hdr, const GGUFTensor *t) {
    if (!t || t->type != GGUF_TYPE_Q2_0 || t->n_dims < 2) return 0;
    size_t n = (size_t)t->dims[0] * (size_t)t->dims[1];
    return tn_q2_0_group_from_span(q35_tensor_span(hdr, t), n);
}

/* WEIGHT_TYPE_* code the dense dispatch uses for a Q2_0 tensor of this group. */
static inline int q35_q2_0_weight_type(int group) {
    return group == TN_Q2_0_G64 ? WEIGHT_TYPE_Q2_0_G64 : WEIGHT_TYPE_Q2_0;
}

#endif /* TN_RUNTIME_GGUF_LOAD_Q35_FMT_H */
