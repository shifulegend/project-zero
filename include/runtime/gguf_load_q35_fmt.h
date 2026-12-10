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

/* Q2_0 group (128/64) of a 2-D Q2_0 tensor from its byte size; 0 if not Q2_0 or unrecognised. */
static inline int q35_tensor_q2_0_group(const GGUFTensor *t) {
    if (!t || t->type != GGUF_TYPE_Q2_0 || t->n_dims < 2) return 0;
    size_t n = (size_t)t->dims[0] * (size_t)t->dims[1];
    return tn_q2_0_group_from_size(t->size_bytes, n);
}

/* WEIGHT_TYPE_* code the dense dispatch uses for a Q2_0 tensor of this group. */
static inline int q35_q2_0_weight_type(int group) {
    return group == TN_Q2_0_G64 ? WEIGHT_TYPE_Q2_0_G64 : WEIGHT_TYPE_Q2_0;
}

#endif /* TN_RUNTIME_GGUF_LOAD_Q35_FMT_H */
