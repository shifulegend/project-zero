/**
 * gguf_quant.h — Phase 34.2b
 *
 * Dequantization for GGUF k-quant and legacy quant formats.
 * Each function expands `n_elems` quantised values from `data` into float32 `out`.
 *
 * Supported formats:
 *   Q8_0  — 8-bit signed int, block size 32, one FP16 scale per block.
 *   Q4_K  — 4-bit k-quant, super-block 256, 8 sub-blocks each with 6-bit scale + min.
 *   Q4_0  — legacy 4-bit, block size 32, one FP16 scale per block (no min offset).
 *
 * For standard float models (DeepSeek, Llama, etc.) the architecture doc mandates
 * proper PTQ (Q4_K / Q8_0) rather than ternary packing.
 * See CPU_LLM_TERNARY_ENGINE.md §"Category 3: Standard Models".
 */
#ifndef TN_CORE_GGUF_QUANT_H
#define TN_CORE_GGUF_QUANT_H
#include <stddef.h>

void gguf_dequant_q8_0(float *out, const void *data, size_t n_elems);
void gguf_dequant_q4_k(float *out, const void *data, size_t n_elems);
void gguf_dequant_q4_0(float *out, const void *data, size_t n_elems);
void gguf_dequant_q5_0(float *out, const void *data, size_t n_elems);
void gguf_dequant_q5_1(float *out, const void *data, size_t n_elems);
void gguf_dequant_q5_k(float *out, const void *data, size_t n_elems);
void gguf_dequant_q6_k(float *out, const void *data, size_t n_elems);
void gguf_dequant_q2_k(float *out, const void *data, size_t n_elems);
void gguf_dequant_q3_k(float *out, const void *data, size_t n_elems);
void gguf_dequant_iq4_nl(float *out, const void *data, size_t n_elems);
void gguf_dequant_q2_0(float *out, const void *data, size_t n_elems);
/* Group-aware Q2_0 dequant: group = TN_Q2_0_G128 (default) or TN_Q2_0_G64 (core/q2_0_layout.h). */
void gguf_dequant_q2_0_g(float *out, const void *data, size_t n_elems, int group);
void gguf_dequant_q4_1(float *out, const void *data, size_t n_elems);
void gguf_dequant_q8_1(float *out, const void *data, size_t n_elems);
void gguf_dequant_q8_k(float *out, const void *data, size_t n_elems);
void gguf_dequant_iq4_xs(float *out, const void *data, size_t n_elems);
void gguf_dequant_iq2_xxs(float *out, const void *data, size_t n_elems);
void gguf_dequant_iq2_xs(float *out, const void *data, size_t n_elems);
void gguf_dequant_iq2_s(float *out, const void *data, size_t n_elems);
void gguf_dequant_iq3_xxs(float *out, const void *data, size_t n_elems);
void gguf_dequant_iq3_s(float *out, const void *data, size_t n_elems);
void gguf_dequant_iq1_s(float *out, const void *data, size_t n_elems);
void gguf_dequant_iq1_m(float *out, const void *data, size_t n_elems);
void gguf_dequant_bf16(float *out, const void *data, size_t n_elems);

#endif /* TN_CORE_GGUF_QUANT_H */
