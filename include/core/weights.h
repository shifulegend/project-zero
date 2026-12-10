#ifndef TN_WEIGHTS_H
#define TN_WEIGHTS_H

#include <stdbool.h>

#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/platform.h"

/* Per-projection weight storage type constants (wq_type / wk_type / ... below).
 * Dispatch is purely data-driven — no model-name checks anywhere. */
#define WEIGHT_TYPE_F32 0  /* F32 heap or mmap — existing fallback path */
#define WEIGHT_TYPE_F16 1  /* F16 mmap zero-copy — 2× bandwidth vs F32  */
#define WEIGHT_TYPE_Q4K 3  /* Q4_K mmap zero-copy — fused matmul kernel  */
#define WEIGHT_TYPE_Q2_0 4 /* Q2_0 mmap zero-copy — fused matmul kernel (Qwen3.5/3.6 ternary) */
#define WEIGHT_TYPE_Q4K_X8                                                                         \
    5 /* Q4_K repacked into llama.cpp's block_q4_Kx8 interleaved layout at                         \
       * load time — real multi-row SIMD-lane GEMV kernel (matmul_q4k_x8.c),                     \
       * not just independent-accumulator ILP (see docs/ai/mistakes.md,                            \
       * 2026-07-31 "attempt 6"). Only used when a projection's output                             \
       * dimension is a multiple of 8; falls back to WEIGHT_TYPE_Q4K                               \
       * otherwise (set per-projection at load time, gguf_loader.c). */
#define WEIGHT_TYPE_Q6K                                                                            \
    6 /* Q6_K mmap zero-copy — fused matmul kernel (matmul_q6k.c); Q4_K_M                        \
       * files use it for attn_v/ffn_down. Was dequantised to F32 before                           \
       * 2026-10-18 (~4.9x the bytes per weight). */
#define WEIGHT_TYPE_TERNARY                                                                        \
    7 /* packed ternary rows (core/unpack.h) repacked at load time from a                          \
       * BitNet I2_S GGUF tensor; selects layers_are_ternary. */
/* 2026-10-21: legacy 32-element GGUF quants kept zero-copy and run by the
 * Q8_0-activation integer kernels (math/q8_0_act.c) instead of being
 * dequantized to an F32 heap copy (4-6x the bytes per weight). */
#define WEIGHT_TYPE_Q5_0 8
#define WEIGHT_TYPE_Q5_1 9
#define WEIGHT_TYPE_Q8_0 10
#define WEIGHT_TYPE_Q2_0_G64 11 /* Q2_0 group-64 packing (18 B / 64 elems; Ternary-Bonsai 2.x) */

/* Block size for the classifier INT8/INT4 quantization scale granularity
 * (weights_build_classifier_quant in weights.c, consumed by
 * parallel_matmul_i8/i4 in parallel_matmul.c). 32 matches the sub-block
 * granularity already used by GGUF's own k-quant formats (Q4_K etc. — see
 * gguf_quant.c) — a reasonable, well-precedented default, not a per-model
 * hardcode. */
#define TN_CLS_QUANT_BLOCK 32

/* Attention projections (arrays of n_layers pointers), their scales and weight types. */
typedef struct {
    /* Per-layer attention weights (arrays of n_layers pointers) */
    tn_i8 **wq;               /* Query:  dim * dim */
    tn_i8 **wk;               /* Key:    dim * kv_dim */
    tn_i8 **wv;               /* Value:  dim * kv_dim */
    tn_i8 **wo;               /* Output: dim * dim */
    float *sq, *sk, *sv, *so; /* per-layer scales */
    /* Optional Q/K/V projection biases (Qwen2/2.5 "attn_{q,k,v}.bias"),
     * [n_layers] pointers, NULL entries when the model has none. Added after
     * the projection, before QK-norm/RoPE (llama.cpp build_qkv order). */
    float **bq, **bk, **bv;

    float **norm;     /* dim per layer (input_layernorm) */
    float **sub_norm; /* dim per layer (BitNet attn_sub_norm, may be NULL) */

    /* Per-layer, per-projection weight storage type for non-ternary GGUF
     * models: arrays of n_layers ints, set at load time by gguf_loader from
     * each individual tensor's own on-disk format. Dispatch in attention.c /
     * ffn.c indexes these by [layer] to select the right kernel per
     * projection. The ternary path (layers_are_ternary=true) ignores these
     * fields entirely.
     *
     * Two dimensions of "not actually uniform" here, both found bringing up
     * Qwen3-8B-Q4_K_M (2026-07-30):
     *  1. Per-projection: mixed-precision GGUF schemes (e.g. Q4_K_M) assign
     *     different quant types to different tensor roles in the same
     *     model — attn_v/ffn_down are often Q6_K (dequanted to F32 here)
     *     while attn_q/k/o and ffn_gate/up are Q4_K (zero-copy). A single
     *     shared flag fed wv/w2's F32-heap data to the Q4_K kernel as if it
     *     were raw Q4_K bytes whenever any *other* projection was Q4_K.
     *  2. Per-layer: even for one fixed role (e.g. attn_v), the type is NOT
     *     constant across layers — this file's attn_v/ffn_down are Q6_K on
     *     layers 0-3 but Q4_K on layers 4-5, back to Q6_K on layer 6, etc.
     *     A single scalar per role (last-layer-wins) misdispatched every
     *     layer whose type didn't match the last one loaded — silent
     *     numerical garbage that happened to stay finite for a few layers
     *     before producing an actual NaN/Inf that then poisoned the rest of
     *     the forward pass. Confirmed via --dump-tensors: l_out absmax grew
     *     14 -> 53 -> 71 -> 75 over layers 0-3, then NaN from layer 4 on. */
    int *wq_type, *wk_type, *wv_type, *wo_type; /* [n_layers], attention */
} WeightsAttn;

/* Dense FFN projections, their scales and weight types. */
typedef struct {
    /* Per-layer FFN weights */
    tn_i8 **w1;          /* Gate:   dim * hidden_dim */
    tn_i8 **w2;          /* Down:   hidden_dim * dim */
    tn_i8 **w3;          /* Up:     dim * hidden_dim */
    float *s1, *s2, *s3; /* per-layer scales */

    float **norm;     /* dim per layer (post_attention_layernorm) */
    float **sub_norm; /* hidden_dim per layer (BitNet ffn_sub_norm, may be NULL) */

    int *w1_type, *w2_type, *w3_type; /* [n_layers], FFN gate/down/up */
} WeightsFfn;

/* Output classifier (lm_head): BF16 table, ternary, INT8 / INT4 copies or the zero-copy quantized
 * one. */
typedef struct {
    /* Output classifier: dim * vocab_size.
     * Weight-tied to token_embedding_table when is_ternary is false. */
    tn_u16 *w;
    float scale;
    bool is_ternary; /* true = separate packed ternary lm_head */

    /*
     * INT8 quantized classifier (computed at load time from BF16 wcls).
     * Halves LM head bandwidth (656 MB BF16 → 328 MB INT8) for ~2x speedup
     * on the classifier matmul, which is 35% of total inference time.
     * Set to NULL when wcls_is_ternary (ternary path is already fast).
     *
     * Weights are stored as unsigned uint8 (original + 128 bias).
     *
     * 2026-07-31: switched from one scale per ROW to one scale per
     * TN_CLS_QUANT_BLOCK-element BLOCK, with each block's scale chosen to
     * minimize squared reconstruction error rather than pure max-abs — a
     * real user-reported gap (GitHub issue #27: single-row-scale rounding
     * "completely ignores the whole issue of perplexity"). See
     * docs/ai/mistakes.md for the before/after and the honest throughput
     * tradeoff (the VNNI dpbusds fast path, which relied on one row-wide
     * bias correction that doesn't hold per-block, was dropped in favor of
     * the portable FMA path applied per block).
     */
    tn_u8 *i8;        /* vocab_size * dim unsigned (biased +128), or NULL */
    float *i8_scales; /* vocab_size * ceil(dim/TN_CLS_QUANT_BLOCK) block scales, or NULL */

    /*
     * INT4 quantized classifier (computed at load time from BF16 wcls).
     * Packs 2 weights per byte: low nibble = w[2k], high nibble = w[2k+1].
     * Unsigned storage: w_signed + 8 → [1, 15] (symmetric around 8).
     * Halves LM head bandwidth again (328 MB INT8 → 164 MB INT4).
     * Same 2026-07-31 block-wise-scale change as wcls_i8_scales above —
     * this was the specific path GitHub issue #27 called out ("maximum
     * reduction to INT4 as a mere casting").
     */
    tn_u8 *i4;        /* vocab_size * ceil(dim/2) packed, or NULL */
    float *i4_scales; /* vocab_size * ceil(dim/TN_CLS_QUANT_BLOCK) block scales, or NULL */

    /* 2026-10-21: zero-copy quantized LM head — GGUF output.weight kept in
     * its own Q4_K/Q6_K format (as llama.cpp runs it) instead of being
     * widened to a BF16 wcls copy (DeepSeek-V2-Lite: 172 MB streamed per
     * token instead of 420 MB, and 420 MB less RSS). forward.c uses it
     * whenever non-NULL and the user did not pass --classifier. Points into
     * the mmap; never freed. */
    const void *raw;
    int raw_type; /* GGUF_TYPE_Q4_K or GGUF_TYPE_Q6_K */

} WeightsCls;

/*
 * Phase 17: Mixture of Experts (MoE) weights.
 * All pointers are NULL for dense models (BitNet, Llama).
 * Populated by moe_weights_alloc() + moe_weights_map() for MoE models.
 *
 * Dimensions:
 *   gate_w[layer]       → packed ternary [dim × num_experts]
 *   w{1,2,3}[layer][e] → packed ternary expert FFN weights
 *   s{1,2,3}[layer][e] → per-expert ternary scales
 *
 * Shared experts (DeepSeek-V2 style — always active per MoE layer):
 *   w{1,2,3}[layer] → packed ternary shared FFN weights
 *   s{1,2,3}[layer] → shared expert scales
 *   NULL when MoEConfig.n_shared_experts == 0
 */
typedef struct {
    tn_i8 **gate_w; /* [n_layers] gate matrix pointers           */
    float *gate_s;  /* [n_layers] gate scale factors             */
    tn_i8 ***w1;    /* [n_layers][num_experts] gate/up proj      */
    tn_i8 ***w2;    /* [n_layers][num_experts] down proj         */
    tn_i8 ***w3;    /* [n_layers][num_experts] up proj           */
    float **s1;     /* [n_layers][num_experts] w1 scales         */
    float **s2;     /* [n_layers][num_experts] w2 scales         */
    float **s3;     /* [n_layers][num_experts] w3 scales         */

    int alloc_layers; /* number of layers allocated for MoE arrays */
} WeightsMoe;

/* Shared experts (DeepSeek-V2): an always-active FFN per MoE layer; NULL when
 * MoEConfig.n_shared_experts == 0. */
typedef struct {
    /* Shared experts (DeepSeek-V2): always-active FFN per MoE layer */
    tn_i8 **w1; /* [n_layers] shared gate_proj              */
    tn_i8 **w2; /* [n_layers] shared down_proj              */
    tn_i8 **w3; /* [n_layers] shared up_proj                */
    float *s1;  /* [n_layers] shared w1 scale               */
    float *s2;  /* [n_layers] shared w2 scale               */
    float *s3;  /* [n_layers] shared w3 scale               */
    /* Per-layer quant type for shared expert projections.
     * GGUF type code stored per layer: 12=Q4_K (use parallel_matmul_q4k),
     * 13=Q5_K→F32 (use parallel_matmul_float32), 0=F32.
     * NULL when all layers use the same type (use scalar has_shared_w*_quant).
     * Follows the w2_per_layer pattern for consistency. */
    int *w1_type_per_layer; /* per-layer GGUF type for gate proj */
    int *w2_type_per_layer; /* per-layer GGUF type for down proj */
    int *w3_type_per_layer; /* per-layer GGUF type for up   proj */
} WeightsShared;

/* Routed expert weights kept in GGUF-quantized form. */
typedef struct {
    /* GGUF DeepSeek: routed expert weights kept in quantized form to avoid
     * dequantizing ~50 GB of expert data upfront. When present=true:
     *   w{1,3}[l][e] → raw quantized bytes (mmap pointer, NOT heap)
     *   w2[l][e]         → raw quantized bytes (mmap pointer, NOT heap)
     *   s{1,2,3}[l][e] unused (set to 0.0f)
     * Dequantization happens per-expert at inference time in moe_ffn.c. */
    bool present;       /* true = routed expert weights are quantized */
    int w13_type;       /* GGUFType for w1/w3 — fallback when per_layer is NULL */
    int w2_type;        /* GGUFType for w2 (down experts) — layer 0 fallback   */
    int *w13_per_layer; /* per-layer GGUFType for w1/w3; NULL=use above */
    int *w2_per_layer;  /* per-layer GGUFType for w2;    NULL=use above */
} WeightsExpertQuant;

/* Phase 17.6: MLA weights. */
typedef struct {
    /* Phase 17.6: MLA (Multi-head Latent Attention) weight pointers.
     * All NULL for non-MLA models — zero memory overhead.
     * Populated by moe_weights_alloc() + moe_weights_map() when has_mla=1.
     *
     * Dimensions (DeepSeek-V2-Lite example):
     *   wq[layer]    → packed ternary [n_heads*(qk_nope+qk_rope) × dim]
     *                       e.g. [3072 × 2048]
     *   wkv_a[layer] → packed ternary [(kv_lora_rank+qk_rope) × dim]
     *                       e.g. [576 × 2048]
     *   wkv_b[layer] → packed ternary [n_kv_heads*(qk_nope+v_head) × kv_lora_rank]
     *                       e.g. [4096 × 512]
     */
    tn_i8 **wq;    /* [n_layers] full Q projection              */
    tn_i8 **wkv_a; /* [n_layers] KV compress projection         */
    tn_i8 **wkv_b; /* [n_layers] KV expand projection           */
    float *sq;     /* [n_layers] Q projection scale             */
    float *skv_a;  /* [n_layers] KV compress scale              */
    float *skv_b;  /* [n_layers] KV expand scale                */
    /* true = MLA projection weights (wq/wkv_a/wkv_b/wo) are stored as raw
     * quantized bytes (heap copy) rather than dequantized F32.
     * When set, wq/wkv_a/wkv_b/wo store raw Q4_K bytes. */
    bool has_quant;
} WeightsMla;

/* Qwen3.5/3.6 hybrid Gated-DeltaNet + Gated-Attention weights. */
typedef struct {
    /*
     * Qwen3.5/3.6 hybrid Gated-DeltaNet + Gated-Attention weights (see
     * MoEConfig.has_linear_attn). All NULL/false for every other model.
     *
     * Full-attention layers (q35_layer_is_full_attn() true) reuse the
     * existing wq/wk/wv/wo fields above (same semantic role: Q/K/V/output
     * projections — wq holds the combined Q+gate projection, width
     * 2*n_head*attn_head_dim) plus the two per-head RMSNorm weights below.
     * Dense FFN (w1/w2/w3) and both RMSNorms (attn.norm / ffn.norm)
     * are shared by both layer types — Qwen3.5's FFN is plain SwiGLU.
     *
     * Linear-attention (Gated DeltaNet) layers use ssm_* instead;
     * wq/wk/wv/wo stay NULL for those layers (same NULL-for-inapplicable-
     * layer-type convention already used by MLA's wq/wk/wv vs wq).
     */
    float **attn_q_norm; /* [n_layers] full-attn: RMSNorm weight, len=attn_head_dim */
    float **attn_k_norm; /* [n_layers] full-attn: RMSNorm weight, len=attn_head_dim */

    tn_i8 **ssm_qkv;     /* [n_layers] linear-attn: combined q+k+v proj (pre-conv) */
    tn_i8 **ssm_gate;    /* [n_layers] linear-attn: z output-gate proj */
    float **ssm_conv1d;  /* [n_layers] linear-attn: depthwise causal conv kernel, F32,
                                   [conv_kernel][key_dim*2+value_dim] */
    float **ssm_dt_bias; /* [n_layers] linear-attn: dt bias, F32, [ssm_time_step_rank] */
    float **ssm_a;       /* [n_layers] linear-attn: per-head decay param, F32,
                                   [ssm_time_step_rank] */
    tn_i8 **ssm_alpha;   /* [n_layers] linear-attn: alpha (dt) proj, dim -> ssm_time_step_rank */
    tn_i8 **ssm_beta;    /* [n_layers] linear-attn: beta (write-strength) proj, same shape */
    float **ssm_norm;    /* [n_layers] linear-attn: gated RMSNorm weight, F32,
                                   [ssm_state_size] (== head_v_dim) */
    tn_i8 **ssm_out;     /* [n_layers] linear-attn: output proj, ssm_inner_size -> dim */

    /* Zero-copy Q2_0 embedding / LM-head tables (used instead of embd_f32 /
     * token_embedding_table / wcls when is_q2_0_model is set — Q2_0 is
     * too large to dequantize upfront: ~5 GB each for a 27B-class model). */
    bool is_q2_0_model;
    int q2_0_group;   /* TN_Q2_0_G128 / TN_Q2_0_G64 (core/q2_0_layout.h), 0 when not a Q2_0 model */
    const struct PrismFold *prism; /* Prism Hadamard-latent fold description, NULL when absent */
    bool ssm_ab_f32;  /* ssm_alpha/ssm_beta are plain F32 (Ternary-Bonsai 2.x) instead of Q2_0 */
    const void *token_embd_raw;
    const void *output_raw;
} WeightsQwen35;

/* Qwen3-MoE per-head QK RMSNorm weights. */
typedef struct {
    /*
     * Qwen3-MoE per-head QK-norm weights (see MoEConfig.has_qk_norm). All
     * NULL for every other model. Consumed only by qwen3moe_attention.c's
     * dedicated forward function (not the generic GQA path in
     * attention.c) — arch-prefixed like attn_q_norm/k_norm above,
     * since both are per-arch-specific-function state, not shared code.
     */
    float **attn_q_norm; /* [n_layers] RMSNorm weight, len=attn_head_dim */
    float **attn_k_norm; /* [n_layers] RMSNorm weight, len=attn_head_dim */
} WeightsQwen3Moe;

typedef struct {
    /* Token embedding table: vocab_size * dim stored as bfloat16 (tn_u16).
     * Used by the classifier (lm_head) and as BF16 lookup fallback.
     * When embd_f32 is non-NULL (GGUF quantized models), embed_token uses
     * the F32 table directly — matching llama.cpp's single-conversion path. */
    tn_u16 *token_embedding_table;

    /* F32 embedding table (optional): populated for GGUF models where
     * token_embd.weight is quantized (Q4_K etc.). Matches llama.cpp's
     * ggml_get_rows() path: Q4_K → F32 directly, no BF16 intermediate.
     * NULL for .bin format models and BF16/F16/F32 GGUF embeddings. */
    float *embd_f32;

    float *rms_final_weight; /* dim */
    bool layers_are_ternary;

    WeightsAttn attn;
    WeightsFfn ffn;
    WeightsCls cls;
    WeightsMoe moe;
    WeightsShared shared;
    WeightsExpertQuant expert_quant;
    WeightsMla mla;
    WeightsQwen35 q35;
    WeightsQwen3Moe qwen3moe;

    /* Phase 22-SSM: Mamba block weights (MoEConfig.is_ssm). NULL for every
     * other model; owned here and released by weights_free_pointers(). */
    struct MambaWeights *mamba;
} TransformerWeights;

/**
 * Allocate the pointer arrays (not the weight data itself — that's mmap'd).
 */
TernaryError weights_alloc_pointers(TransformerWeights *w, const Config *cfg);

/**
 * Free the pointer arrays.
 */
void weights_free_pointers(TransformerWeights *w);

/**
 * Map weight pointers from mmap'd binary data.
 *
 * @param mc  MoE config — pass NULL or a zero-init struct for dense models.
 *            When mc->is_moe, per-layer dense FFN is skipped for MoE layers
 *            and moe_weights_map() is called automatically at the end.
 *
 * File layout for scale_mode=2 (ternary MoE):
 *   [0..127]   Header + MoE config (weight_data pointer starts at byte 128)
 *   [128+]     Per-layer weights (attention only for MoE layers)
 *   [after]    MoE block (gate + per-expert FFNs + optional shared expert)
 */
TernaryError weights_map(TransformerWeights *w, const Config *cfg, const MoEConfig *mc, tn_i8 *data,
                         size_t data_size);

/**
 * Build INT8 and INT4 quantized classifier variants from the BF16 wcls table.
 * Called from weights_map() (native format) and weights_from_gguf() (GGUF).
 * No-op when wcls_is_ternary is true or hardware does not benefit.
 */
void weights_build_classifier_quant(TransformerWeights *w, const Config *cfg);

#endif /* TN_WEIGHTS_H */
