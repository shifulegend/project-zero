/* Qwen3.5 / 3.6 hybrid (Gated-DeltaNet + gated attention) weight loader. */

#include <stdio.h>
#include <stdlib.h>

#include "core/gguf_quant.h"
#include "core/log.h"
#include "core/moe_config.h"
#include "core/platform.h"
#include "math/matmul_q4k_x8.h"
#include "memory/mapped_file.h"
#include "runtime/gguf_load_q35_fmt.h"
#include "runtime/gguf_load_q35_prism.h"
#include "runtime/gguf_load_util.h"
#include "runtime/gguf_loader.h"
#include "runtime/hardware_profile.h"
#include "runtime/mamba_state.h"

/* ── weights_from_gguf_qwen35() — Qwen3.5/3.6 hybrid attention loader ───── */

/* Zero-copy loader for a Q2_0 projection weight: the whole model is Q2_0
 * (per README: "true 1.71 bits/weight ... no high-precision escape hatches"),
 * so unlike LOAD_PROJ above this does not fall back to F32 dequant — a 27B
 * model fully dequantized to F32 would need ~109 GB, impossible on a normal
 * host. Errors loudly if a tensor turns out not to be Q2_0. */
#define Q35_LOAD_Q2_0(field, tname)                                                                \
    do {                                                                                           \
        snprintf(name_buf, sizeof(name_buf), "blk.%d." tname, l);                                  \
        const GGUFTensor *_t = gguf_find_tensor(hdr, name_buf);                                    \
        if (!_t) {                                                                                 \
            TN_LOG_ERR("gguf_loader", "[gguf_loader] missing tensor '%s'\n", name_buf);            \
            return TN_ERR_INVALID_WEIGHTS;                                                         \
        }                                                                                          \
        if (q35_tensor_q2_0_group(hdr, _t) != w->q35.q2_0_group) {                                      \
            TN_LOG_ERR("gguf_loader",                                                              \
                       "[gguf_loader] qwen35: '%s' must be Q2_0 group-%d (got %d '%s')\n",         \
                       name_buf, w->q35.q2_0_group, (int)_t->type, gguf_type_name(_t->type));      \
            return TN_ERR_INVALID_WEIGHTS;                                                         \
        }                                                                                          \
        (field)[l] = (tn_i8 *)_t->data; /* zero-copy raw Q2_0 bytes */                             \
    } while (0)

/* ssm_alpha / ssm_beta: Q2_0 in the original Bonsai files, plain F32 in Ternary-Bonsai 2.x. The
 * model-wide format (w->q35.ssm_ab_f32) was probed up front; every layer must agree. */
#define Q35_LOAD_AB(field, tname)                                                                  \
    do {                                                                                           \
        if (w->q35.ssm_ab_f32) {                                                                   \
            snprintf(name_buf, sizeof(name_buf), "blk.%d." tname, l);                              \
            const GGUFTensor *_f = gguf_find_tensor(hdr, name_buf);                                \
            if (!_f || _f->type != GGUF_TYPE_F32) {                                                \
                TN_LOG_ERR("gguf_loader", "[gguf_loader] qwen35: '%s' must be F32\n", name_buf);   \
                return TN_ERR_INVALID_WEIGHTS;                                                     \
            }                                                                                      \
            (field)[l] = (tn_i8 *)_f->data; /* zero-copy F32 */                                    \
        } else {                                                                                   \
            Q35_LOAD_Q2_0(field, tname);                                                           \
        }                                                                                          \
    } while (0)

#define Q35_LOAD_NORM(field, tname, n_elems)                                                       \
    do {                                                                                           \
        snprintf(name_buf, sizeof(name_buf), "blk.%d." tname, l);                                  \
        (field)[l] = gguf_ld_norm_to_f32(hdr, name_buf, (size_t)(n_elems), store);                 \
        if (!(field)[l]) return TN_ERR_INVALID_WEIGHTS;                                            \
    } while (0)

/* Probe model-wide formats once: Q2_0 group size (from token_embd) and whether ssm_alpha/beta are
 * F32 (from the first linear-attention layer). Per-tensor checks in the loaders enforce them. */
static TernaryError q35_probe_formats(TransformerWeights *w, const GGUFHeader *hdr,
                                      const MoEConfig *mc, int nl) {
    w->q35.q2_0_group = q35_tensor_q2_0_group(hdr, gguf_find_tensor(hdr, "token_embd.weight"));
    if (!w->q35.q2_0_group) {
        TN_LOG_ERR("gguf_loader",
                   "[gguf_loader] qwen35: 'token_embd.weight' must be Q2_0 (group-128 or -64)\n");
        return TN_ERR_INVALID_WEIGHTS;
    }
    for (int l = 0; l < nl; l++) {
        if (q35_layer_is_full_attn(mc, l)) continue;
        char nm[64];
        snprintf(nm, sizeof(nm), "blk.%d.ssm_alpha.weight", l);
        const GGUFTensor *a = gguf_find_tensor(hdr, nm);
        w->q35.ssm_ab_f32   = a && a->type == GGUF_TYPE_F32;
        break;
    }
    return TN_OK;
}

/* Every Q2_0 projection of a model shares one packing: record its WEIGHT_TYPE_* per layer. */
static void q35_set_weight_types(TransformerWeights *w, int nl) {
    WeightsAttn *wa   = &w->attn;
    const int q2_type = q35_q2_0_weight_type(w->q35.q2_0_group);
    for (int l = 0; l < nl; l++) {
        wa->wq_type[l] = wa->wk_type[l] = wa->wv_type[l] = wa->wo_type[l] = q2_type;
        w->ffn.w1_type[l] = w->ffn.w2_type[l] = w->ffn.w3_type[l] = q2_type;
    }
}

TernaryError weights_from_gguf_qwen35(TransformerWeights *w, const Config *cfg,
                                      const GGUFHeader *hdr, const MoEConfig *mc,
                                      GGUFWeightStore *store) {
    WeightsAttn *wa = &w->attn;

    int dim       = cfg->dim;
    int nl        = cfg->n_layers;
    int head_dim  = mc->attn_head_dim; /* NOT dim/n_heads for this arch */
    int key_dim   = mc->ssm_group_count * mc->ssm_state_size;
    int value_dim = mc->ssm_inner_size;
    int conv_dim  = key_dim * 2 + value_dim;
    int n_v_heads = mc->ssm_time_step_rank;
    char name_buf[128];

    TernaryError probe_err = q35_probe_formats(w, hdr, mc, nl);
    if (probe_err != TN_OK) return probe_err;

    for (int l = 0; l < nl; l++) {
        Q35_LOAD_NORM(wa->norm, "attn_norm.weight", dim);
        Q35_LOAD_NORM(w->ffn.norm, "post_attention_norm.weight", dim);

        /* Dense SwiGLU FFN — shared by both layer types, same as generic path */
        Q35_LOAD_Q2_0(w->ffn.w1, "ffn_gate.weight");
        Q35_LOAD_Q2_0(w->ffn.w3, "ffn_up.weight");
        Q35_LOAD_Q2_0(w->ffn.w2, "ffn_down.weight");
        w->ffn.s1[l] = w->ffn.s2[l] = w->ffn.s3[l] = 1.0f;

        if (q35_layer_is_full_attn(mc, l)) {
            /* Full attention: GQA + QK-norm + partial rotary + gated output.
             * wq holds the combined [Q | gate] projection (width 2*n_head*head_dim). */
            Q35_LOAD_Q2_0(wa->wq, "attn_q.weight");
            Q35_LOAD_Q2_0(wa->wk, "attn_k.weight");
            Q35_LOAD_Q2_0(wa->wv, "attn_v.weight");
            Q35_LOAD_Q2_0(wa->wo, "attn_output.weight");
            Q35_LOAD_NORM(w->q35.attn_q_norm, "attn_q_norm.weight", head_dim);
            Q35_LOAD_NORM(w->q35.attn_k_norm, "attn_k_norm.weight", head_dim);
            wa->sq[l] = wa->sk[l] = wa->sv[l] = wa->so[l] = 1.0f;
        } else {
            /* Linear attention (Gated DeltaNet) */
            Q35_LOAD_Q2_0(w->q35.ssm_qkv, "attn_qkv.weight");
            Q35_LOAD_Q2_0(w->q35.ssm_gate, "attn_gate.weight");
            Q35_LOAD_NORM(w->q35.ssm_conv1d, "ssm_conv1d.weight",
                          (size_t)mc->ssm_conv_kernel * conv_dim);
            Q35_LOAD_NORM(w->q35.ssm_dt_bias, "ssm_dt.bias", n_v_heads);
            Q35_LOAD_NORM(w->q35.ssm_a, "ssm_a", n_v_heads);
            Q35_LOAD_AB(w->q35.ssm_alpha, "ssm_alpha.weight");
            Q35_LOAD_AB(w->q35.ssm_beta, "ssm_beta.weight");
            Q35_LOAD_NORM(w->q35.ssm_norm, "ssm_norm.weight", mc->ssm_state_size);
            Q35_LOAD_Q2_0(w->q35.ssm_out, "ssm_out.weight");
        }
    }

    w->rms_final_weight = gguf_ld_norm_to_f32(hdr, "output_norm.weight", (size_t)dim, store);
    if (!w->rms_final_weight) return TN_ERR_INVALID_WEIGHTS;

    /* Token embedding: always kept as zero-copy raw Q2_0 — embedding lookup
     * only ever touches one row per token, so there's no bandwidth reason to
     * materialize the whole table regardless of classifier format. */
    {
        const GGUFTensor *temb = gguf_find_tensor(hdr, "token_embd.weight");
        w->q35.token_embd_raw = temb->data;

        /* A missing output.weight means a tied head (standard GGUF semantics): reuse token_embd. */
        const GGUFTensor *tout = gguf_find_tensor(hdr, "output.weight");
        if (!tout) tout = temb;
        if (q35_tensor_q2_0_group(hdr, tout) != w->q35.q2_0_group) {
            TN_LOG_ERR("gguf_loader",
                       "[gguf_loader] qwen35: 'output.weight' must be Q2_0 group-%d\n",
                       w->q35.q2_0_group);
            return TN_ERR_INVALID_WEIGHTS;
        }
        w->q35.output_raw    = tout->data;
        w->q35.is_q2_0_model = true;

        /* LM head: kept as zero-copy raw Q2_0 by default (materializing a
         * dense copy of the 248320x5120 vocab would cost ~2.5 GB for BF16,
         * ~1.3 GB for INT8, ~0.6 GB for INT4). Only pay that cost when the
         * user explicitly asked for a specific --classifier format —
         * forward.c's dispatch then uses the materialized copy instead of
         * always falling back to raw Q2_0 regardless of the flag (the bug
         * this replaces — see docs/ai/mistakes.md). */
        const TnHardwareProfile *hw_cls = tn_hardware_profile_get();
        if (hw_cls && hw_cls->classifier_explicit) {
            size_t vocab     = (size_t)cfg->vocab_size;
            size_t d         = (size_t)dim;
            float *tmp_f32   = (float *)malloc(vocab * d * sizeof(float));
            tn_u16 *bf16_buf = (tn_u16 *)malloc(vocab * d * sizeof(tn_u16));
            if (tmp_f32 && bf16_buf) {
                gguf_dequant_q2_0_g(tmp_f32, tout->data, vocab * d, w->q35.q2_0_group);
                for (size_t i = 0; i < vocab * d; i++) {
                    bf16_buf[i] = gguf_ld_f32_to_bf16_round(tmp_f32[i]);
                }
                if (gguf_ld_store_add(store, bf16_buf) == 0) {
                    w->cls.w = bf16_buf;
                    weights_build_classifier_quant(w, cfg);
                } else {
                    free(bf16_buf);
                    bf16_buf = NULL;
                }
            } else {
                free(bf16_buf);
            }
            free(tmp_f32);
        }
    }

    w->layers_are_ternary = false;
    w->cls.is_ternary     = false;
    w->cls.scale          = 1.0f;
    /* Uniform Q2_0 for every layer/projection — unlike Q4_K_M, this
     * architecture's quantizer applies one type to all tensors, all layers.
     * (attention routes to qwen35_attention_forward and never reads these;
     * ffn_forward's dense SwiGLU path does, for the shared-FFN portion.) */
    q35_set_weight_types(w, nl);

    TernaryError prism_err = q35_load_prism(w, hdr, mc, nl, store);
    if (prism_err != TN_OK) return prism_err;

    TN_OUT_INF("gguf_q35",
               "[GGUF-Q35] Weights loaded (%d layers, full_attention_interval=%d, "
               "%d Q2_0 quantized)\n",
               nl, mc->full_attention_interval, nl);
    return TN_OK;
}

#undef Q35_LOAD_Q2_0
#undef Q35_LOAD_AB
#undef Q35_LOAD_NORM
