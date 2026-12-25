/*
 * src/api/config_runtime_json.c
 *
 * The "runtime" member of GET /v1/config: read-only startup facts (SIMD backend, threads,
 * activation numerics, KV layout, attention kernel, distributed plan, detected caches). Split out
 * of api_config_json.c to keep that file under the size limit; the output is unchanged.
 */

#include <stdio.h>

#include "api/api_info.h"
#include "distributed/dist_plan.h"
#include "json/json_write.h"
#include "kv_cache/kv_quant_ops.h"
#include "math/rope.h"
#include "math/simd_dispatch.h"
#include "runtime/hardware_profile.h"
#include "threading/cache_probe.h"
#include "transformer/attn_tiled.h"

/* The classifier's name; NULL while a model is being loaded (it may still change). */
static const char *classifier_label(const TnHardwareProfile *hp, int loading) {
    if (loading) return NULL;
    if (hp && hp->classifier_fmt == TN_CLS_INT4) return "int4";
    return hp && hp->classifier_fmt == TN_CLS_INT8 ? "int8" : "bf16";
}

/* Activation numerics and the quality bar a fast setting must clear (eval/selfcheck.h). */
static void runtime_act_quant(JsonBuf *jb, const ApiContext *ctx) {
    /* A model being loaded (api/model_slot.h) may still change both: not read until it is in. */
    int loading                 = ctx && atomic_load(&ctx->catalog.slot.phase) == API_MODEL_LOADING;
    const TnHardwareProfile *hp = tn_hardware_profile_get();
    jb_raw(jb, ",");
    jb_key(jb, "act_quant");
    jb_raw(jb, "{");
    jb_key(jb, "requested");
    jb_str(jb, tn_act_quant_name(ctx ? (TnActQuant)ctx->server_config.numerics.act_quant
                                     : TN_ACT_AUTO));
    jb_raw(jb, ",");
    jb_key(jb, "effective");
    jb_str(jb, loading ? NULL : tn_act_quant_effective());
    jb_raw(jb, "}");
    jb_raw(jb, ",");
    jb_key(jb, "classifier");
    jb_str(jb, classifier_label(hp, loading));
    jb_raw(jb, ",");
    jb_key(jb, "quality_tolerance");
    jb_num(jb, ctx ? ctx->server_config.numerics.quality_tolerance : 1.0);
    jb_raw(jb, ",");
    jb_key(jb, "self_check_tokens");
    jb_int(jb, ctx ? ctx->server_config.numerics.self_check_tokens : 96);
}

/* The layer plan of a --remote-layers coordinator (an empty array otherwise). */
static void runtime_distributed(JsonBuf *jb, const ApiContext *ctx) {
    jb_key(jb, "distributed");
    jb_raw(jb, "[");
    DistPlan *dp = ctx && ctx->run_state ? ctx->run_state->dist : NULL;
    for (int i = 0; dp && i < dp->n; i++) {
        if (i) jb_raw(jb, ",");
        jb_raw(jb, "{");
        jb_key(jb, "host");
        jb_str(jb, dp->nodes[i].host);
        jb_raw(jb, ",");
        jb_key(jb, "port");
        jb_int(jb, dp->nodes[i].port);
        jb_raw(jb, ",");
        jb_key(jb, "layers");
        char lr[32];
        snprintf(lr, sizeof(lr), "%d-%d", dp->nodes[i].start, dp->nodes[i].end);
        jb_str(jb, lr);
        jb_raw(jb, "}");
    }
    jb_raw(jb, "]");
}

/* The detected cache sizes and where they came from. */
static void runtime_cache(JsonBuf *jb, const CacheInfo *ci) {
    jb_key(jb, "l1d_bytes");
    jb_int(jb, ci->l1d_bytes);
    jb_raw(jb, ",");
    jb_key(jb, "l2_bytes");
    jb_int(jb, ci->l2_bytes);
    jb_raw(jb, ",");
    jb_key(jb, "l3_bytes");
    jb_int(jb, ci->l3_bytes);
    jb_raw(jb, ",");
    jb_key(jb, "source");
    jb_str(jb, tn_cache_source_name(ci->source));
}

static AttnConfig runtime_attn(const ApiContext *ctx) {
    AttnConfig attn;
    attn_config_default(&attn);
    return ctx && ctx->run_state ? ctx->run_state->attn : attn;
}

static const char *kv_type_label(const ApiContext *ctx) {
    if (!(ctx && ctx->run_state)) return "f32";
    if (ctx->run_state->kvs.type == KV_TYPE_I8) return "i8";
    return ctx->run_state->kvs.type == KV_TYPE_I4 ? "i4" : "f32";
}

/* `,"key":value` for an integer member that follows another one. */
static void next_int(JsonBuf *jb, const char *key, long long v) {
    jb_raw(jb, ",");
    jb_key(jb, key);
    jb_int(jb, v);
}

/* The attention kernel, its tile and the context length from which heads run in parallel. */
static void runtime_attention(JsonBuf *jb, const ApiContext *ctx) {
    AttnConfig a = runtime_attn(ctx);
    jb_key(jb, "attention_kernel");
    jb_str(jb, attn_kernel_name(a.kernel));
    jb_raw(jb, ",");
    jb_key(jb, "rope_layout");
    jb_str(jb, rope_layout_name(ctx && ctx->cfg ? ctx->cfg->rope_layout : 0));
    next_int(jb, "attention_tile", a.tile);
    next_int(jb, "attention_parallel_min_ctx", a.parallel_min_ctx);
}

/* Read-only runtime facts (startup flags, not per-request settings). */
void api_config_runtime(JsonBuf *jb, const ApiContext *ctx) {
    jb_key(jb, "runtime");
    jb_raw(jb, "{");
    jb_key(jb, "simd");
    jb_str(jb, tn_simd_backend_name());
    jb_raw(jb, ",");
    jb_key(jb, "threads");
    jb_int(jb, ctx && ctx->tp ? ctx->tp->num_threads : 1);
    runtime_act_quant(jb, ctx);
    jb_raw(jb, ",");
    jb_key(jb, "kv_type");
    jb_str(jb, kv_type_label(ctx));
    /* Phase 31: whether the KV cache is disk-backed (the path stays server-side). */
    jb_raw(jb, ",");
    jb_key(jb, "kv_offload");
    jb_raw(jb, ctx && ctx->run_state && ctx->run_state->kvs.offload_base ? "true" : "false");
    jb_raw(jb, ",");
    runtime_attention(jb, ctx);
    jb_raw(jb, ",");
    runtime_distributed(jb, ctx);
    jb_raw(jb, ",");
    jb_key(jb, "cache");
    jb_raw(jb, "{");
    runtime_cache(jb, tn_cache_info());
    jb_raw(jb, "}},");
}
