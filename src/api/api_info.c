#include "api/api_info.h"

#include <stdio.h>
#include <string.h>

#include "api/chat_compile.h"
#include "api/chat_request.h"
#include "api/config_endpoint.h"
#include "api/model_endpoint.h"
#include "brand/block_font.h"
#include "distributed/dist_plan.h"
#include "json/json_write.h"
#include "kv_cache/kv_quant_ops.h"
#include "math/rope.h"
#include "reasoning/best_of.h"
#include "runtime/hardware_profile.h"
#include "sampling/watermark_text.h"
#include "threading/cache_probe.h"
#include "transformer/attn_tiled.h"

int api_max_tokens_limit(const ApiContext *ctx) {
    int ctx_len = (ctx && ctx->cfg) ? ctx->cfg->seq_len : 0;
    int lim     = ctx ? ctx->server_config.limits.max_tokens_limit : 0;
    if (lim > 0 && (ctx_len <= 0 || lim < ctx_len)) return lim;
    return ctx_len > 0 ? ctx_len : 4096;
}

const char *api_model_id(const ApiContext *ctx) {
    const char *id = ctx ? ctx->server_config.model_id : NULL;
    return (id && id[0]) ? id : "local-model";
}

int api_vision_enabled(const ApiContext *ctx) {
    return ctx && ctx->server_config.vision.vision_path && ctx->server_config.vision.proj_path;
}

/* Context length, vocabulary and the transformer's shape. */
static void model_meta_dims(JsonBuf *jb, const Config *c) {
    jb_raw(jb, ",");
    jb_key(jb, "context_length");
    jb_int(jb, c->seq_len);
    jb_raw(jb, ",");
    jb_key(jb, "vocab_size");
    jb_int(jb, c->vocab_size);
    jb_raw(jb, ",");
    jb_key(jb, "n_layers");
    jb_int(jb, c->n_layers);
    jb_raw(jb, ",");
    jb_key(jb, "dim");
    jb_int(jb, c->dim);
    jb_raw(jb, ",");
    jb_key(jb, "n_heads");
    jb_int(jb, c->n_heads);
    jb_raw(jb, ",");
    jb_key(jb, "n_kv_heads");
    jb_int(jb, c->n_kv_heads);
}

static void model_meta_moe(JsonBuf *jb, const MoEConfig *mc) {
    jb_raw(jb, ",");
    jb_key(jb, "moe");
    jb_bool(jb, mc->is_moe);
    jb_raw(jb, ",");
    jb_key(jb, "mla");
    jb_bool(jb, mc->mla.enabled);
}

/* Whether the model embeds a chat template, and the prompt format requests will use. */
static void model_meta_chat(JsonBuf *jb, const ApiContext *ctx) {
    jb_raw(jb, ",");
    jb_key(jb, "chat_template");
    jb_bool(jb, ctx && ctx->tok && ctx->tok->chat_template != NULL);
    jb_raw(jb, ",");
    jb_key(jb, "chat_format");
    if (ctx && ctx->tok && ctx->tok->chat_template)
        jb_str(jb, "embedded");
    else if (ctx && ctx->server_config.chat.chat_format >= 0)
        jb_str(jb, chat_template_name((ChatTemplateType)ctx->server_config.chat.chat_format));
    else
        jb_str(jb, chat_template_name(chat_template_detect_vocab(ctx ? ctx->tok : NULL)));
}

void api_model_meta(JsonBuf *jb, const ApiContext *ctx) {
    jb_key(jb, "id");
    jb_str(jb, api_model_id(ctx));
    jb_raw(jb, ",");
    jb_key(jb, "object");
    jb_str(jb, "model");
    jb_raw(jb, ",");
    jb_key(jb, "owned_by");
    jb_str(jb, "project-zero");
    jb_raw(jb, ",");
    jb_key(jb, "vision");
    jb_bool(jb, api_vision_enabled(ctx));
    if (ctx && ctx->cfg) model_meta_dims(jb, ctx->cfg);
    if (ctx && ctx->moe_cfg) model_meta_moe(jb, ctx->moe_cfg);
    model_meta_chat(jb, ctx);
    jb_raw(jb, ",");
    jb_key(jb, "recurrent");
    jb_bool(jb, ctx && moe_is_recurrent(ctx->moe_cfg));
}

char *api_models_json(const ApiContext *ctx) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"object\":\"list\",\"data\":[");
    if (!api_model_pending(ctx)) {
        jb_raw(&jb, "{");
        api_model_meta(&jb, ctx);
        jb_raw(&jb, "}");
    }
    jb_raw(&jb, "]}");
    return jb_finish(&jb);
}

/* Snapshots copy F32 KV rows: unavailable for SSM/MLA/hybrid models and with --kv-type i8 (the
 * live prefix cache still applies). */
static int prompt_cache_supported(const ApiContext *ctx) {
    if (ctx && ctx->moe_cfg && !prompt_store_supported(ctx->moe_cfg)) return 0;
    return !(ctx && ctx->run_state && ctx->run_state->kvs.type != KV_TYPE_F32);
}

static size_t prompt_cache_budget(const ApiContext *ctx) {
    if (!ctx || ctx->server_config.cache.prompt_cache_mb <= 0) return 0;
    return (size_t)ctx->server_config.cache.prompt_cache_mb * 1024u * 1024u;
}

char *api_prompt_cache_json(const ApiContext *ctx) {
    const PromptStore *ps = ctx ? &ctx->prompt_store : NULL;
    int supported         = prompt_cache_supported(ctx);
    size_t budget         = prompt_cache_budget(ctx);
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{");
    jb_key(&jb, "enabled");
    jb_bool(&jb, budget > 0 && supported);
    jb_raw(&jb, ",");
    jb_key(&jb, "supported");
    jb_bool(&jb, supported);
    jb_raw(&jb, ",");
    jb_key(&jb, "entries");
    jb_int(&jb, ps ? ps->n : 0);
    jb_raw(&jb, ",");
    jb_key(&jb, "bytes_used");
    jb_int(&jb, ps ? (long long)ps->bytes_used : 0);
    jb_raw(&jb, ",");
    jb_key(&jb, "budget_bytes");
    jb_int(&jb, (long long)budget);
    jb_raw(&jb, ",");
    jb_key(&jb, "hits");
    jb_int(&jb, ps ? (long long)ps->hits : 0);
    jb_raw(&jb, ",");
    jb_key(&jb, "misses");
    jb_int(&jb, ps ? (long long)ps->misses : 0);
    jb_raw(&jb, ",");
    jb_key(&jb, "evictions");
    jb_int(&jb, ps ? (long long)ps->evictions : 0);
    jb_raw(&jb, ",");
    jb_key(&jb, "live_tokens");
    jb_int(&jb, ctx ? ctx->prefix_cache.n : 0);
    jb_raw(&jb, "}");
    return jb_finish(&jb);
}
