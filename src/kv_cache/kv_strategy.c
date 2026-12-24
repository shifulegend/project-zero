#include "kv_cache/kv_strategy.h"

#include <stdio.h>
#include <string.h>

#include "core/config.h"
#include "core/log.h"
#include "core/platform.h"
#include "kv_cache/kv_quant_ops.h"
#include "memory/file_backed.h"

#if TN_POSIX
#include <unistd.h>
#endif

#if TN_WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

/* Bytes one position costs across all layers and KV heads (K + V).
 * Per head_dim row: F32 = 4/element; quantized (--kv-type i8|i4) = data
 * bytes + F32 scales (kvq_row_layout; i4 falls back to i8). */
static tn_i64 kv_bytes_per_token(const Config *cfg, const MoEConfig *mc, int kv_type) {
    int head_dim     = (mc && mc->attn_head_dim > 0) ? mc->attn_head_dim : config_head_dim(cfg);
    tn_i64 row_bytes = (tn_i64)head_dim * (tn_i64)sizeof(float);
    if (kv_type != KV_TYPE_F32) {
        int rb = 0, rs = 0;
        if (kvq_row_layout((KVCacheType)kv_type, head_dim, &rb, &rs) != 0)
            kvq_row_layout(KV_TYPE_I8, head_dim, &rb, &rs);
        row_bytes = (tn_i64)rb + (tn_i64)rs * (tn_i64)sizeof(float);
    }
    return (tn_i64)cfg->n_layers * (tn_i64)(cfg->n_kv_heads > 0 ? cfg->n_kv_heads : cfg->n_heads) *
           row_bytes * 2;
}

tn_i64 kv_strategy_bytes_per_token(const Config *cfg, const MoEConfig *mc,
                                   const KVStrategyOptions *opt) {
    return cfg ? kv_bytes_per_token(cfg, mc, opt ? opt->kv_type : 0) : 0;
}

/* Bytes the KV cache may use: --kv-ram-fraction (default 0.60, at most 0.95) of free RAM, or
 * of free disk space with --kv-offload (an unknown disk keeps RAM). */
static tn_i64 kv_budget_bytes(tn_i64 free_ram, const KVStrategyOptions *opt) {
    float frac = opt && opt->ram_fraction > 0.0f ? opt->ram_fraction : KV_DEFAULT_RAM_FRACTION;
    if (frac > 0.95f) frac = 0.95f;
    tn_i64 base = free_ram;
    if (opt && opt->offload_dir) {
        tn_i64 disk = file_backed_free_space(opt->offload_dir);
        if (disk > 0) base = disk;
    }
    return (tn_i64)((double)base * (double)frac);
}

tn_i64 kv_strategy_budget_tokens(const Config *cfg, const MoEConfig *mc, tn_i64 free_ram,
                                 const KVStrategyOptions *opt) {
    tn_i64 per_token = kv_strategy_bytes_per_token(cfg, mc, opt);
    if (per_token <= 0 || free_ram <= 0) return 0;
    return kv_budget_bytes(free_ram, opt) / per_token;
}

KVStrategyResult select_kv_strategy(const Config *cfg, tn_i64 free_ram, const MoEConfig *mc) {
    return select_kv_strategy_ex(cfg, free_ram, mc, NULL);
}

const char *kv_limit_name(KVLimit limit) {
    switch (limit) {
        case KV_LIMIT_MODEL:
            return "the model's full context";
        case KV_LIMIT_BUDGET:
            return "limited by the budget";
        case KV_LIMIT_REQUEST:
            return "--ctx-size";
        default:
            return "unknown";
    }
}

static float kv_fraction(const KVStrategyOptions *opt) {
    float frac = opt->ram_fraction > 0.0f ? opt->ram_fraction : KV_DEFAULT_RAM_FRACTION;
    return frac > 0.95f ? 0.95f : frac; /* the cap kv_budget_bytes applies */
}

void kv_strategy_print(const KVStrategyResult *r, int max_seq_len, const KVStrategyOptions *opt) {
    KVStrategyOptions none = {0, 0.0f, 0, NULL};
    if (!opt) opt = &none;
    const char *dir = opt->offload_dir;
    tn_log_out(TN_LOG_INFO, "kv_strategy",
               "KV cache: %s%s%s, max context: %d tokens (%s; %s budget %.0f%% holds %lld "
               "tokens)\n",
               kv_type_name((KVCacheType)opt->kv_type), dir ? " on disk in " : "", dir ? dir : "",
               max_seq_len, r ? kv_limit_name(r->limit) : "n/a", dir ? "disk" : "RAM",
               kv_fraction(opt) * 100.0f, r ? (long long)r->budget_ctx : 0LL);
    if (r && opt->ctx_size > max_seq_len && r->limit == KV_LIMIT_BUDGET)
        TN_LOG_WRN("kv_strategy",
                   "--ctx-size %d does not fit the KV budget; using %d tokens (raise "
                   "--kv-ram-fraction, use --kv-offload or a smaller --kv-type)\n",
                   opt->ctx_size, max_seq_len);
}

KVStrategyResult select_kv_strategy_ex(const Config *cfg, tn_i64 free_ram, const MoEConfig *mc,
                                       const KVStrategyOptions *opt) {
    int want      = cfg->seq_len;
    KVLimit limit = KV_LIMIT_MODEL;
    if (opt && opt->ctx_size > 0 && opt->ctx_size < want) {
        want  = opt->ctx_size;
        limit = KV_LIMIT_REQUEST;
    }
    tn_i64 per_token = kv_bytes_per_token(cfg, mc, opt ? opt->kv_type : KV_TYPE_F32);
    KVStrategyResult r;
    r.limit       = limit;
    r.max_seq_len = want;
    r.budget_ctx  = kv_strategy_budget_tokens(cfg, mc, free_ram, opt);
    if (per_token <= 0) return r;
    tn_i64 fit = r.budget_ctx < 512 ? 512 : r.budget_ctx; /* never below 512 */
    if (want > fit) {
        r.max_seq_len = (int)fit;
        r.limit       = KV_LIMIT_BUDGET;
    }
    return r;
}
