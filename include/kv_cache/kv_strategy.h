#ifndef TN_KV_STRATEGY_H
#define TN_KV_STRATEGY_H

#include "core/config.h"
#include "core/moe_config.h"
#include "core/platform.h"
#include "memory/free_ram.h" /* tn_get_free_ram() (callers of this header expect it) */

/**
 * What bounded the context length. The context is the model's own length unless the KV budget
 * (a share of free RAM, or of free disk with --kv-offload) holds fewer positions, or the user asked
 * for less with --ctx-size.
 */
typedef enum {
    KV_LIMIT_MODEL,  /* the model's native context fits the budget */
    KV_LIMIT_BUDGET, /* the budget holds fewer positions than were wanted */
    KV_LIMIT_REQUEST /* --ctx-size asked for fewer positions than the budget holds */
} KVLimit;

/**
 * Result of the context sizing: the context length, what bounded it and how many positions the
 * budget holds, so the startup line is built from the same numbers the allocation uses.
 */
typedef struct {
    KVLimit limit;
    int max_seq_len;   /* Effective max sequence length */
    tn_i64 budget_ctx; /* positions the KV budget holds (0 when per-token cost is unknown) */
} KVStrategyResult;

/**
 * Size the context from the model and the memory available (issue #121):
 *   max_seq_len = min(model seq_len, --ctx-size if given, positions the KV budget holds)
 * where the budget is --kv-ram-fraction (default 0.60) of free_ram (free disk with --kv-offload)
 * and a position costs n_layers * n_kv_heads * head_dim * 2 values at the --kv-type. The result
 * never goes below 512 (or the model's own length if that is shorter). There is no fixed window.
 *
 * @param cfg       Model configuration
 * @param free_ram  Available system RAM in bytes (after the weights are loaded)
 * @param mc        Optional MoE/hybrid config (NULL for dense models). When
 *                  mc->attn_head_dim > 0 (qwen35 hybrid or qwen3moe — see moe_config.h), the cost
 *                  uses that instead of config_head_dim(cfg) (== dim/n_heads): the real per-head KV
 *                  dimension of those models is independent of dim/n_heads (GitHub issue #32).
 *                  MLA is a smaller low-rank latent, intentionally not covered: the naive formula
 *                  over-estimates its cost, which is conservative rather than unsafe.
 * @return          The context length and what bounded it
 */
/* Same as select_kv_strategy_ex() with the automatic defaults (no user overrides). */
KVStrategyResult select_kv_strategy(const Config *cfg, tn_i64 free_ram, const MoEConfig *mc);

/**
 * User overrides for context sizing (CLI --ctx-size / --kv-ram-fraction).
 * Zero-initialised fields mean "automatic", so `KVStrategyOptions o = {0}`
 * reproduces select_kv_strategy() exactly.
 */
typedef struct {
    int ctx_size;            /* > 0: requested context (capped at the model's seq_len
                         and by the RAM budget); 0 = tier default */
    float ram_fraction;      /* (0, 0.95]: share of free RAM the F32 KV cache may use;
                         0 = default 0.60 */
    int kv_type;             /* KVCacheType (kv_quant_ops.h): 0 = F32 (default), 1 = I8, 2 = I4 */
    const char *offload_dir; /* Phase 31 --kv-offload: non-NULL puts the generic KV
                              cache in a disk-backed mapping there; the safety
                              cap then budgets free disk space, not free RAM */
} KVStrategyOptions;

#define KV_DEFAULT_RAM_FRACTION 0.60f

/* The KV storage type and offload directory of `opt`; NULL means F32 in RAM. */
static inline int kv_options_type(const KVStrategyOptions *opt) {
    return opt ? opt->kv_type : 0;
}
static inline const char *kv_options_offload_dir(const KVStrategyOptions *opt) {
    return opt ? opt->offload_dir : NULL;
}

/* Bytes one context position costs in the KV cache (all layers, K + V) at the --kv-type of `opt`
 * (NULL = automatic defaults, as in every function below). */
tn_i64 kv_strategy_bytes_per_token(const Config *cfg, const MoEConfig *mc,
                                   const KVStrategyOptions *opt);

/* Phase 23 (2026-10-22): how many positions the KV budget (--kv-ram-fraction
 * of free_ram, or of free disk with --kv-offload) holds in total — the pool
 * that parallel-serving slots share. 0 when unknown. */
tn_i64 kv_strategy_budget_tokens(const Config *cfg, const MoEConfig *mc, tn_i64 free_ram,
                                 const KVStrategyOptions *opt);

KVStrategyResult select_kv_strategy_ex(const Config *cfg, tn_i64 free_ram, const MoEConfig *mc,
                                       const KVStrategyOptions *opt);

/* One startup line built from the sizing result and the options the allocation uses: the storage
 * type, where it lives, the context length, what bounded it and how many positions the budget
 * holds. Also warns when --ctx-size asked for more than the budget holds. */
void kv_strategy_print(const KVStrategyResult *r, int max_seq_len, const KVStrategyOptions *opt);

/* Human-readable reason for a limit ("the model's full context", ...). */
const char *kv_limit_name(KVLimit limit);

#endif /* TN_KV_STRATEGY_H */
