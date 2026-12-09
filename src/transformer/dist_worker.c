/*
 * src/transformer/dist_worker.c
 *
 * The worker side of --remote-layers: serves FORWARD requests for a range of layers. It runs the
 * transformer layers, so it lives in the transformer module (the coordinator side, dist_plan.c,
 * does not need the transformer). Split out of distributed/dist_plan.c; the code is unchanged.
 */

#include "transformer/dist_worker.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/log.h"
#include "distributed/dist_plan.h"
#include "distributed/tensor_rpc.h"
#include "kv_cache/sliding_window.h"
#include "transformer/forward.h"

/* Everything a connection needs to answer: the layer range served and the model it runs. */
typedef struct {
    int start, end;
    const Config *cfg;
    const TransformerWeights *w;
    RunState *s;
    const MoEConfig *mc;
    ThreadPool *tp;
    float *x; /* receive buffer: dim activations + the pinned sliding-window prefix */
    int sw_pinned;
} WorkerCtx;

/* RPC_INFO: the model shape and the layers this worker holds. Returns 0 when the send fails. */
static int worker_send_info(const WorkerCtx *k, int c) {
    RpcInfo info = {k->cfg->n_layers,
                    k->cfg->dim,
                    k->cfg->vocab_size,
                    k->start,
                    k->end,
                    k->mc && k->mc->is_ssm ? 1 : 0,
                    0,
                    0};
    return rpc_send(c, RPC_INFO, 0, &info, sizeof(info) / 4) == TN_OK;
}

/* RPC_FORWARD: run the served layers on the received activations at position h->arg. Returns 0
 * when the connection should be dropped. */
static int worker_forward(WorkerCtx *k, int c, const RpcHeader *h) {
    const Config *cfg = k->cfg;
    if (h->count != (uint32_t)cfg->dim + 1 || h->arg < 0 || h->arg >= cfg->seq_len) {
        rpc_send(c, RPC_ERROR, TN_ERR_DIMENSION_MISMATCH, NULL, 0);
        return 1;
    }
    int pinned = (int)k->x[cfg->dim];
    if (h->arg == 0 || pinned != k->sw_pinned) {
        sw_init(&k->s->sw, k->s->max_seq_len, pinned);
        k->sw_pinned = pinned;
    }
    memcpy(k->s->x, k->x, (size_t)cfg->dim * sizeof(float));
    for (int l = k->start; l < k->end; l++)
        transformer_layer_forward(k->s, k->w, cfg, k->mc, l, h->arg, k->tp);
    return rpc_send(c, RPC_FORWARD, h->arg, k->s->x, (uint32_t)cfg->dim) == TN_OK;
}

/* One request. Returns 0 when the connection should end (BYE, an unknown type, a failed send). */
static int worker_handle(WorkerCtx *k, int c, const RpcHeader *h) {
    if (h->type == RPC_INFO) return worker_send_info(k, c);
    if (h->type == RPC_FORWARD) return worker_forward(k, c, h);
    return 0;
}

/* Requests of one connection until it ends (or a receive fails). */
static void worker_serve_connection(WorkerCtx *k, int c) {
    RpcHeader h;
    while (rpc_recv(c, &h, k->x, (uint32_t)k->cfg->dim + 1) == TN_OK)
        if (!worker_handle(k, c, &h)) return;
}

TernaryError dist_worker_serve(int port, int loopback_only, int start, int end, const Config *cfg,
                               const TransformerWeights *w, RunState *s, const MoEConfig *mc,
                               ThreadPool *tp) {
    int srv;
    TernaryError e = rpc_listen(port, loopback_only, &srv);
    if (e != TN_OK) {
        TN_LOG_ERR("dist_worker", "[dist-worker] cannot listen on port %d: %s\n", port,
                   tn_error_str(e));
        return e;
    }
    TN_OUT_INF("dist_worker", "[dist-worker] serving layers %d-%d on %s:%d\n", start, end,
               loopback_only ? "127.0.0.1" : "0.0.0.0", port);
    fflush(stdout);
    float *x = (float *)malloc(((size_t)cfg->dim + 1) * sizeof(float));
    if (!x) {
        rpc_close(srv);
        return TN_ERR_OOM;
    }
    WorkerCtx k = {start, end, cfg, w, s, mc, tp, x, -1};
    for (;;) {
        int c;
        if (rpc_accept(srv, &c) != TN_OK) continue;
        worker_serve_connection(&k, c);
        rpc_close(c);
    }
}
