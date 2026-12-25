#ifndef TN_API_MODEL_SLOT_H
#define TN_API_MODEL_SLOT_H

/*
 * api/model_slot — a server started without --model (issue #153) and the model it loads later.
 * The phase goes one way, none -> loading -> ready: a loaded model is never swapped, so nothing
 * that a request reads changes after ready. The load runs on its own thread; only publishing its
 * result into the ApiContext takes `lock`, which the routes that read model fields hold while the
 * server is not ready yet (api/http_connection.c). A zeroed slot is "ready": a context built
 * with a model needs none of this.
 */

#include <stdatomic.h>
#include <stddef.h>

#include "platform/tn_thread.h"

#define API_MODEL_NAME_MAX 256
#define API_MODEL_ERROR_MAX 256

typedef enum { API_MODEL_READY = 0, API_MODEL_NONE, API_MODEL_LOADING } ApiModelPhase;

/* What the host process provides: load the downloaded file of repo ("owner/name") and quant, and
 * publish it with api_model_publish_begin / _end. 0 on success, else -1 with a sentence in err. */
typedef int (*ApiModelLoadFn)(void *data, const char *repo, const char *quant, char *err,
                              size_t errn);

typedef struct {
    atomic_int phase;    /* ApiModelPhase */
    ApiModelLoadFn load; /* NULL: the server was started with --model */
    void *data;
    void (*on_ready)(void *ctx); /* the server's part of publishing (ApiContext *) */
    tn_mutex_t lock;
    tn_thread_t thread;
    int thread_live; /* a load thread that has not been joined (under lock) */
    /* the request being loaded (under lock; `name` never changes once ready) */
    char name[API_MODEL_NAME_MAX]; /* "id:QUANT" */
    char repo[API_MODEL_NAME_MAX];
    char quant[48];
    char error[API_MODEL_ERROR_MAX]; /* why the last load failed, "" = none */
} ApiModelSlot;

#endif /* TN_API_MODEL_SLOT_H */
