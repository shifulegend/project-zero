#ifndef TN_CLI_SESSION_H
#define TN_CLI_SESSION_H

/* One command-line run of the engine, split into phases (src/cli/session_*.c). main() creates a
 * PzSession, runs the phases in order and releases it; every phase reads and fills this struct
 * instead of sharing locals. The struct is zeroed at creation, which is what lets
 * session_release() free whatever stage was reached. */

#include <stdbool.h>

#include "cli/args.h"
#include "core/config.h"
#include "core/gguf_reader.h"
#include "core/lora.h"
#include "core/moe_config.h"
#include "core/mtp.h"
#include "core/weights.h"
#include "distributed/dist_plan.h"
#include "memory/mapped_file.h"
#include "rag/rag_context.h"
#include "reasoning/prm.h"
#include "runtime/gguf_loader.h"
#include "runtime/run_state.h"
#include "speculative/draft_model.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer.h"
#include "update/update_check.h"

/* Version is injected unquoted by the build (-DPZ_VERSION, see Makefile) and stringified here;
 * falls back to "dev" for builds that don't pass it (e.g. plain `make debug`). */
#ifndef PZ_VERSION
#define PZ_VERSION dev
#endif
#define PZ_STRINGIFY2(x) #x
#define PZ_STRINGIFY(x) PZ_STRINGIFY2(x)
#define PZ_VERSION_STR PZ_STRINGIFY(PZ_VERSION)

/* Background release check and whether to print its result after the output. */
typedef struct {
    UpdateService svc; /* zeroed = unconfigured */
    int notice;        /* CLI only; the server shows it in the web UI */
} PzUpdateState;

typedef struct {
    CliArgs args;
    char picked_model[4096]; /* args.input.model_path of a model picked after the start */
    int exit_code;
    int stdout_is_tty;

    /* hardware */
    ThreadPool *tp;

    /* model (valid once session_load_model() returned 0) */
    int is_gguf;
    Config p;
    TransformerWeights w;
    MoEConfig mc;
    GGUFHeader gguf_hdr;
    GGUFWeightStore *gguf_store;
    MappedFile mf;
    RunState *s;

    /* tokenizer */
    Tokenizer t;
    int chat_template_from_file;
    int chat_template_builtin;

    /* optional parts (each freed only when its flag says it was set up) */
    struct {
        DraftModel model;
        bool active;
    } draft;
    struct {
        MtpHead head;
        bool active;
    } mtp;
    PrmModel prm;
    struct {
        LoRAWeights w;
        bool active;
    } lora;
    RagContext rag;
    int rag_ok;
    DistPlan dist;
    int dist_active;
    PzUpdateState update;
} PzSession;

/* Phases, in the order main() runs them. Those returning int give 0 for success and non-zero
 * when the run must stop (the reason is already printed). */
void session_apply_log_options(PzSession *ses); /* --log-format, --log-level, --verbose */
int session_early_command(PzSession *ses);    /* -1: none; else the exit status of --version etc. */
int session_metadata_command(PzSession *ses); /* -1: not one; else the exit status (#126) */
void session_open_dump(PzSession *ses);
int session_probe_format(PzSession *ses); /* sets is_gguf from the file magic; 1 = unreadable */
void session_plan_layers(PzSession *ses); /* --plan-layers: print the split (needs ses->p) */
void session_watermark_detect(PzSession *ses); /* --watermark-detect: score text (needs ses->t) */
void session_print_banner(PzSession *ses);
int session_detect_format(PzSession *ses);
int session_tune_hardware(PzSession *ses);
int session_load_model(PzSession *ses);
int session_setup_tokenizer(PzSession *ses);
int session_load_extras(PzSession *ses);
void session_apply_runtime_options(PzSession *ses);
/* --image through the chat template (a plain one-shot generation with a template model): the image
 * goes in the middle of the rendered prompt, see session_prefill_image. Other modes (--raw-prompt,
 * speculative, tree search, best-of) still put the image first. */
int session_image_templated(const PzSession *ses);
/* Fills the KV cache with [text before][image] and hands back the text after (heap, caller frees)
 * as the prompt to generate from; sets gp->continue_prompt. 0 after logging why not. */
int session_prefill_image(PzSession *ses, GenerationParams *gp, char **tail);
int session_distributed(PzSession *ses); /* non-zero: the run is finished, skip to release */
void session_start_update_check(PzSession *ses);
void session_accuracy_checks(PzSession *ses);
void session_execute(PzSession *ses);
void session_run_server(PzSession *ses); /* --server: configure, serve until SIGINT/SIGTERM */
void session_finish(PzSession *ses);
/* A session started with no model (issue #153) loads one later: the file at `path`, through the
 * same phases as --model. 0, or -1 (the reason is printed; the session is as before). */
int session_load_runtime(PzSession *ses, const char *path);
void session_release_model(PzSession *ses); /* everything a model brought; the pool stays */
/* The prompt before there is a model: /catalog, /pull, /use, then the ordinary REPL. */
void session_run_empty_repl(PzSession *ses);
void session_release(PzSession *ses);

#endif
