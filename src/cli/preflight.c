/* Pre-flight validation of a parsed command line (cli/preflight.h): flag dependencies and input
 * files, reported before any model I/O so a bad invocation fails in milliseconds with exit 1
 * instead of after the weights are loaded. */

#include "cli/preflight.h"

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "core/log.h"
#include "distributed/dist_plan.h"

/* A flag that names a file (or, for --static-dir, a directory) which must exist and be readable. */
typedef struct {
    const char *flag;
    const char *what; /* "model file": the noun the message uses */
    size_t offset;    /* of the char* in CliArgs */
    int is_dir;
} InputPath;

static const InputPath k_inputs[] = {
    {"--model", "model file", offsetof(CliArgs, input.model_path), 0},
    {"--tokenizer", "tokenizer file", offsetof(CliArgs, input.tokenizer_path), 0},
    {"--image", "image file", offsetof(CliArgs, input.image_path), 0},
    {"--vision", "vision weights file", offsetof(CliArgs, input.vision_path), 0},
    {"--proj", "projector file", offsetof(CliArgs, input.proj_path), 0},
    {"--lora", "LoRA adapter file", offsetof(CliArgs, input.lora_path), 0},
    {"--draft-model", "draft model file", offsetof(CliArgs, input.draft_model_path), 0},
    {"--chat-template-file", "chat template file", offsetof(CliArgs, input.chat_template_file), 0},
    {"--perplexity", "text file", offsetof(CliArgs, eval.perplexity_file), 0},
    {"--prm", "judge model file", offsetof(CliArgs, search.prm_path), 0},
    {"--static-dir", "directory", offsetof(CliArgs, server.static_dir), 1},
};

/* Why `path` cannot be used as the kind of input asked for, or NULL when it can. */
static const char *path_problem(const char *path, int want_dir) {
    struct stat st;
    if (stat(path, &st) != 0) return "no such file or directory";
    if (want_dir && !S_ISDIR(st.st_mode)) return "not a directory";
    if (!want_dir && !S_ISREG(st.st_mode)) return "not a regular file";
    return access(path, R_OK) == 0 ? NULL : "permission denied";
}

static int check_input(const CliArgs *args, const InputPath *in) {
    const char *path = *(char *const *)((const char *)args + in->offset);
    if (!path) return 0;
    const char *why = path_problem(path, in->is_dir);
    if (!why) return 0;
    TN_LOG_ERR("preflight", "Error: %s: cannot use %s '%s' (%s)\n", in->flag, in->what, path, why);
    return 1;
}

/* A flag combination that cannot work: the message names the flags involved. */
typedef struct {
    int (*violated)(const CliArgs *);
    const char *message;
} FlagRule;

static int image_without_vision(const CliArgs *a) {
    return a->input.image_path && (!a->input.vision_path || !a->input.proj_path);
}
static int origin_without_cors(const CliArgs *a) {
    return a->server.server_mode && a->server.num_cors_origins > 0 && !a->server.cors_enabled;
}
static int layers_without_worker(const CliArgs *a) {
    return a->dist.worker_layers && a->dist.rpc_worker_port <= 0;
}
static int worker_without_layers(const CliArgs *a) {
    return a->dist.rpc_worker_port > 0 && !a->dist.worker_layers;
}
static int bind_all_without_worker(const CliArgs *a) {
    return a->dist.rpc_bind_all && a->dist.rpc_worker_port <= 0;
}
/* "A-B" with 0 <= A < B, nothing after it. */
static int layers_malformed(const CliArgs *a) {
    int lo = 0, hi = 0, used = 0;
    if (!a->dist.worker_layers) return 0;
    if (sscanf(a->dist.worker_layers, "%d-%d%n", &lo, &hi, &used) != 2) return 1;
    return a->dist.worker_layers[used] != '\0' || lo < 0 || lo >= hi;
}
/* One node size of --plan-layers: a positive, finite number of GB filling the whole token. */
static int plan_size_ok(const char *tok, size_t len) {
    char buf[32];
    if (len == 0 || len >= sizeof(buf)) return 0;
    memcpy(buf, tok, len);
    buf[len]  = '\0';
    char *end = NULL;
    double gb = strtod(buf, &end);
    return *end == '\0' && isfinite(gb) && gb > 0;
}
/* GB,GB,...: 1 to DIST_MAX_NODES sizes (atof used to read "4,x" as 4,0 and drop the ninth node). */
static int plan_malformed(const CliArgs *a) {
    int n = 0;
    for (const char *p = a->dist.plan_layers; p; n++) {
        const char *comma = strchr(p, ',');
        if (n >= DIST_MAX_NODES || !plan_size_ok(p, comma ? (size_t)(comma - p) : strlen(p)))
            return 1;
        p = comma ? comma + 1 : NULL;
    }
    return 0;
}
static int draft_with_remote_layers(const CliArgs *a) {
    return a->dist.remote_layers && a->input.draft_model_path;
}

static const FlagRule k_rules[] = {
    {image_without_vision, "--image requires --vision <vision.bin> and --proj <projector.bin>"},
    {origin_without_cors, "--cors-origin requires --cors"},
    {layers_without_worker, "--layers requires --rpc-worker <port>"},
    {worker_without_layers, "--rpc-worker requires --layers A-B"},
    {bind_all_without_worker, "--rpc-bind-all requires --rpc-worker <port>"},
    {layers_malformed, "--layers expects A-B with 0 <= A < B (for example 0-15)"},
    {plan_malformed, "--plan-layers expects GB,GB,... (1 to 8 positive node sizes)"},
    {draft_with_remote_layers, "--draft-model cannot be combined with --remote-layers"},
};

int args_preflight(const CliArgs *args) {
    int problems = 0;
    for (size_t i = 0; i < sizeof(k_rules) / sizeof(k_rules[0]); i++) {
        if (!k_rules[i].violated(args)) continue;
        TN_LOG_ERR("preflight", "Error: %s\n", k_rules[i].message);
        problems++;
    }
    for (size_t i = 0; i < sizeof(k_inputs) / sizeof(k_inputs[0]); i++)
        problems += check_input(args, &k_inputs[i]);
    return problems;
}
