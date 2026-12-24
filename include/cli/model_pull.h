#ifndef TN_CLI_MODEL_PULL_H
#define TN_CLI_MODEL_PULL_H

/*
 * cli/model_pull — `pz pull <owner>/<repo>[:<quant>]` and `pz run <model> [flags]`
 * (2026-12-24, issue #132). A pull downloads one GGUF file of a Hugging Face repository into
 * `<models dir>/<owner>/<repo>/`, resumes an interrupted download, and keeps the file only when
 * its SHA-256 equals the one the Hub lists for it. `pz run` resolves a pulled name (pulling it
 * when missing) to a path and continues as `pz --model <path> <flags>`.
 *
 * Environment: HF_TOKEN (private repositories; sent to https only, never printed),
 * PZ_HF_ENDPOINT or HF_ENDPOINT (another Hub: https://..., a loopback http:// or file://).
 */

#include <stddef.h>
#include <stdio.h>

#include "cli/model_ref.h"

typedef struct {
    const char *models_dir;
    const char *endpoint; /* NULL = https://huggingface.co */
    const char *token;    /* NULL = none */
} PzPullOpts;

/* Downloads ref into models_dir and writes the final path. Status goes to `out`, a refusal to
 * the log. Returns 0 when the verified file is in place (also when it already was), else -1. */
int pz_pull_model(const PzPullOpts *o, const PzModelRef *ref, FILE *out, char *path, size_t n);

/* `pz pull`: argv[0] is "pull". Returns the process exit code. */
int pz_pull_command(int argc, char **argv);

/* `pz run <model> [flags]`: returns the argument count of the argument vector `pz --model <path>
 * [flags]` in *out_argv (free it with pz_run_argv_free), or -1 after printing why not. */
int pz_run_prepare(int argc, char **argv, char ***out_argv);
void pz_run_argv_free(char **v);

#endif /* TN_CLI_MODEL_PULL_H */
