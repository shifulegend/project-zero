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

/* What the hub itself lists for the file of a pull (its LFS SHA-256 and size). The download is
 * verified against exactly this hash, so a file that was kept has this hash. */
typedef struct {
    char sha256[65]; /* lower case hex */
    long long bytes;
} PzPullFacts;

/* pz_pull_model plus the catalogue's cross-check (phase 4). `expect` (NULL = none) is what a
 * catalogue entry claims; when the hub's listing for the chosen file differs in SHA-256 or size,
 * nothing is downloaded and -1 is returned with a message that names both. `got` (NULL = unused)
 * receives the hub's SHA-256 and size on success (a file already in place included). Behaviour
 * with expect == NULL is exactly that of pz_pull_model. */
int pz_pull_model_ex(const PzPullOpts *o, const PzModelRef *ref, FILE *out, char *path, size_t n,
                     const PzPullFacts *expect, PzPullFacts *got);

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
