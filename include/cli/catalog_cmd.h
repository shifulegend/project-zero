#ifndef TN_CLI_CATALOG_CMD_H
#define TN_CLI_CATALOG_CMD_H

/*
 * cli/catalog_cmd — `pz catalog` (alias `pz models`) and `pz pull <catalogue id>`
 * (2026-12-25). A catalogue id (`smollm2-1.7b`, or `smollm2-1.7b:Q8_0` to choose a file) has no
 * '/'; it resolves to `owner/repo:quant` and the download is the same pz_pull_model every other
 * pull goes through.
 */

#include <stddef.h>
#include <stdio.h>

#include "api/catalog_host.h"
#include "catalog/catalog_view.h"

/* This processor, for catalog_cpu_fit (x86 and AVX2 from the CPU probe; zero elsewhere). */
void pz_catalog_cpu(CatCpu *cpu);

/* The listing options every front end shares: colour (a terminal, no NO_COLOR), this machine's
 * free RAM, and the "downloaded" test against the models folder (written into `dir`, which must
 * outlive the options). The caller sets format, family and show_all. */
void pz_catalog_view_opts(CatViewOpts *o, char *dir, size_t dirn);

/* Fills what the server's catalogue routes need from this process: the models folder, the path of
 * this executable (the web UI's downloads run `<exe> pull <ref>`) and the downloaded test. Leaves
 * a field empty when it cannot be found, which turns downloads off. */
void pz_catalog_host_fill(ApiCatalogHost *h);

/* `pz catalog [TERM] [--all] [--json] [--plain]`: argv[0] is "catalog" or
 * "models". TERM is a family (its listing), a model id (its card) or words (matching models).
 * Returns the process exit code. */
int pz_catalog_command(int argc, char **argv);

/* `pz pull <id>` for argv = {"pull", <id>}: returns 1 (and the exit code in *rc) when the
 * argument is a catalogue id, 0 when it is anything else so the ordinary `pz pull` handles it. */
int pz_catalog_pull_main(int argc, char **argv, int *rc);

/* Pulls the model `arg` names (a catalogue id[:quant], or owner/repo[:quant]) into the models
 * folder, status to `out`. Returns 0 with the file's path, 1 when `arg` is neither (nothing is
 * printed), -1 after printing why the pull failed. */
int pz_catalog_pull_arg(const char *arg, FILE *out, char *path, size_t n);

/* The downloaded file of repo ("owner/name") and quant in models_dir: 0 and its path, else -1. */
int pz_catalog_installed_path(const char *models_dir, const char *repo, const char *quant,
                              char *path, size_t n);

/* The file to run for `arg` when it is a catalogue id[:quant]: the downloaded one (see
 * catalog_installed_variant), else it is pulled. Returns as pz_catalog_pull_arg. */
int pz_catalog_use_arg(const char *arg, FILE *out, char *path, size_t n);

#endif /* TN_CLI_CATALOG_CMD_H */
