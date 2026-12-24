#ifndef TN_CLI_MODEL_LIST_H
#define TN_CLI_MODEL_LIST_H

/*
 * cli/model_list — `pz list` (2026-12-24, issue #132): the models in the models folder with their
 * size and the architecture their GGUF header names. Pulled models (`<owner>/<repo>/<file>`),
 * starter models and unfinished downloads (`*.gguf.part`) are all shown.
 */

#include <stdio.h>

/* Prints the table for models_dir to `out`; returns the number of rows (0 = none, with a hint
 * on how to pull one), or -1 when the folder cannot be read. */
int pz_models_list(const char *models_dir, FILE *out);

/* `pz list`: argv[0] is "list". Returns the process exit code. */
int pz_list_command(int argc, char **argv);

#endif /* TN_CLI_MODEL_LIST_H */
