#ifndef TN_CLI_PREFLIGHT_H
#define TN_CLI_PREFLIGHT_H

/* Pre-flight validation (issue #125): everything about the command line that can be decided
 * without loading the model -- flags that need each other and every input file a flag names --
 * checked right after parsing, before the banner, hardware tuning or any weight I/O. */

#include "cli/args.h"

/* 0 when the command line is consistent and every named input file is readable; otherwise
 * prints each problem on stderr (naming the flag) and returns the number of problems. A run that
 * needs no model (--version, --check-update) is not asked for one. */
int args_preflight(const CliArgs *args);

#endif /* TN_CLI_PREFLIGHT_H */
