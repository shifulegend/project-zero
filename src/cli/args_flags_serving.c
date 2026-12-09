/*
 * src/cli/args_flags_serving.c
 *
 * Command-line flags: remote layers and parallel slots (the request queue and size limits are in
 * args_flags_limits.c). One group of parse_args() (args.c); the flags are a table (args_table.h),
 * and tests/test_args_golden.c compares every flag's parse result with a golden table.
 */

#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "api/server_config.h"
#include "cli/args.h"
#include "cli/args_groups.h"
#include "cli/args_table.h"
#include "core/limits.h"
#include "core/log.h"

static const ArgFlagSpec k_flags[] = {
    {"--rpc-worker", offsetof(CliArgs, dist.rpc_worker_port), ARG_K_INT, ARG_R_CLOSED, 1, 65535,
     "--rpc-worker must be a port 1-65535"},
    {"--layers", offsetof(CliArgs, dist.worker_layers), ARG_K_STR, ARG_R_NONE, 0, 0, NULL},
    {"--rpc-bind-all", offsetof(CliArgs, dist.rpc_bind_all), ARG_K_SET, ARG_R_NONE, 0, 0, NULL},
    {"--remote-layers", offsetof(CliArgs, dist.remote_layers), ARG_K_STR, ARG_R_NONE, 0, 0, NULL},
    {"--plan-layers", offsetof(CliArgs, dist.plan_layers), ARG_K_STR, ARG_R_NONE, 0, 0, NULL},
    {"--parallel", offsetof(CliArgs, server.parallel), ARG_K_INT, ARG_R_CLOSED, 1, PZ_PARALLEL_MAX,
     "--parallel must be 1.." TN_ARG_STR(PZ_PARALLEL_MAX)},
    {"--parallel-batch", offsetof(CliArgs, server.parallel_batch), ARG_K_INT, ARG_R_CLOSED, 1,
     PZ_PARALLEL_BATCH_MAX, "--parallel-batch must be 1.." TN_ARG_STR(PZ_PARALLEL_BATCH_MAX)},
};

TernaryError args_parse_serving(CliArgs *args, int argc, char **argv, int *ip, int *handled) {
    int hit = 0, i = *ip;
    TernaryError err = args_table_parse(k_flags, sizeof(k_flags) / sizeof(k_flags[0]),
                                        "args_flags_serving", args, argc, argv, &i, &hit);
    if (err != TN_OK) return err;
    if (hit) return args_group_result(err, hit, i, ip, handled);
    return args_parse_limits(args, argc, argv, ip, handled); /* or not ours at all */
}
