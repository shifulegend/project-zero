#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cli/args.h"
#include "cli/catalog_cmd.h"
#include "cli/config_cmd.h"
#include "cli/model_list.h"
#include "cli/model_pull.h"
#include "cli/program_name.h"
#include "cli/session.h"
#include "core/debug.h"
#include "core/progress.h"
#include "platform/tn_sys.h"
#include "threading/cache_probe.h"

/* A CLI run is a PzSession (cli/session.h) moved through the phases below; each phase lives in
 * src/cli/session_*.c. Every failure path ends in session_release(), which frees whatever stage
 * was reached. */
static int hardware_setup_failed(PzSession *ses) {
    return session_detect_format(ses) != 0 || session_tune_hardware(ses) != 0;
}

/* No --model (issue #153): the hardware is set up now, the model is picked later (the web UI, or
 * /use at the prompt). */
static int run_without_model(PzSession *ses) {
    session_print_banner(ses);
    if (session_tune_hardware(ses) != 0) return 1;
    session_start_update_check(ses);
    if (ses->args.server.server_mode)
        session_run_server(ses);
    else
        session_run_empty_repl(ses);
    session_finish(ses);
    session_release(ses);
    return ses->exit_code;
}

static int run(int argc, char **argv, const PzProvenance *provenance) {
    PzSession *ses = (PzSession *)calloc(1, sizeof(*ses));
    if (!ses) {
        TN_LOG_ERR("main", "Error: out of memory\n");
        return 1;
    }
    if (parse_args_ex(&ses->args, argc, argv, tn_isatty(0)) != TN_OK) {
        free(ses);
        return 1;
    }
    ses->args.server.config_provenance = *provenance;
    session_apply_log_options(ses);
    (void)tn_cache_info(); /* Phase 27.1: probe once, before any worker threads */

    int early = session_early_command(ses);
    if (early >= 0) {
        free(ses);
        return early;
    }
    if (ses->args.output.verbose) g_tn_verbose = 1;

    session_open_dump(ses);
    if (!ses->args.input.model_path) {
        int rc = run_without_model(ses);
        free(ses);
        return rc;
    }
    if (hardware_setup_failed(ses)) {
        free(ses);
        return 1;
    }
    if (session_load_model(ses) != 0) {
        threadpool_destroy(ses->tp);
        free(ses);
        return 1;
    }
    if (session_setup_tokenizer(ses) != 0) goto fail;

    tn_progress_stage(4, 4, "Ready.", ses->stdout_is_tty);
    tn_progress_done(ses->stdout_is_tty);

    if (session_load_extras(ses) != 0) goto fail;
    session_apply_runtime_options(ses);
    if (!session_distributed(ses)) {
        session_start_update_check(ses);
        session_accuracy_checks(ses);
        session_execute(ses);
        session_finish(ses);
    }
    session_release(ses);
    int exit_code = ses->exit_code;
    free(ses);
    return exit_code;

fail:
    session_release(ses);
    free(ses);
    return 1;
}

/* Issue #132: `pz pull` / `pz list` (and `pz catalog`, alias `pz models`) manage the models
 * folder (`pz run <model>` is handled in
 * main: it becomes `pz --model <path>` after resolving, and if needed pulling, the name).
 * Returns 1 and sets *rc when argv names one of them. */
static int pz_models_command(int argc, char **argv, int *rc) {
    if (argc < 2) return 0;
    if (strcmp(argv[1], "catalog") == 0 || strcmp(argv[1], "models") == 0) {
        *rc = pz_catalog_command(argc - 1, argv + 1);
        return 1;
    }
    if (strcmp(argv[1], "pull") == 0) {
        if (pz_catalog_pull_main(argc - 1, argv + 1, rc)) return 1;
        *rc = pz_pull_command(argc - 1, argv + 1);
        return 1;
    }
    if (strcmp(argv[1], "list") == 0) {
        *rc = pz_list_command(argc - 1, argv + 1);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    pz_warn_if_legacy_invocation(argc > 0 ? argv[0] : NULL);
    /* Phase 40: `pz config ...` manages the settings file; every other run
     * reads it (and PZ_* env) as defaults placed before the user's flags. */
    if (argc > 1 && strcmp(argv[1], "config") == 0) return pz_config_command(argc - 1, argv + 1);
    int rc_models = 0;
    if (pz_models_command(argc, argv, &rc_models)) return rc_models;
    char **run_argv = NULL;
    if (argc > 1 && strcmp(argv[1], "run") == 0) {
        argc = pz_run_prepare(argc, argv, &run_argv);
        if (argc < 0) return 1;
        argv = run_argv;
    }
    PzLaunchConfig launch;
    memset(&launch, 0, sizeof(launch));
    argc   = pz_config_prepare_argv(&launch, argc, argv, &argv);
    int rc = run(argc, argv, &launch.provenance);
    pz_launch_config_free(&launch);
    pz_run_argv_free(run_argv);
    return rc;
}
