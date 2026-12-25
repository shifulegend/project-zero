/* Startup phases of a CLI run: commands that need no model, the tensor dump file, the banner and
 * model-format probe, and the hardware tuning (SIMD tier, calibration, classifier, threads). */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "cli/banner.h"
#include "cli/color.h"
#include "cli/preflight.h"
#include "cli/session.h"
#include "core/debug.h"
#include "core/log.h"
#include "core/model_format.h"
#include "math/simd_dispatch.h"
#include "runtime/calibration.h"
#include "runtime/hardware_profile.h"
#include "update/update_check.h"

/* Log format and threshold: --log-format / --log-level, and --verbose means debug. */
void session_apply_log_options(PzSession *ses) {
    tn_log_set_format(ses->args.output.log_json ? TN_LOG_JSON : TN_LOG_TEXT);
    if (ses->args.output.log_level >= 0)
        tn_log_set_level((TnLogLevel)ses->args.output.log_level);
    else if (ses->args.output.verbose)
        tn_log_set_level(TN_LOG_DEBUG);
}

/* Phase 38: --check-update — explicit, synchronous, no model needed. Returns the exit status. */
static int run_check_update(PzSession *ses) {
    UpdateOptions uo;
    UpdateInfo ui;
    args_fill_update_options(&ses->args, &uo);
    update_check(&uo, PZ_VERSION_STR, 1, &ui);
    printf("current : %s\n", PZ_VERSION_STR);
    printf("latest  : %s%s\n", ui.latest[0] ? ui.latest : "(none found)",
           ui.latest_prerelease ? " (pre-release)" : "");
    printf("channel : %s   repo: %s\n", update_channel_name(uo.channel), uo.repo);
    printf("status  : %s%s%s\n", update_status_name(ui.status), ui.error[0] ? " - " : "", ui.error);
    if (ui.url[0]) printf("release : %s\n", ui.url);
    if (ui.status == UPDATE_STATUS_AVAILABLE)
        printf("verify the download with the release's SHA256SUMS (sha256sum -c SHA256SUMS)\n");
    if (ui.status == UPDATE_STATUS_AVAILABLE) return 3;
    if (ui.status == UPDATE_STATUS_ERROR) return 1;
    return 0;
}

/* --version and --check-update need no model, and a command line that contradicts itself or names
 * an unreadable file is refused here too, before the banner and any model I/O (issue #125).
 * Returns the exit status, or -1 when the run goes on. */
int session_early_command(PzSession *ses) {
    /* --version: print version + the SIMD backend selected for this CPU, then
     * exit 0. tn_simd_init() only probes CPUID, so no model is required. */
    if (ses->args.output.show_version) {
        printf("Project Zero %s\n", PZ_VERSION_STR);
        printf("SIMD backend (this CPU): %s\n", tn_simd_init());
        return 0;
    }
    if (ses->args.update.check_update) return run_check_update(ses);
    if (args_preflight(&ses->args) != 0) return 1;
    return session_metadata_command(ses);
}

/* --dump-tensors: opens the CSV file the forward pass appends to. */
void session_open_dump(PzSession *ses) {
    /* Open tensor dump file if requested */
    if (ses->args.eval.dump_tensors_path) {
        g_dump_fp = fopen(ses->args.eval.dump_tensors_path, "w");
        if (!g_dump_fp) {
            TN_LOG_WRN("session_startup", "Warning: cannot open dump file '%s' — dumps disabled\n",
                       ses->args.eval.dump_tensors_path);
        } else {
            fprintf(g_dump_fp, "layer,step,n_elem,v0,v1,v2,v3,v4,v5,v6,v7,mean,absmax\n");
            TN_LOG_INF("dump", "[dump] Writing tensors to: %s\n", ses->args.eval.dump_tensors_path);
        }
    }
}

/* Decides GGUF vs native from the file's 4-byte magic. Returns 1 when the model file is missing,
 * empty or not a model. */
int session_probe_format(PzSession *ses) {
    /* The 4-byte magic is read without a full mmap (the loaders do their own mapped_file_open()).
     * Done before the hardware probe and first-run calibration (2026-10-22) so a wrong --model
     * path fails at once instead of after a minutes-long sweep. */
    TnModelFormat fmt = tn_model_format_detect(ses->args.input.model_path);
    if (fmt != TN_MODEL_FORMAT_GGUF && fmt != TN_MODEL_FORMAT_NATIVE) {
        TN_LOG_ERR("session_startup", "%s: %s\n", tn_model_format_problem(fmt),
                   ses->args.input.model_path);
        return 1;
    }
    ses->is_gguf = (fmt == TN_MODEL_FORMAT_GGUF);
    return 0;
}

/* The banner and the hardware box are not log lines: they are left out where they would put
 * other text on a stderr that asked for JSON, or for errors and warnings only. */
static int boxes_wanted(const PzSession *ses) {
    if (ses->stdout_is_tty || ses->args.server.server_mode) return 1; /* they go to stdout */
    return !ses->args.output.log_json && ses->args.output.log_level <= (int)TN_LOG_INFO;
}

void session_print_banner(PzSession *ses) {
    /* Phase 22.5: startup banner — always shown, regardless of invocation
     * path (TTY, piped/redirected, one-shot --prompt, --server, REPL).
     * Branding must not depend on how the CLI is invoked: llama-cli (the
     * reference engine used throughout this project's head-to-head
     * benchmarks) prints its banner unconditionally regardless of -p/
     * single-turn mode — confirmed by reading its actual source
     * (tools/cli/cli.cpp's console::log(LLAMA_ASCII_LOGO) call has no gate
     * at all). tn_banner_print() itself branches on is_tty: animated reveal
     * for a real terminal, a single plain (no-ANSI) block otherwise — so
     * piped/redirected captures (e.g. benchmark screenshots built from
     * tools/make_screenshot.py) are self-identifying too, not just plain
     * generation output. */
    ses->stdout_is_tty = isatty(fileno(stdout));
    tn_log_set_status_to_stderr(!ses->stdout_is_tty && !ses->args.server.server_mode);
    int color_enabled_early =
        tn_color_resolve(ses->args.output.color_mode, ses->stdout_is_tty, getenv("NO_COLOR"));
    if (!boxes_wanted(ses)) return;
    tn_banner_print(ses->stdout_is_tty, color_enabled_early);

    fprintf(tn_status_stream(), "Project Zero Engine %s — Auto-Tuned Hardware\n", PZ_VERSION_STR);
}

/* Prints the banner, then decides GGUF vs native (session_probe_format). Returns 1 when the model
 * file cannot be opened. */
int session_detect_format(PzSession *ses) {
    session_print_banner(ses);
    return session_probe_format(ses);
}

/* --act-quant auto: say which activation numerics the calibration picked (measured int8 tier
 * against float tier). */
static void announce_act_quant(const TnCalibrationResult *calib, int dispatcher_int8) {
    const char *aq = tn_calibration_act_quant(calib);
    double t_i8 = 0, t_fl = 0;
    if (tn_calibration_act_timing(calib, dispatcher_int8, &t_i8, &t_fl))
        tn_log_out(TN_LOG_INFO, "session_startup",
                   "Activation quantization: %s (auto, %s; measured int8 tier %.1f vs float tier "
                   "%.1f tok/s)\n",
                   aq ? aq : tn_act_quant_effective(), aq ? "calibrated" : "highest tier", t_i8,
                   t_fl);
    else
        TN_OUT_INF("session_startup", "Activation quantization: %s (auto, %s)\n",
                   aq ? aq : tn_act_quant_effective(), aq ? "calibrated" : "highest tier");
}

/* SIMD tier, calibration, classifier, activation numerics and the thread pool. Returns 1 when
 * the pool cannot be created. */
/* CLI --simd override takes precedence over calibration and auto-detect.
 * Order: --simd flag > TN_FORCE_BACKEND env > calibration cache > auto */
static void apply_simd_override(const PzSession *ses) {
    if (!ses->args.perf.simd_override) return;
    setenv("TN_FORCE_BACKEND", ses->args.perf.simd_override, 1);
    TN_OUT_INF("session_startup", "SIMD override: %s (user-selected)\n",
               ses->args.perf.simd_override);
}

/* Auto-calibrates (first run or changed hardware) and saves the result. */
static bool calibrate_first_run(TnCalibrationResult *calib, const TnHardwareProfile *hw) {
    if (TN_SANITIZED) {
        /* 2026-10-22: the first-run sweep took >2 min under ASan on a
         * fresh CI runner (the fuzzer counted it as a hang) and would
         * save meaningless timings. Auto-detected defaults instead. */
        TN_OUT_INF("calibration",
                   "[Calibration] Skipped: sanitizer build (timings not representative)\n");
        return false;
    }
    TN_OUT_INF("calibration", "[Calibration] First run on this hardware — calibrating...\n");
    tn_calibrate(calib, hw);
    tn_calibration_save(calib);
    return true;
}

/* Loads, or runs, the calibration as the flags ask. True when `calib` holds a result. */
static bool obtain_calibration(const PzSession *ses, TnCalibrationResult *calib,
                               const TnHardwareProfile *hw) {
    if (ses->args.perf.no_calibrate) {
        /* 2026-11-18: no calibration at all -- nothing is loaded, run or saved, so
         * the dispatcher's own tier and the detected thread count apply and a run
         * does not depend on what an earlier run left in ~/.project-zero. */
        TN_OUT_INF("calibration", "[Calibration] Skipped: --no-calibrate\n");
        return false;
    }
    if (ses->args.perf.calibrate) {
        /* User explicitly requested calibration */
        tn_calibrate(calib, hw);
        /* A sanitizer build measures 5-20x slower than release: never let
         * it overwrite the cache release builds read (2026-10-22). */
        if (!TN_SANITIZED) tn_calibration_save(calib);
        return true;
    }
    if (tn_calibration_load(calib, hw)) return true;
    return calibrate_first_run(calib, hw);
}

/* Apply the calibrated SIMD backend (if no CLI override). */
static void apply_calibrated_simd(const PzSession *ses, const TnCalibrationResult *calib) {
    if (ses->args.perf.simd_override || getenv("TN_FORCE_BACKEND")) return;
    const char *best = tn_calibration_best_simd(calib);
    if (!best) return;
    setenv("TN_FORCE_BACKEND", best, 1);
    tn_simd_init();
    unsetenv("TN_FORCE_BACKEND");
    TN_OUT_INF("session_startup", "SIMD: %s (calibrated optimal)\n", best);
}

static const char *const k_classifier_names[] = {"BF16", "INT8", "INT4"};

/* --classifier auto-fast: the calibration's fastest classifier, or INT8 where there is a
 * dot-product unit and BF16 otherwise. */
static TnClassifierFormat fast_classifier(bool have_calib, const TnCalibrationResult *calib,
                                          const TnHardwareProfile *hw) {
    if (have_calib) return tn_calibration_best_classifier(calib);
    bool dot = hw->cpu->avx512vnni || hw->cpu->avx_vnni || hw->cpu->arm_dotprod;
    return dot ? TN_CLS_INT8 : TN_CLS_BF16;
}

static void select_classifier(const PzSession *ses, bool have_calib,
                              const TnCalibrationResult *calib, const TnHardwareProfile *hw) {
    int mode = ses->args.perf.classifier_override;
    if (mode == 3) {
        /* --classifier auto-fast: use calibration's fastest classifier */
        TnClassifierFormat fast_cls = fast_classifier(have_calib, calib, hw);
        tn_hardware_profile_set_classifier(fast_cls);
        TN_OUT_INF("session_startup", "Classifier: %s (auto-fast, calibrated)\n",
                   k_classifier_names[fast_cls]);
    } else if (mode >= 0 && mode <= 2) {
        tn_hardware_profile_set_classifier((TnClassifierFormat)mode);
        TN_OUT_INF("session_startup", "Classifier: %s (user-selected)\n", k_classifier_names[mode]);
    }
    /* else: default BF16 (from hardware_profile.c select_classifier) */
}

/* Thread count: CLI override > calibration > auto-detected. */
static int pick_threads(const PzSession *ses, bool have_calib, const TnCalibrationResult *calib,
                        const TnHardwareProfile *hw) {
    if (ses->args.perf.num_threads > 0) return ses->args.perf.num_threads;
    if (have_calib && calib->best_threads > 0) return calib->best_threads;
    return hw->optimal_threads;
}

int session_tune_hardware(PzSession *ses) {
    apply_simd_override(ses);

    tn_simd_init();
    const int dispatcher_int8 =
        strcmp(tn_act_quant_effective(), "int8") == 0; /* what "auto" runs, before calibration */

    /* Hardware Profile: auto-detect cores, cache, bandwidth, classifier format.
     * The DRAM bandwidth comes from a per-host cache (core/bw_cache.h);
     * --calibrate re-measures it along with everything else. */
    if (ses->args.perf.calibrate) setenv("PZ_BW_REPROBE", "1", 1);
    const TnHardwareProfile *hw = tn_hardware_profile_init();

    TnCalibrationResult calib;
    bool have_calib = obtain_calibration(ses, &calib, hw);
    if (have_calib) apply_calibrated_simd(ses, &calib);
    /* --act-quant auto: the numerics are the calibrated tier's (measured int8 against float). */
    if (have_calib && ses->args.eval.act_quant == 0) announce_act_quant(&calib, dispatcher_int8);

    select_classifier(ses, have_calib, &calib, hw);

    if (ses->args.eval.act_quant != 0) {
        tn_act_quant_set((TnActQuant)ses->args.eval.act_quant);
        TN_OUT_INF("session_startup", "Activation quantization: %s (user-selected)\n",
                   tn_act_quant_name((TnActQuant)ses->args.eval.act_quant));
    }

    if (boxes_wanted(ses)) tn_hardware_profile_report(hw);

    int active_threads = pick_threads(ses, have_calib, &calib, hw);
    TN_OUT_INF("session_startup", "Active: %d threads | %s\n", active_threads, hw->summary);

    /* Create Thread Pool */
    ses->tp = threadpool_create(active_threads);
    if (!ses->tp) {
        TN_LOG_ERR("session_startup", "Failed to create thread pool\n");
        return 1;
    }

    return 0;
}
