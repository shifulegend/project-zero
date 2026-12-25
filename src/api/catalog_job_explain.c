/*
 * api/catalog_job_explain.c — why a download failed, in plain words (see api/catalog_jobs.h).
 */
#include <stdlib.h>
#include <string.h>

#include "api/catalog_jobs.h"


typedef struct {
    const char *needle, *code, *text;
} Reason;

static const Reason k_reasons[] = {
    {"Not enough free disk space", "disk_full",
     "The disk is full. Free some space in the models folder, then press Retry; the download "
     "continues where it stopped."},
    {"HF_TOKEN is malformed", "bad_token",
     "The HF_TOKEN that pz was started with is not a valid token. Fix it and restart pz."},
    {"curl is required", "no_curl",
     "Downloads need curl, which is not installed. Install curl, then press Retry."},
    {"does not match its expected SHA-256", "checksum",
     "The file did not match the catalogue's SHA-256, so it was deleted. Press Retry to "
     "download it again."},
    {"at the catalogue's pinned revision", "revision_missing",
     "The hub no longer has this file at the version the catalogue names. The catalogue may be "
     "out of date; it refreshes itself, or run pz catalog --refresh."},
    {"cannot resume", "resume",
     "The hub cannot resume the partial file, so it was removed. Press Retry to start over."},
    {"no .gguf", "not_found",
     "That repository has no downloadable .gguf file for this name. Check the name or choose a "
     "model from the catalogue."},
};

/* The number after "curl exit " in the output, or -1. */
static int curl_exit_of(const char *out) {
    const char *p = strstr(out, "curl exit ");
    if (!p) return -1;
    char *end;
    long v = strtol(p + 10, &end, 10);
    return end == p + 10 ? -1 : (int)v;
}

/* curl exit codes that mean "no route to the hub": resolve, connect, timeout, TLS, send, recv. */
static int curl_offline(int rc) {
    static const int k_offline[] = {6, 7, 28, 35, 52, 56};
    for (size_t i = 0; i < sizeof(k_offline) / sizeof(k_offline[0]); i++)
        if (rc == k_offline[i]) return 1;
    return 0;
}

static void explain_curl(int rc, const char **code, const char **text) {
    if (rc == 22 || rc == 37) { /* 37: a file:// hub without that repository */
        *code = "refused";
        *text = "The model hub refused the request. If this repository is gated or private, "
                "accept its terms on the hub, start pz with HF_TOKEN set, then press Retry. "
                "Otherwise check the name.";
    } else if (curl_offline(rc)) {
        *code = "offline";
        *text = "Could not reach the model hub. Check the internet connection, then press Retry; "
                "the download continues where it stopped.";
    } else {
        *code = "interrupted";
        *text = "The download stopped. Press Retry; it continues where it stopped.";
    }
}

void catalog_job_explain(const char *output, const char **code, const char **text) {
    for (size_t i = 0; output && i < sizeof(k_reasons) / sizeof(k_reasons[0]); i++) {
        if (!strstr(output, k_reasons[i].needle)) continue;
        *code = k_reasons[i].code;
        *text = k_reasons[i].text;
        return;
    }
    explain_curl(output ? curl_exit_of(output) : -1, code, text);
}

