/*
 * cli/model_pull.c — see cli/model_pull.h.
 */
#include "cli/model_pull.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

#include "cli/catalog_cmd.h"
#include "cli/http_fetch.h"
#include "cli/model_catalog.h"
#include "core/fs_util.h"
#include "core/log.h"
#include "core/platform.h"
#include "core/sha256.h"
#include "platform/tn_fs.h"
#include "platform/tn_sys.h"

#define DEFAULT_ENDPOINT "https://huggingface.co"
#define LISTING_MAX (4 * 1024 * 1024)
#define PATH_MAX_LEN 1024

#if TN_POSIX
/* The scheme of a Hub endpoint: https anywhere, http only on this machine, or file (for a local
 * mirror and the tests). NULL for anything else. */
static const char *endpoint_proto(const char *ep) {
    if (strncmp(ep, "https://", 8) == 0) return "https";
    if (strncmp(ep, "file://", 7) == 0) return "file";
    if (strncmp(ep, "http://", 7) != 0) return NULL;
    const char *h                    = ep + 7;
    static const char *const local[] = {"127.0.0.1", "localhost", "[::1]"};
    for (size_t i = 0; i < sizeof(local) / sizeof(local[0]); i++) {
        size_t n = strlen(local[i]);
        if (strncmp(h, local[i], n) == 0 && (h[n] == '\0' || h[n] == ':' || h[n] == '/'))
            return "http";
    }
    return NULL;
}

/* The listing of the repository's top-level files, read whole (bounded) into *json. */
static int read_small_file(const char *path, char **json) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char *buf = (char *)malloc(LISTING_MAX + 1);
    size_t n  = buf ? fread(buf, 1, LISTING_MAX + 1, f) : 0;
    fclose(f);
    if (!buf || n == 0 || n > LISTING_MAX) {
        free(buf);
        return -1;
    }
    buf[n] = '\0';
    *json  = buf;
    return 0;
}

static int fetch_listing(const PzPullOpts *o, const char *proto, const PzModelRef *ref,
                         const char *dir, char **json) {
    char url[PATH_MAX_LEN], tmp[PATH_MAX_LEN], id[48], tail[96];
    snprintf(id, sizeof(id), "/.tree.%ld.json", (long)tn_getpid());
    if (pz_cat3(tail, sizeof(tail), ref->owner, "/", ref->repo) != 0) return -1;
    if (pz_cat3(url, sizeof(url), o->endpoint, "/api/models/", tail) != 0) return -1;
    if (pz_cat3(url + strlen(url), sizeof(url) - strlen(url), "/tree/main", "", "") != 0) return -1;
    if (pz_cat3(tmp, sizeof(tmp), dir, id, "") != 0) return -1;
    PzFetch f = {url, tmp, proto, o->token, 0, 0};
    int rc    = pz_fetch(&f);
    int ok    = rc == 0 && read_small_file(tmp, json) == 0;
    tn_fs_unlink(tmp);
    if (rc == PZ_FETCH_NO_CURL) TN_LOG_ERR("pull", "curl is required to download models.\n");
    if (rc == PZ_FETCH_BAD_TOKEN) TN_LOG_ERR("pull", "HF_TOKEN is malformed; it was not sent.\n");
    if (rc > 0)
        TN_LOG_ERR("pull", "Could not read %s/%s from the model hub (curl exit %d).\n", ref->owner,
                   ref->repo, rc);
    return ok ? 0 : -1;
}

/* Size of an existing partial download: 0 when none; one that is too long is removed. */
static long long part_offset(const char *part, long long expect) {
    tn_fs_stat_t st;
    if (tn_fs_stat(part, &st) != 0) return 0;
    if (!st.is_file || st.size > expect) {
        tn_fs_unlink(part);
        return 0;
    }
    return st.size;
}

static int enough_space(const char *dir, long long need) {
    unsigned long long avail;
    if (tn_fs_free_bytes(dir, &avail) != 0) return 1; /* cannot tell: let the download decide */
    return (double)avail >= (double)need;
}

#define CURL_HTTP_ERROR 22   /* curl -f: the server answered 4xx/5xx */
#define CURL_FILE_MISSING 37 /* file://: no such file */

static void report_fetch_failure(int rc, int resumed, const char *part, const char *pinned) {
    if (pinned && (rc == CURL_HTTP_ERROR || rc == CURL_FILE_MISSING) && !resumed) {
        TN_LOG_ERR("pull",
                   "The hub has no such file at the catalogue's pinned revision %.12s. Nothing "
                   "was downloaded; a newer release of pz may list it again.\n",
                   pinned);
        return;
    }
    if (rc == PZ_FETCH_NO_CURL) {
        TN_LOG_ERR("pull", "curl is required to download models.\n");
        return;
    }
    if (rc == PZ_FETCH_BAD_TOKEN) {
        TN_LOG_ERR("pull", "HF_TOKEN is malformed; it was not sent.\n");
        return;
    }
    if (resumed && rc == PZ_FETCH_BAD_RANGE) {
        tn_fs_unlink(part);
        TN_LOG_ERR("pull", "The server cannot resume; the partial file was removed. Run the "
                           "same command again to start over.\n");
        return;
    }
    TN_LOG_ERR("pull",
               "The download stopped (curl exit %d). Run the same command again to "
               "resume it.\n",
               rc);
}

/* Verifies the finished download and moves it into place; the part file never survives a
 * mismatch (a resumed file whose first bytes were wrong must not be resumed again). */
static int verify_and_commit(const char *part, const char *final, const PzRepoFile *file,
                             FILE *out) {
    char hex[65];
    fprintf(out, "  Checking the download (SHA-256)...\n");
    if (sha256_file_hex(part, hex) != 0 || strcmp(hex, file->sha256) != 0) {
        tn_fs_unlink(part);
        TN_LOG_ERR("pull", "The file does not match its expected SHA-256, so it was deleted. "
                           "Run the command again to download it afresh.\n");
        return -1;
    }
    if (tn_fs_rename(part, final) != 0) {
        tn_fs_unlink(part);
        TN_LOG_ERR("pull", "Could not save the file as %s.\n", final);
        return -1;
    }
    return 0;
}

static void human_size(char *buf, size_t n, long long bytes) {
    if (bytes >= 1000000000LL)
        snprintf(buf, n, "%.1f GB", (double)bytes / 1e9);
    else
        snprintf(buf, n, "%.1f MB", (double)bytes / 1e6);
}

/* <endpoint>/<owner>/<repo>/resolve/<revision>/<file> */
static int file_url(const PzPullOpts *o, const PzModelRef *ref, const char *revision,
                    const char *name, char *url, size_t n) {
    char repo[PATH_MAX_LEN], tail[PATH_MAX_LEN];
    if (pz_cat3(repo, sizeof(repo), ref->owner, "/", ref->repo) != 0) return -1;
    if (pz_cat3(url, n, o->endpoint, "/", repo) != 0) return -1;
    if (pz_cat3(tail, sizeof(tail), "/resolve/", revision, "/") != 0) return -1;
    if (strlen(url) + strlen(tail) + strlen(name) >= n) return -1;
    strcat(url, tail);
    strcat(url, name);
    return 0;
}

/* The disk check runs before any network request: a pull that cannot fit never starts. */
static int check_space(const char *dir, long long need) {
    if (enough_space(dir, need)) return 0;
    TN_LOG_ERR("pull",
               "Not enough free disk space in %s for %.1f GB. Free some space there, or set "
               "PZ_MODELS_DIR to a folder on a larger disk. Nothing was downloaded.\n",
               dir, (double)need / 1e9);
    return -1;
}

static int transfer(const PzPullOpts *o, const char *proto, const PzModelRef *ref,
                    const char *revision, const PzRepoFile *file, const char *dir,
                    const char *final, FILE *out) {
    char url[PATH_MAX_LEN], part[PATH_MAX_LEN];
    if (file_url(o, ref, revision, file->file, url, sizeof(url)) != 0) return -1;
    if (pz_cat3(part, sizeof(part), final, ".part", "") != 0) return -1;
    long long have = part_offset(part, file->bytes);
    if (check_space(dir, file->bytes - have) != 0) return -1;
    if (have < file->bytes) {
        char size[32];
        human_size(size, sizeof(size), file->bytes);
        fprintf(out, "  %s %s (%s)...\n", have ? "Resuming" : "Downloading", file->file, size);
        PzFetch f = {url, part, proto, o->token, have > 0, tn_isatty(2)};
        int rc    = pz_fetch(&f);
        if (rc != 0) {
            report_fetch_failure(rc, have > 0, part, strcmp(revision, "main") ? revision : NULL);
            return -1;
        }
    }
    return verify_and_commit(part, final, file, out);
}

static int already_have(const char *final, const PzRepoFile *file) {
    char hex[65];
    tn_fs_stat_t st;
    if (tn_fs_stat(final, &st) != 0 || st.size != file->bytes) return 0;
    return sha256_file_hex(final, hex) == 0 && strcmp(hex, file->sha256) == 0;
}

/* Repository listing -> the file to take; creates the repository's folder. */
static int locate_file(const PzPullOpts *o, const char *proto, const PzModelRef *ref,
                       const char *dir, PzRepoFile *file) {
    char *json = NULL, err[512], marker[PATH_MAX_LEN];
    if (pz_cat3(marker, sizeof(marker), dir, "/.keep", "") != 0) return -1;
    tn_mkdir_parents(marker);
    if (fetch_listing(o, proto, ref, dir, &json) != 0) return -1;
    int rc = pz_repo_pick(json, ref->quant, file, err, sizeof(err));
    free(json);
    if (rc != 0) TN_LOG_ERR("pull", "%s/%s: %s.\n", ref->owner, ref->repo, err);
    return rc;
}

static const PzPullOpts *with_endpoint(const PzPullOpts *o, PzPullOpts *o2) {
    *o2 = *o;
    if (!o2->endpoint) o2->endpoint = DEFAULT_ENDPOINT;
    return o2;
}

int pz_pull_model(const PzPullOpts *o, const PzModelRef *ref, FILE *out, char *path, size_t n) {
    PzPullOpts o2;
    const char *proto = endpoint_proto(with_endpoint(o, &o2)->endpoint);
    char dir[PATH_MAX_LEN];
    PzRepoFile file;
    if (!proto) {
        TN_LOG_ERR("pull", "The hub endpoint must be https://, a local http:// or file://.\n");
        return -1;
    }
    if (pz_ref_dir(o2.models_dir, ref, dir, sizeof(dir)) != 0) return -1;
    if (locate_file(&o2, proto, ref, dir, &file) != 0) return -1;
    if (pz_cat3(path, n, dir, "/", file.file) != 0) return -1;
    if (already_have(path, &file)) {
        fprintf(out, "  Already downloaded and verified: %s\n", path);
        return 0;
    }
    if (transfer(&o2, proto, ref, "main", &file, dir, path, out) != 0) return -1;
    fprintf(out, "  Done: %s\n", path);
    return 0;
}

static int all_in(const char *s, const char *set) {
    for (; *s; s++)
        if (!isalnum((unsigned char)*s) && !strchr(set, *s)) return 0;
    return 1;
}

/* A pinned file: the revision is a commit (or a name such as main in a test catalogue) and the
 * file name and SHA-256 come from the catalogue, so nothing is read from the hub but the file. */
/* A non-empty name made of the safe characters with no "..", at most `max` long (0 = no limit). */
static int safe_ident(const char *s, size_t max) {
    size_t n = strlen(s);
    if (n == 0 || (max && n > max)) return 0;
    return all_in(s, "._-") && strstr(s, "..") == NULL;
}

static int pinned_ok(const PzPinnedFile *p) {
    if (!p->revision || !p->file || !p->sha256) return 0;
    if (p->bytes <= 0 || strlen(p->sha256) != 64 || !all_in(p->sha256, "")) return 0;
    return safe_ident(p->revision, 64) && safe_ident(p->file, 0);
}

static void pinned_file(const PzPinnedFile *p, PzRepoFile *f) {
    memset(f, 0, sizeof(*f));
    snprintf(f->file, sizeof(f->file), "%s", p->file);
    snprintf(f->sha256, sizeof(f->sha256), "%s", p->sha256);
    f->bytes = p->bytes;
}

int pz_pull_pinned(const PzPullOpts *o, const PzModelRef *ref, const PzPinnedFile *pin, FILE *out,
                   char *path, size_t n) {
    PzPullOpts o2;
    const char *proto = endpoint_proto(with_endpoint(o, &o2)->endpoint);
    char dir[PATH_MAX_LEN], marker[PATH_MAX_LEN];
    PzRepoFile file;
    if (!proto) {
        TN_LOG_ERR("pull", "The hub endpoint must be https://, a local http:// or file://.\n");
        return -1;
    }
    if (!pinned_ok(pin)) {
        TN_LOG_ERR("pull", "The catalogue entry for %s/%s is incomplete; nothing was downloaded.\n",
                   ref->owner, ref->repo);
        return -1;
    }
    pinned_file(pin, &file);
    if (pz_ref_dir(o2.models_dir, ref, dir, sizeof(dir)) != 0) return -1;
    if (pz_cat3(marker, sizeof(marker), dir, "/.keep", "") != 0) return -1;
    tn_mkdir_parents(marker);
    if (pz_cat3(path, n, dir, "/", file.file) != 0) return -1;
    if (already_have(path, &file)) {
        fprintf(out, "  Already downloaded and verified: %s\n", path);
        return 0;
    }
    if (transfer(&o2, proto, ref, pin->revision, &file, dir, path, out) != 0) return -1;
    fprintf(out, "  Done: %s\n", path);
    return 0;
}
#else
int pz_pull_model(const PzPullOpts *o, const PzModelRef *ref, FILE *out, char *path, size_t n) {
    (void)o;
    (void)ref;
    (void)path;
    (void)n;
    fprintf(out, "  Pulling models is not supported on this platform.\n");
    return -1;
}

int pz_pull_pinned(const PzPullOpts *o, const PzModelRef *ref, const PzPinnedFile *pin, FILE *out,
                   char *path, size_t n) {
    (void)pin;
    return pz_pull_model(o, ref, out, path, n);
}
#endif

static const char *env_nonempty(const char *name) {
    const char *v = getenv(name);
    return (v && *v) ? v : NULL;
}

static void opts_from_env(PzPullOpts *o, char *dir, size_t n) {
    memset(o, 0, sizeof(*o));
    o->models_dir = pz_models_dir(dir, n) == 0 ? dir : NULL;
    o->endpoint   = env_nonempty("PZ_HF_ENDPOINT");
    if (!o->endpoint) o->endpoint = env_nonempty("HF_ENDPOINT");
    o->token = env_nonempty("HF_TOKEN");
}

static void pull_usage(FILE *out) {
    fprintf(out, "usage: pz pull <owner>/<repo>[:<quant>]\n"
                 "  Downloads one .gguf file of a Hugging Face repository into the models folder\n"
                 "  and checks its SHA-256. Example: pz pull bartowski/SmolLM2-135M-Instruct-GGUF:"
                 "Q8_0\n"
                 "  Without :<quant> a repository with one .gguf file needs none, else Q4_K_M "
                 "is used.\n"
                 "  Then: pz list, and pz run <owner>/<repo>[:<quant>] --prompt \"...\"\n"
                 "  Environment: HF_TOKEN (private repositories), PZ_HF_ENDPOINT (another hub).\n");
}

int pz_pull_command(int argc, char **argv) {
    if (argc == 2 && (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0)) {
        pull_usage(stdout);
        return 0;
    }
    PzModelRef ref;
    if (argc != 2 || pz_model_ref_parse(argv[1], &ref) != 0) {
        TN_LOG_ERR("pull", "Expected one model name like owner/repo or owner/repo:Q4_K_M "
                           "(see pz pull --help).\n");
        return 2;
    }
    PzPullOpts o;
    char dir[PATH_MAX_LEN], path[PATH_MAX_LEN];
    opts_from_env(&o, dir, sizeof(dir));
    if (!o.models_dir) {
        TN_LOG_ERR("pull", "Cannot find a home folder to keep models in.\n");
        return 1;
    }
    return pz_pull_model(&o, &ref, stdout, path, sizeof(path)) == 0 ? 0 : 1;
}

/* A file path or a model name: the path of the model `pz run` should load, or -1. */
int pz_model_target(const char *arg, char *path, size_t n) {
#if TN_POSIX
    tn_fs_stat_t st;
    if (tn_fs_stat(arg, &st) == 0 && st.is_file) return pz_cat3(path, n, arg, "", "");
#endif
    PzModelRef ref;
    PzPullOpts o;
    char dir[PATH_MAX_LEN];
    int cat = pz_catalog_use_arg(arg, stdout, path, n); /* a catalogue id, e.g. smollm2-1.7b */
    if (cat != 1) return cat;
    if (pz_model_ref_parse(arg, &ref) != 0) {
        char safe[128];
        tn_log_sanitize(arg, safe, sizeof(safe));
        TN_LOG_ERR(
            "run",
            "'%s' is not a file or a model; use a catalogue id (pz catalog), a .gguf path or "
            "owner/repo[:quant].\n",
            safe);
        return -1;
    }
    opts_from_env(&o, dir, sizeof(dir));
    if (!o.models_dir) return -1;
    int sel = pz_model_resolve_local(o.models_dir, &ref, path, n);
    if (sel == PZ_SEL_AMBIGUOUS) {
        TN_LOG_ERR("run", "Several local files match; name one with :<quant> (see pz list).\n");
        return -1;
    }
    if (sel == 0) return 0;
    printf("  %s/%s is not downloaded yet.\n", ref.owner, ref.repo);
    return pz_pull_model(&o, &ref, stdout, path, n);
}

int pz_run_prepare(int argc, char **argv, char ***out_argv) {
    char path[PATH_MAX_LEN];
    if (argc < 3 || argv[2][0] == '-') {
        TN_LOG_ERR("run", "usage: pz run <id | owner/repo[:quant] | file.gguf> [flags]\n");
        return -1;
    }
    if (pz_model_target(argv[2], path, sizeof(path)) != 0) return -1;
    char **v = (char **)calloc((size_t)argc + 1, sizeof(char *));
    char *p  = strdup(path);
    if (!v || !p) {
        free(v);
        free(p);
        return -1;
    }
    v[0] = argv[0];
    v[1] = "--model";
    v[2] = p;
    for (int i = 3; i < argc; i++) v[i] = argv[i];
    *out_argv = v;
    return argc;
}

void pz_run_argv_free(char **v) {
    if (!v) return;
    free(v[2]);
    free(v);
}
