/*
 * cli/model_list.c — see cli/model_list.h.
 */
#include "cli/model_list.h"

#include <stdlib.h>
#include <string.h>

#include "cli/model_catalog.h"
#include "cli/model_ref.h"
#include "core/gguf_reader.h"
#include "core/log.h"
#include "memory/mapped_file.h"
#include "platform/tn_fs.h"

#define LIST_MAX 256
#define LIST_DEPTH 2

typedef struct {
    char name[1024]; /* path below the models folder */
    long long bytes;
    char arch[64];
    int partial; /* an unfinished download (*.gguf.part) */
} Listed;

/* The architecture a GGUF file's header names; "unreadable" when it is not a valid GGUF. */
static void read_arch(const char *path, char *arch, size_t cap) {
    MappedFile mf;
    GGUFHeader *hdr = (GGUFHeader *)calloc(1, sizeof(*hdr));
    snprintf(arch, cap, "unreadable");
    if (hdr && mapped_file_open_lazy(&mf, path) == TN_OK) {
        if (gguf_read_header(hdr, mf.data, mf.size) == TN_OK) {
            snprintf(arch, cap, "%s", hdr->arch[0] ? hdr->arch : "unknown");
            gguf_header_free(hdr);
        }
        mapped_file_close(&mf);
    }
    free(hdr);
}

static int is_part_name(const char *name) {
    size_t n = strlen(name);
    return n > 10 && strcmp(name + n - 10, ".gguf.part") == 0 && name[0] != '.';
}

static void add_file(const char *path, const char *rel, long long bytes, Listed *v, int *n) {
    int part = is_part_name(rel);
    if (*n >= LIST_MAX ||
        (!part && !pz_gguf_name_ok(strrchr(rel, '/') ? strrchr(rel, '/') + 1 : rel)))
        return;
    Listed *l = &v[(*n)++];
    memset(l, 0, sizeof(*l));
    (void)pz_cat3(l->name, sizeof(l->name), rel, "", "");
    l->bytes   = bytes;
    l->partial = part;
    if (part)
        snprintf(l->arch, sizeof(l->arch), "-");
    else
        read_arch(path, l->arch, sizeof(l->arch));
}

static void scan_dir(const char *dir, const char *prefix, int depth, Listed *v, int *n);

static void visit(const char *dir, const char *prefix, const char *name, int depth, Listed *v,
                  int *n) {
    char path[1024], rel[1024];
    tn_fs_stat_t st;
    if (pz_cat3(path, sizeof(path), dir, "/", name) != 0) return;
    if (pz_cat3(rel, sizeof(rel), prefix, name, "") != 0) return;
    if (tn_fs_stat(path, &st) != 0) return;
    if (st.is_file) {
        add_file(path, rel, st.size, v, n);
    } else if (st.is_dir && depth < LIST_DEPTH) {
        char sub[1024];
        if (pz_cat3(sub, sizeof(sub), rel, "/", "") == 0) scan_dir(path, sub, depth + 1, v, n);
    }
}

static void scan_dir(const char *dir, const char *prefix, int depth, Listed *v, int *n) {
    tn_dir_t *d = tn_dir_open(dir);
    if (!d) return;
    const char *name;
    while ((name = tn_dir_next(d)) != NULL)
        if (name[0] != '.') visit(dir, prefix, name, depth, v, n);
    tn_dir_close(d);
}

static int by_name(const void *a, const void *b) {
    return strcmp(((const Listed *)a)->name, ((const Listed *)b)->name);
}

static void print_size(FILE *out, long long bytes) {
    if (bytes >= 1000000000LL)
        fprintf(out, "%6.1f GB", (double)bytes / 1e9);
    else
        fprintf(out, "%6.1f MB", (double)bytes / 1e6);
}

static void print_rows(const Listed *v, int n, FILE *out) {
    int w = 5;
    for (int i = 0; i < n; i++)
        if ((int)strlen(v[i].name) > w) w = (int)strlen(v[i].name);
    fprintf(out, "%-*s  %9s  %s\n", w, "MODEL", "SIZE", "ARCH");
    for (int i = 0; i < n; i++) {
        fprintf(out, "%-*s  ", w, v[i].name);
        print_size(out, v[i].bytes);
        fprintf(out, "  %s%s\n", v[i].arch, v[i].partial ? " (unfinished download)" : "");
    }
}

int pz_models_list(const char *models_dir, FILE *out) {
    Listed *v = (Listed *)calloc(LIST_MAX, sizeof(*v));
    if (!v) return -1;
    int n = 0;
    scan_dir(models_dir, "", 0, v, &n);
    if (n == 0) {
        fprintf(out, "No models yet. See `pz catalog`, then `pz pull <id>` "
                     "(or owner/repo[:quant]).\n");
    } else {
        qsort(v, (size_t)n, sizeof(*v), by_name);
        print_rows(v, n, out);
    }
    free(v);
    return n;
}

int pz_list_command(int argc, char **argv) {
    char dir[1024];
    if (argc != 1) {
        (void)argv;
        TN_LOG_ERR("list", "usage: pz list (shows the models in the models folder)\n");
        return 2;
    }
    if (pz_models_dir(dir, sizeof(dir)) != 0) {
        TN_LOG_ERR("list", "Cannot find a home folder to keep models in.\n");
        return 1;
    }
    return pz_models_list(dir, stdout) < 0 ? 1 : 0;
}
