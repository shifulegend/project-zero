/*
 * Phase 22.2 — src/api/static_assets.c
 * See include/api/static_assets.h for responsibility.
 */

#include "api/static_assets.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "api/http_status.h"
#include "api/net_io.h"
#include "api/webui_bundle.h"

static const struct {
    const char *ext;
    const char *mime;
} MIME_TYPES[] = {
    {".html", "text/html"},       {".js", "application/javascript"},
    {".css", "text/css"},         {".json", "application/json"},
    {".svg", "image/svg+xml"},    {".png", "image/png"},
    {".ico", "image/x-icon"},     {".woff2", "font/woff2"},
};

static const char *mime_for_path(const char *path) {
    if (strcmp(path, "/") == 0) return "text/html";
    const char *dot = strrchr(path, '.');
    if (!dot) return "application/octet-stream";
    for (size_t i = 0; i < sizeof MIME_TYPES / sizeof MIME_TYPES[0]; i++)
        if (strcmp(dot, MIME_TYPES[i].ext) == 0) return MIME_TYPES[i].mime;
    return "application/octet-stream";
}

static int is_asset_path(const char *path) {
    return strncmp(path, "/assets/", 8) == 0;
}

/* Rejects any request path that could escape static_dir once concatenated:
 * a literal ".." path segment (checked component-wise, not substring search,
 * so a legitimate filename like "foo..bar" isn't blocked) or a path that
 * doesn't start with '/'. http_server.c does no other decoding of req.path,
 * so this alone closes the traversal in serve_from_disk() below. */
int static_assets_path_is_safe(const char *path) {
    if (path[0] != '/') return 0;
    const char *p = path;
    while (*p) {
        const char *seg_end = strchr(p, '/');
        size_t seg_len      = seg_end ? (size_t)(seg_end - p) : strlen(p);
        if (seg_len == 2 && p[0] == '.' && p[1] == '.') return 0;
        if (!seg_end) break;
        p = seg_end + 1;
    }
    return 1;
}

static void write_headers(int fd, int status, const char *mime_type, size_t body_len,
                          const char *extra_headers) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
                     "HTTP/1.1 %d %s\r\n"
                     "Content-Type: %s\r\n"
                     "Content-Length: %zu\r\n"
                     "Connection: close\r\n"
                     "%s"
                     "\r\n",
                     status, status == HTTP_OK ? "OK" : "Not Found", mime_type, body_len,
                     extra_headers ? extra_headers : "");
    if (n > 0) (void)net_write_all(fd, hdr, (size_t)n); /* peer gone: the body write fails too */
}

static void serve_404(int fd, const char *extra_headers) {
    const char *body = "Not found";
    write_headers(fd, HTTP_NOT_FOUND, "text/plain", strlen(body), extra_headers);
    (void)net_write_all(fd, body, strlen(body));
}

/* ── Disk mode (--static-dir) ─────────────────────────────────────────────── */

static int serve_from_disk(int fd, const char *static_dir, const char *path,
                           const char *extra_headers) {
    char fs_path[1024];
    if (!static_assets_path_is_safe(path)) {
        serve_404(fd, extra_headers);
        return HTTP_NOT_FOUND;
    }
    if (strcmp(path, "/") == 0) {
        snprintf(fs_path, sizeof(fs_path), "%s/index.html", static_dir);
    } else {
        snprintf(fs_path, sizeof(fs_path), "%s%s", static_dir, path);
    }

    FILE *f = fopen(fs_path, "rb");
    if (!f && !is_asset_path(path)) {
        /* SPA fallback: unknown top-level route -> index.html */
        snprintf(fs_path, sizeof(fs_path), "%s/index.html", static_dir);
        f = fopen(fs_path, "rb");
    }
    if (!f) {
        serve_404(fd, extra_headers);
        return HTTP_NOT_FOUND;
    }

    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (size < 0) {
        fclose(f);
        serve_404(fd, extra_headers);
        return HTTP_NOT_FOUND;
    }

    char *buf = (char *)malloc((size_t)size);
    if (!buf) {
        fclose(f);
        serve_404(fd, extra_headers);
        return HTTP_NOT_FOUND;
    }
    size_t nread = fread(buf, 1, (size_t)size, f);
    fclose(f);

    write_headers(fd, HTTP_OK, mime_for_path(fs_path), nread, extra_headers);
    (void)net_write_all(fd, buf, nread);
    free(buf);
    return HTTP_OK;
}

/* ── Embedded-bundle mode (default) ──────────────────────────────────────── */

static const WebuiAsset *find_asset(const WebuiAsset *assets, size_t count, const char *path) {
    for (size_t i = 0; i < count; i++) {
        if (strcmp(assets[i].path, path) == 0) return &assets[i];
    }
    return NULL;
}

const WebuiAsset *static_assets_find_in(const WebuiAsset *assets, size_t count, const char *path) {
    const WebuiAsset *asset = find_asset(assets, count, path);
    if (!asset && !is_asset_path(path)) {
        asset = find_asset(assets, count, "/"); /* SPA fallback for unknown top-level routes */
    }
    return asset;
}

static int serve_from_bundle(int fd, const char *path, const char *extra_headers) {
    const WebuiAsset *asset = static_assets_find_in(g_webui_assets, g_webui_assets_count, path);
    if (!asset) {
        serve_404(fd, extra_headers);
        return HTTP_NOT_FOUND;
    }
    write_headers(fd, HTTP_OK, asset->mime_type, asset->len, extra_headers);
    (void)net_write_all(fd, asset->data, asset->len);
    return HTTP_OK;
}

/* ── Public API ───────────────────────────────────────────────────────────── */

int static_assets_serve(int fd, const char *path, const ServerConfig *cfg,
                        const char *extra_headers) {
    if (cfg && cfg->ui.static_dir) {
        return serve_from_disk(fd, cfg->ui.static_dir, path, extra_headers);
    }
    return serve_from_bundle(fd, path, extra_headers);
}
