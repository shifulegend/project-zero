/*
 * tests/test_api_small_golden.c — small api helpers that were split to stay under the complexity
 * limits, driven through their public callers and hashed on exact output: the content type picked
 * by the --static-dir server (mime_for_path), \uXXXX decoding in json_parse_string_heap (hex4),
 * http_parse_content_length, and the "id" field of POST .../cancel (extract_id_field). Constants
 * were recorded from the code before the split. PZ_GOLDEN_PRINT=1 prints the current hashes.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include "api/api_server.h"
#include "api/cancel.h"
#include "api/http_headers.h"
#include "api/http_routes.h"
#include "api/json_scan.h"
#include "api/metrics.h"
#include "api/static_assets.h"
#include "test_harness.h"

static uint64_t g_hash;
static uint64_t g_rng;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static void mix_int(long long v) {
    mix(&v, sizeof v);
}
static void mix_str(const char *s) {
    mix(s, strlen(s) + 1);
}
static void start(void) {
    g_hash = 0xcbf29ce484222325ull;
    g_rng  = 0x77aa11ULL;
}
static uint32_t rnd(void) {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(g_rng >> 33);
}

/* Everything written to the write end of a socket pair before it was closed. */
static size_t drain(int rd, char *buf, size_t cap) {
    size_t n = 0;
    ssize_t r;
    while (n + 1 < cap && (r = read(rd, buf + n, cap - 1 - n)) > 0) n += (size_t)r;
    buf[n] = '\0';
    return n;
}

static uint64_t run_mime(void) {
    start();
    char dir[] = "/tmp/pz_static_golden_XXXXXX";
    if (!mkdtemp(dir)) return 0;
    static const char *files[] = {"index.html", "a.html", "b.js",    "c.css", "d.json", "e.svg",
                                  "f.png",      "g.ico",  "h.woff2", "i.txt", "noext",  "j.b.js",
                                  "k.HTML",     "l.",     ".js",     "m.jsx", "n.htm",  "o.pngx"};
    for (size_t i = 0; i < sizeof files / sizeof *files; i++) {
        char p[256];
        snprintf(p, sizeof p, "%s/%s", dir, files[i]);
        FILE *f = fopen(p, "wb");
        if (f) {
            fputs("body", f);
            fclose(f);
        }
    }
    ServerConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.ui.static_dir          = dir;
    static const char *paths[] = {"/",      "/a.html",    "/b.js",   "/c.css",   "/d.json",
                                  "/e.svg", "/f.png",     "/g.ico",  "/h.woff2", "/i.txt",
                                  "/noext", "/j.b.js",    "/k.HTML", "/l.",      "/.js",
                                  "/m.jsx", "/n.htm",     "/o.pngx", "/missing", "/assets/none.js",
                                  "/../x",  "/a/../b.js", "x"};
    for (size_t i = 0; i < sizeof paths / sizeof *paths; i++) {
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return 0;
        int st = static_assets_serve(sv[0], paths[i], &cfg, "X-Extra: 1\r\n");
        close(sv[0]);
        char buf[1024];
        drain(sv[1], buf, sizeof buf);
        close(sv[1]);
        mix_int(st);
        mix_str(buf);
    }
    char cmd[128];
    snprintf(cmd, sizeof cmd, "rm -rf %s", dir);
    if (system(cmd) != 0) return 0;
    return g_hash;
}

/* One character of a \u escape: a digit of a surrogate or ordinary code point, or noise. */
static char hex_char(int d) {
    static const char alpha[] = "0123456789abcdefABCDEFgG \\u\"xz-";
    static const char *surr[] = {"d83d", "DE00", "d800", "dc00", "0041", "00e9", "20ac"};
    if (rnd() % 3 == 0) return surr[rnd() % 7][d % 4];
    return alpha[rnd() % (sizeof alpha - 1)];
}

static uint64_t run_hex(void) {
    start();
    char body[64];
    for (int i = 0; i < 30000; i++) {
        size_t n   = 0;
        body[n++]  = '"';
        int pieces = 1 + (int)(rnd() % 3);
        for (int k = 0; k < pieces; k++) {
            body[n++]  = '\\';
            body[n++]  = 'u';
            int digits = (rnd() % 9 == 0) ? (int)(rnd() % 5) : 4;
            for (int d = 0; d < digits; d++) body[n++] = hex_char(d);
        }
        body[n++]     = '"';
        body[n]       = '\0';
        const char *p = body;
        char *out     = json_parse_string_heap(&p);
        mix_int(out != NULL);
        if (out) mix_str(out);
        mix_int((long long)(p - body));
        free(out);
    }
    return g_hash;
}

static uint64_t run_length(void) {
    start();
    static const char *vals[] = {"",
                                 " ",
                                 "0",
                                 "12",
                                 " 12",
                                 "12 ",
                                 "\t7\r\n",
                                 "-1",
                                 "+5",
                                 "abc",
                                 "12abc",
                                 "1 2",
                                 "18446744073709551615",
                                 "18446744073709551616",
                                 "99999999999999999999",
                                 "007",
                                 "1\r",
                                 "1\n",
                                 "1\rx",
                                 " \t 3 \t "};
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) {
        size_t out = 12345;
        mix_int(http_parse_content_length(vals[i], &out));
        mix_int((long long)out);
    }
    size_t out = 1;
    mix_int(http_parse_content_length(NULL, &out));
    mix_int(http_parse_content_length("1", NULL));
    return g_hash;
}

static uint64_t run_cancel(void) {
    start();
    static ApiContext ctx;
    memset(&ctx, 0, sizeof ctx);
    cancel_state_init(&ctx.cancel);
    metrics_init(&ctx.metrics);
    cancel_registry_begin(&ctx.cancel, "abc");
    cancel_registry_begin(&ctx.cancel, "chatcmpl-1234567890123456789012345678");
    static const char *bodies[] = {"{\"id\":\"abc\"}",
                                   "{\"id\": \"abc\"}",
                                   "{ \"id\" :\t\"abc\" }",
                                   "{\"id\":abc}",
                                   "{\"id\":\"\"}",
                                   "{\"id\"}",
                                   "{}",
                                   "",
                                   "{\"x\":\"id\"}",
                                   "id",
                                   "{\"id\":\"abc",
                                   "{\"id\":\"nope\"}",
                                   "{\"id\":\"chatcmpl-1234567890123456789012345678\"}",
                                   "{\"id\":\"chatcmpl-12345678901234567890123\"}",
                                   "{\"other\":1,\"id\":\"abc\"}",
                                   "{\"id\":\"a\\\"bc\"}",
                                   "\"id\":\"abc\"",
                                   "{\"id\":1}",
                                   "{\"id\":null,\"id\":\"abc\"}"};
    for (size_t i = 0; i < sizeof bodies / sizeof *bodies; i++) {
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return 0;
        http_handle_cancel(sv[0], bodies[i], strlen(bodies[i]), &ctx, NULL);
        close(sv[0]);
        char buf[1024];
        drain(sv[1], buf, sizeof buf);
        close(sv[1]);
        /* Date-like or timing lines, if any, would break the hash: keep only the status line. */
        const char *eol = strstr(buf, "\r\n");
        if (eol) buf[eol - buf] = '\0';
        mix_str(buf);
        const char *body = strstr(buf + (eol ? strlen(buf) : 0), "{");
        (void)body;
    }
    cancel_state_destroy(&ctx.cancel);
    return g_hash;
}

static void check(const char *name, uint64_t got, uint64_t want) {
    if (getenv("PZ_GOLDEN_PRINT")) {
        printf("%s 0x%016llxULL\n", name, (unsigned long long)got);
        return;
    }
    TEST_ASSERT(got == want, name);
}

int main(void) {
    check("mime", run_mime(), 0xbd7158c324a4ae71ULL);
    check("hex4", run_hex(), 0x00b17890d11f987cULL);
    check("content_length", run_length(), 0x4ec288586b4af6b2ULL);
    check("cancel_id", run_cancel(), 0x0c7a2b5ae9c760fcULL);
    TEST_SUMMARY();
}
