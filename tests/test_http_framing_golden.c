/*
 * tests/test_http_framing_golden.c -- http_scan_framing over generated header blocks: the request
 * line (present, missing, no newline), Content-Length lines in any case with valid, empty, signed,
 * overflowing, hex, padded and 64+ byte values, repeated equal and conflicting lengths,
 * Transfer-Encoding lines mentioning "chunked" in any case or only partly, lines of exactly the
 * name's length, CRLF and bare LF endings, a missing final newline, and blocks cut at every
 * length. The hash covers every HttpFraming field, recorded from the function before it was
 * split.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/http_headers.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x2ba58f9ca679c437ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static unsigned long long g_rng = 0x9e3779b97f4a7c15ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

static const char *const LINES[] = {
    "GET / HTTP/1.1",
    "Host: example",
    "Content-Length: 5",
    "content-length: 5",
    "CONTENT-LENGTH:5",
    "Content-Length: 6",
    "Content-Length:   12  ",
    "Content-Length: \t7\t",
    "Content-Length: ",
    "Content-Length:",
    "Content-Length: -1",
    "Content-Length: +5",
    "Content-Length: 12abc",
    "Content-Length: 1 2",
    "Content-Length: 0x10",
    "Content-Length: 18446744073709551615",
    "Content-Length: 18446744073709551616",
    "Content-Length: 99999999999999999999999999999999999999999999999999999999999999999",
    "Content-Length: 0",
    "Content-Length: 00000000000000000000000000000000000000000000000000000000000007",
    "Content-Length: 000000000000000000000000000000000000000000000000000000000000007",
    "Content-Length: 0000000000000000000000000000000000000000000000000000000000000007",
    "Content-Length: 00000000000000000000000000000000000000000000000000000000000000007",
    "Content-Lengths: 5",
    "X-Content-Length: 5",
    " Content-Length: 5",
    "Content-Length : 5",
    "Content-Lengt",
    "Transfer-Encoding: chunked",
    "transfer-encoding: CHUNKED",
    "Transfer-Encoding: gzip, chunked",
    "Transfer-Encoding: xchunkedx",
    "Transfer-Encoding: chunke",
    "Transfer-Encoding: identity",
    "Transfer-Encoding:",
    "Transfer-Encoding:chunked",
    "Transfer-Encoding",
    "Transfer-Encodings: chunked",
    "Content-Type: text/plain",
    "",
};
#define N_LINES ((int)(sizeof LINES / sizeof LINES[0]))

static void scan(const char *s, size_t len) {
    HttpFraming f;
    memset(&f, 0x5a, sizeof f); /* scan must overwrite every field */
    http_scan_framing(s, len, &f);
    mix(&f, sizeof f);
}

static void test_framing_golden(void) {
    char buf[2048];
    for (int it = 0; it < 6000; it++) {
        size_t n = 0;
        int k    = (int)rnd(7);
        for (int i = 0; i < k; i++) {
            const char *l = LINES[rnd(N_LINES)];
            size_t ll     = strlen(l);
            memcpy(buf + n, l, ll);
            n += ll;
            int ending = (int)rnd(8);
            if (ending == 0) continue;           /* no newline: lines run together */
            if (ending < 4) buf[n++] = '\r';
            buf[n++] = '\n';
        }
        buf[n] = '\0';
        scan(buf, n);
        if (n > 3) scan(buf, n - 1 - rnd(3)); /* cut inside the last line */
    }
    /* every prefix of one block of each kind */
    const char *blocks[] = {
        "POST / HTTP/1.1\r\nContent-Length: 42\r\nTransfer-Encoding: chunked\r\n",
        "POST / HTTP/1.1\nCONTENT-LENGTH: 7\ncontent-length: 7\nContent-Length: 8\n",
        "Transfer-Encoding: x\r\nContent-Length: 3",
    };
    for (int b = 0; b < 3; b++)
        for (size_t len = 0; len <= strlen(blocks[b]); len++) scan(blocks[b], len);
    if (getenv("HTTP_FRAMING_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "framing results match the recorded hash");
}

int main(void) {
    printf("=== http_scan_framing golden ===\n");
    RUN_TEST(test_framing_golden);
    TEST_SUMMARY();
}
