/*
 * tests/test_host_allowed_golden.c — api_host_allowed over 300,000 generated Host headers
 * (loopback names in any case, with and without ports, bracketed IPv6, malformed brackets, empty
 * parts, foreign names) against generated CORS configurations (disabled, no origins, "*",
 * origins with and without a port, trailing slashes, no scheme). Each host sits in a heap block
 * of exactly its length + NUL so a read past the end fails under ASan. The hash covers every
 * answer, recorded from the function before the origin comparison moved into a helper.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/config_endpoint.h"
#include "test_harness.h"

#define EXPECTED_HASH 0xd72b861785d1eb85ull
#define N_CASES 300000

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(uint64_t v) {
    for (int i = 0; i < 8; i++) {
        g_hash ^= (v >> (i * 8)) & 0xff;
        g_hash *= 0x100000001b3ull;
    }
}

static uint64_t g_rng = 0x6a09e667f3bcc909ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

static const char *const HOSTS[] = {
    "localhost",
    "LocalHost",
    "127.0.0.1",
    "[::1]",
    "[::1]:80",
    "localhost:8080",
    "127.0.0.1:1",
    "example.com",
    "Example.COM",
    "example.com:8080",
    "example.com:",
    "a:b:c",
    ":80",
    "[",
    "[::1",
    "[::1]x",
    "localhost.",
    "localhostx",
    "local",
    "",
    "pz.example.com:443",
    "[::2]:80",
};
static const char *const ORIGINS[] = {
    "http://example.com",
    "https://example.com:8080/",
    "http://example.com//",
    "*",
    "example.com",
    "http://",
    "http://LOCALHOST",
    "https://pz.example.com:443",
    "http://example.com:8080",
    "http://[::2]:80",
    "ftp://a:b:c",
    "http://:80",
    "://x",
};
#define N_HOSTS (sizeof(HOSTS) / sizeof(HOSTS[0]))
#define N_ORIGINS (sizeof(ORIGINS) / sizeof(ORIGINS[0]))

static void one_case(void) {
    const char *h = HOSTS[rnd(N_HOSTS)];
    size_t hl     = strlen(h);
    char *heap    = (char *)malloc(hl + 1);
    memcpy(heap, h, hl + 1);
    CorsConfig cc;
    memset(&cc, 0, sizeof cc);
    unsigned kind  = rnd(10);
    cc.enabled     = kind != 0;
    cc.num_origins = (int)rnd(4);
    for (int i = 0; i < cc.num_origins; i++) cc.origins[i] = (char *)ORIGINS[rnd(N_ORIGINS)];
    const CorsConfig *cp = kind == 1 ? NULL : &cc;
    mix((uint64_t)api_host_allowed(rnd(25) == 0 ? NULL : heap, cp));
    free(heap);
}

static void test_host_allowed_golden(void) {
    for (int i = 0; i < N_CASES; i++) one_case();
    printf("hash 0x%016llx\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "host decisions match the recorded hash");
}

int main(void) {
    printf("=== api_host_allowed golden ===\n");
    RUN_TEST(test_host_allowed_golden);
    TEST_SUMMARY();
}
