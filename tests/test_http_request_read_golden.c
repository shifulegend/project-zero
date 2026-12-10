/*
 * tests/test_http_request_read_golden.c -- http_request_read over a socket pair for generated
 * requests: GET / POST with CRLF or bare-LF header ends, Content-Length present, absent, equal
 * duplicates, conflicting duplicates, bad (letters, sign, exponent, empty, huge, over-long),
 * bodies shorter, equal to and longer than declared, sizes around the 8 KiB receive buffer and its
 * growth, Transfer-Encoding in several spellings, mixed-case header names, a missing blank line,
 * an immediate close, and a body of exactly the 8 MiB limit (the growth step refuses it). The hash
 * covers the return code, the error text, the length and every byte read, recorded from the reader
 * before it was split into steps. Print it with HTTP_READ_GOLDEN_PRINT=1.
 */
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "api/http_request.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x89357b344eee9769ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

typedef struct {
    int fd;
    const char *data;
    size_t len;
} Feed;

static void *feed_thread(void *arg) {
    Feed *f    = (Feed *)arg;
    size_t off = 0;
    while (off < f->len) {
        ssize_t n = send(f->fd, f->data + off, f->len - off, MSG_NOSIGNAL);
        if (n <= 0) break;
        off += (size_t)n;
    }
    shutdown(f->fd, SHUT_WR);
    return NULL;
}

/* Hash what http_request_read returns on `sv[0]`. */
static void hash_read(int fd) {
    char *buf       = NULL;
    size_t got      = 0;
    const char *err = NULL;
    int rc          = http_request_read(fd, &buf, &got, &err);
    mix(&rc, sizeof rc);
    if (rc > 0) mix(err, strlen(err) + 1);
    if (rc == 0) {
        mix(&got, sizeof got);
        mix(buf, got);
        free(buf);
    }
}

/* Feed `data` through a socket pair and hash what http_request_read returns. Small payloads are
 * queued before the read starts, so every recv sees all of it and the result is deterministic;
 * large ones (more than the socket buffer holds) are fed by a thread. */
static void read_case(const char *data, size_t len) {
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return;
    Feed f = {sv[1], data, len};
    pthread_t th;
    int room     = 0; /* what the kernel really queues: macOS keeps 8 KiB unless asked for more */
    socklen_t rl = sizeof room;
    int want     = 1 << 20;
    setsockopt(sv[1], SOL_SOCKET, SO_SNDBUF, &want, sizeof want);
    setsockopt(sv[0], SOL_SOCKET, SO_RCVBUF, &want, sizeof want);
    if (getsockopt(sv[1], SOL_SOCKET, SO_SNDBUF, &room, &rl) != 0) room = 0;
    int threaded = len > 60000 || (int)len + 64 > room / 2;
    if (threaded)
        pthread_create(&th, NULL, feed_thread, &f);
    else
        feed_thread(&f);
    hash_read(sv[0]);
    close(sv[0]); /* unblocks a feeder still writing */
    if (threaded) pthread_join(th, NULL);
    close(sv[1]);
}

static void read_str(const char *s) {
    read_case(s, strlen(s));
}

static const char *const ENDS[]   = {"\r\n\r\n", "\n\n", "\r\n"};
static const char *const CLS[]    = {"",
                                     "Content-Length: 5\r\n",
                                     "content-length:5\r\n",
                                     "CONTENT-LENGTH: 0\r\n",
                                     "Content-Length: 5\r\nContent-Length: 5\r\n",
                                     "Content-Length: 5\r\nContent-Length: 6\r\n",
                                     "Content-Length: abc\r\n",
                                     "Content-Length: -1\r\n",
                                     "Content-Length: 1e3\r\n",
                                     "Content-Length:\r\n",
                                     "Content-Length: 99999999999999999999\r\n",
                                     "Content-Length: 8388608\r\n",
                                     "Content-Length: 8388609\r\n",
                                     "Content-Length: 12 \r\n",
                                     "Transfer-Encoding: chunked\r\n",
                                     "transfer-encoding: gzip\r\n",
                                     "Transfer-Encoding: chunked\r\nContent-Length: 5\r\n",
                                     "X-Content-Length: 5\r\n"};
static const char *const BODIES[] = {"", "hello", "hello world and more", "he"};

#define COUNT(a) (sizeof(a) / sizeof *(a))

static void small_bodies(const char *method, size_t c, size_t e) {
    char req[500];
    for (size_t b = 0; b < COUNT(BODIES); b++) {
        snprintf(req, sizeof req, "%s /v1/x HTTP/1.1\r\nHost: a\r\n%s%s%s", method, CLS[c], ENDS[e],
                 BODIES[b]);
        read_str(req);
    }
}

static void small_cases(void) {
    for (size_t m = 0; m < 2; m++)
        for (size_t c = 0; c < COUNT(CLS); c++)
            for (size_t e = 0; e < COUNT(ENDS); e++) small_bodies(m ? "POST" : "GET", c, e);
}

static void sized_body(size_t body, size_t declared, int with_length) {
    size_t cap = body + 200;
    char *req  = (char *)malloc(cap);
    int n      = snprintf(req, cap, "POST /v1/chat HTTP/1.1\r\nHost: a\r\n");
    if (with_length) n += snprintf(req + n, cap - (size_t)n, "Content-Length: %zu\r\n", declared);
    n += snprintf(req + n, cap - (size_t)n, "\r\n");
    memset(req + n, 'b', body);
    read_case(req, (size_t)n + body);
    free(req);
}

static void body_sizes(void) {
    static const size_t SIZES[] = {0,    1,    1000, 7000,  8000,  8190,  8191,
                                   8192, 8193, 9000, 16000, 16384, 20000, 70000};
    for (size_t i = 0; i < COUNT(SIZES); i++) {
        sized_body(SIZES[i], SIZES[i], 1);     /* exact */
        sized_body(SIZES[i], SIZES[i] + 7, 1); /* short of the declared length */
        sized_body(SIZES[i] + 9, SIZES[i], 1); /* longer than declared */
        sized_body(SIZES[i], 0, 0);            /* no Content-Length */
    }
}

/* A request whose declared end falls one byte before, on and after the 8191 bytes the first recv
 * can take, followed by more bytes: only a reader that stops exactly at the declared end leaves
 * them unread. */
static void boundary_case(const char *end, int delta) {
    char *req  = (char *)malloc(9000);
    size_t pre = (size_t)snprintf(req, 200, "POST /v1 HTTP/1.1\r\nContent-Length: 0000\r\n%s", end);
    size_t hdr = pre;
    size_t cl  = (size_t)(8192 + delta) - hdr;
    pre = (size_t)snprintf(req, 200, "POST /v1 HTTP/1.1\r\nContent-Length: %04zu\r\n%s", cl, end);
    memset(req + pre, 'q', cl);
    memcpy(req + pre + cl, "TRAILER-TRAILER-TRAILER", 24);
    read_case(req, pre + cl + 24);
    free(req);
}

static void boundary_cases(void) {
    for (int d = -2; d <= 2; d++) {
        boundary_case("\r\n", d);
        boundary_case("\n", d);
    }
}

static void odd_cases(void) {
    read_str("");
    read_str("G");
    read_str("GET / HTTP/1.1\r\nHost: a");
    read_str("GET / HTTP/1.1\r\nHost: a\r\n\r");
    read_str("POST / HTTP/1.1\r\nContent-Length: 3\r\n\r\nab");
    read_str("POST / HTTP/1.1\r\nContent-Length: 3\r\n\n\nabc");
    read_str("\r\n\r\nContent-Length: 4\r\n\r\nabcd");
    char *big = (char *)malloc((size_t)HTTP_MAX_BODY_BYTES + 8000);
    int n =
        snprintf(big, 100, "POST /v1 HTTP/1.1\r\nContent-Length: %d\r\n\r\n", HTTP_MAX_BODY_BYTES);
    memset(big + n, 'x', (size_t)HTTP_MAX_BODY_BYTES + 7000);
    read_case(big, (size_t)n + (size_t)HTTP_MAX_BODY_BYTES + 7000);
    free(big);
}

static void test_request_read_golden(void) {
    signal(SIGPIPE, SIG_IGN);
    small_cases();
    body_sizes();
    boundary_cases();
    odd_cases();
    if (getenv("HTTP_READ_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "request reads match the recorded hash");
}

int main(void) {
    printf("=== http_request_read golden ===\n");
    RUN_TEST(test_request_read_golden);
    TEST_SUMMARY();
}
