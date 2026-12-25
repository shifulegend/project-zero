/*
 * tests/test_tn_socket.c -- the platform socket layer (include/platform/tn_socket.h) over
 * loopback. The same file builds against the POSIX forwards and the Winsock implementation
 * (cross-built with MinGW-w64 and run under wine, tools/check_win32_cross.sh), so it asserts
 * behaviour: a listener binds loopback only once per port, an echo server returns exactly the
 * bytes sent (short reads and writes included), accept reports the peer address, a refused
 * connect fails cleanly, shutdown+close wakes a thread blocked in accept (the stop path of
 * api_server_stop), a send to a vanished peer is an error and not a signal, and a receive time
 * limit ends a read that gets no data.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifndef _WIN32
#include <fcntl.h>
#endif

#include "platform/tn_socket.h"
#include "platform/tn_sys.h"
#include "platform/tn_thread.h"
#include "test_harness.h"

#define PAYLOAD (256 * 1024)

/* Binds a listener on the first free loopback port of a small range; -1 when none is free. */
static int listen_any(tn_socket_t *out) {
    int base = 41000 + (int)(time(NULL) % 500);
    for (int port = base; port < base + 400; port++) {
        tn_socket_t s = tn_tcp_socket();
        if (s == TN_SOCKET_INVALID) return -1;
        tn_socket_set_reuseaddr(s);
        if (tn_socket_bind_ipv4(s, port, 1) == 0 && tn_socket_listen(s, 4) == 0) {
            *out = s;
            return port;
        }
        tn_socket_close(s);
    }
    return -1;
}

typedef struct {
    tn_socket_t listener;
    uint32_t peer;
    int echoed; /* bytes echoed back */
} Echo;

/* Accepts one connection and echoes everything until the client closes. */
static void *echo_fn(void *arg) {
    Echo *e       = (Echo *)arg;
    tn_socket_t c = tn_socket_accept(e->listener, &e->peer);
    char buf[4096];
    if (c == TN_SOCKET_INVALID) return NULL;
    for (;;) {
        long n = tn_recv(c, buf, sizeof buf);
        if (n <= 0) break;
        for (long off = 0; off < n;) {
            long w = tn_send(c, buf + off, (size_t)(n - off));
            if (w <= 0) {
                tn_socket_close(c);
                return NULL;
            }
            off += w;
            e->echoed += (int)w;
        }
    }
    tn_socket_close(c);
    return NULL;
}

static void test_net_init(void) {
    TEST_ASSERT_EQ(tn_net_init(), 0, "the network stack starts");
    TEST_ASSERT_EQ(tn_net_init(), 0, "starting it again is harmless");
    tn_net_ignore_sigpipe();
}

/* Sends PAYLOAD bytes in slices and reads each slice back before sending the next, so neither
 * side's buffer fills and stalls. Returns the bytes received (PAYLOAD when all came back). */
static int exchange(tn_socket_t c, const unsigned char *out, unsigned char *in) {
    int sent = 0, got = 0;
    while (sent < PAYLOAD) {
        int chunk = PAYLOAD - sent < 8192 ? PAYLOAD - sent : 8192;
        long w    = tn_send(c, out + sent, (size_t)chunk);
        if (w <= 0) return got;
        sent += (int)w;
        while (got < sent) {
            long r = tn_recv(c, in + got, (size_t)(sent - got));
            if (r <= 0) return got;
            got += (int)r;
        }
    }
    return got;
}

static void test_echo_and_peer(void) {
    Echo e;
    memset(&e, 0, sizeof e);
    int port = listen_any(&e.listener);
    TEST_ASSERT(port > 0, "a loopback listener binds");
    if (port <= 0) return;
    tn_thread_t th;
    TEST_ASSERT_EQ(tn_thread_create(&th, echo_fn, &e), 0, "echo thread starts");
    tn_socket_t c = tn_tcp_connect("127.0.0.1", port);
    TEST_ASSERT(c != TN_SOCKET_INVALID, "client connects");
    unsigned char *out = (unsigned char *)malloc(PAYLOAD), *in = (unsigned char *)malloc(PAYLOAD);
    for (int i = 0; i < PAYLOAD; i++) out[i] = (unsigned char)(i * 31 + i / 251);
    tn_socket_set_nodelay(c);
    TEST_ASSERT_EQ(exchange(c, out, in), PAYLOAD, "every byte comes back");
    TEST_ASSERT(memcmp(out, in, PAYLOAD) == 0, "the echoed bytes equal the sent bytes");
    tn_socket_close(c);
    tn_thread_join(th);
    unsigned char b[4];
    memcpy(b, &e.peer, 4);
    TEST_ASSERT(b[0] == 127 && b[1] == 0 && b[2] == 0 && b[3] == 1,
                "accept reports the peer as 127.0.0.1 in network order");
    tn_socket_close(e.listener);
    free(out);
    free(in);
}

static void test_bind_conflict_and_refused(void) {
    tn_socket_t a = TN_SOCKET_INVALID;
    int port      = listen_any(&a);
    TEST_ASSERT(port > 0, "first listener binds");
    if (port <= 0) return;
    tn_socket_t b = tn_tcp_socket();
    tn_socket_set_reuseaddr(b);
    TEST_ASSERT(tn_socket_bind_ipv4(b, port, 1) != 0, "a second bind of a live port fails");
    tn_socket_close(b);
    tn_socket_close(a);
    TEST_ASSERT(tn_tcp_connect("127.0.0.1", port) == TN_SOCKET_INVALID,
                "connect to a closed port fails");
    TEST_ASSERT(tn_tcp_connect("no-such-host.invalid", 80) == TN_SOCKET_INVALID,
                "connect to an unresolvable host fails");
}

typedef struct {
    tn_socket_t listener;
    int accepted; /* what accept returned: 1 = a socket, 0 = failure */
    int done;
} Waiter;

static void *accept_fn(void *arg) {
    Waiter *w     = (Waiter *)arg;
    tn_socket_t c = tn_socket_accept(w->listener, NULL);
    w->accepted   = (c != TN_SOCKET_INVALID);
    if (c != TN_SOCKET_INVALID) tn_socket_close(c);
    w->done = 1;
    return NULL;
}

static void test_shutdown_wakes_accept(void) {
    Waiter w;
    memset(&w, 0, sizeof w);
    int port = listen_any(&w.listener);
    TEST_ASSERT(port > 0, "listener binds");
    if (port <= 0) return;
    tn_thread_t th;
    tn_thread_create(&th, accept_fn, &w);
    tn_sleep_ms(200); /* let the thread block in accept() */
    tn_socket_shutdown(w.listener);
    tn_socket_close(w.listener);
    tn_thread_join(th); /* a hang here is the failure */
    TEST_ASSERT(w.done && !w.accepted, "shutdown + close wakes accept, which reports failure");
}

#ifndef _WIN32
static int is_cloexec(tn_socket_t s) {
    int fl = fcntl((int)s, F_GETFD, 0);
    return fl >= 0 && (fl & FD_CLOEXEC) != 0;
}

/* A child the server starts (an agent command, a catalogue `pz pull`) must not inherit the listener
 * or a client connection: it would hold the port and the connection open after the server closed
 * them. */
static void test_sockets_close_on_exec(void) {
    tn_socket_t l = TN_SOCKET_INVALID;
    int port      = listen_any(&l);
    TEST_ASSERT(port > 0, "listener binds");
    if (port <= 0) return;
    TEST_ASSERT(is_cloexec(l), "the listener is close-on-exec");
    tn_socket_t c = tn_tcp_connect("127.0.0.1", port);
    TEST_ASSERT(c != TN_SOCKET_INVALID && is_cloexec(c), "a connected client is close-on-exec");
    tn_socket_t a = tn_socket_accept(l, NULL);
    TEST_ASSERT(a != TN_SOCKET_INVALID && is_cloexec(a), "an accepted connection is close-on-exec");
    if (a != TN_SOCKET_INVALID) tn_socket_close(a);
    if (c != TN_SOCKET_INVALID) tn_socket_close(c);
    tn_socket_close(l);
}
#endif

typedef struct {
    tn_socket_t listener;
} Closer;

/* Accepts and immediately closes: the client's later sends hit a vanished peer. */
static void *close_fn(void *arg) {
    Closer *c     = (Closer *)arg;
    tn_socket_t s = tn_socket_accept(c->listener, NULL);
    if (s != TN_SOCKET_INVALID) tn_socket_close(s);
    return NULL;
}

static void test_send_to_closed_peer(void) {
    Closer cl;
    int port = listen_any(&cl.listener);
    TEST_ASSERT(port > 0, "listener binds");
    if (port <= 0) return;
    tn_net_ignore_sigpipe();
    tn_thread_t th;
    tn_thread_create(&th, close_fn, &cl);
    tn_socket_t c = tn_tcp_connect("127.0.0.1", port);
    TEST_ASSERT(c != TN_SOCKET_INVALID, "client connects");
    tn_thread_join(th);
    char buf[65536];
    memset(buf, 7, sizeof buf);
    int failed = 0;
    for (int i = 0; i < 200 && !failed; i++) failed = tn_send(c, buf, sizeof buf) < 0;
    TEST_ASSERT(failed, "sending to a closed peer returns an error and the process survives");
    tn_socket_close(c);
    tn_socket_close(cl.listener);
}

static void test_receive_timeout(void) {
    Echo e;
    memset(&e, 0, sizeof e);
    int port = listen_any(&e.listener);
    TEST_ASSERT(port > 0, "listener binds");
    if (port <= 0) return;
    tn_thread_t th;
    tn_thread_create(&th, echo_fn, &e);
    tn_socket_t c = tn_tcp_connect("127.0.0.1", port);
    TEST_ASSERT(c != TN_SOCKET_INVALID, "client connects");
    tn_socket_set_timeouts(c, 1);
    time_t t0 = time(NULL);
    char buf[16];
    long r = tn_recv(c, buf, sizeof buf); /* the echo server has nothing to send */
    TEST_ASSERT(r < 0, "a receive with no data fails when the time limit passes");
    TEST_ASSERT(time(NULL) - t0 <= 4, "and does so within a few seconds");
    tn_socket_close(c);
    tn_thread_join(th);
    tn_socket_close(e.listener);
}

int main(void) {
    printf("test_tn_socket\n");
    RUN_TEST(test_net_init);
    RUN_TEST(test_echo_and_peer);
    RUN_TEST(test_bind_conflict_and_refused);
    RUN_TEST(test_shutdown_wakes_accept);
    RUN_TEST(test_send_to_closed_peer);
    RUN_TEST(test_receive_timeout);
#ifndef _WIN32
    RUN_TEST(test_sockets_close_on_exec);
#endif
    TEST_SUMMARY();
}
