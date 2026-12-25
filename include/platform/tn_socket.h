#ifndef TN_PLATFORM_TN_SOCKET_H
#define TN_PLATFORM_TN_SOCKET_H

/*
 * TCP sockets behind one small interface (2026-12-24, Windows port phase 2, issue #92).
 *
 * POSIX (src/platform/posix/tn_socket.c): every function is the one socket call it is named
 * after, with the arguments the call sites used inline before. Windows (src/platform/win32/
 * tn_socket.c): Winsock2 (WSAStartup, closesocket, recv/send). A socket is a plain int on both:
 * a Winsock SOCKET is a kernel handle whose value fits 32 bits (Microsoft documents handles as
 * 32-bit significant on 64-bit Windows), and the code that stores it (ApiContext.server_fd, the
 * RPC fds) keeps its `int` fields. -1 is the invalid socket.
 *
 * IPv4 only, as the call sites are. Functions return 0 on success, non-zero on failure unless
 * the comment says otherwise.
 */

#include <stddef.h>
#include <stdint.h>

#include "platform/tn_os.h"

typedef int tn_socket_t;
#define TN_SOCKET_INVALID (-1)

/** Starts the network stack (Windows: WSAStartup, once); POSIX: nothing to do. 0 = ready. */
int tn_net_init(void);
/** A peer that disconnects mid-write must not kill the process (POSIX: SIGPIPE ignored). */
void tn_net_ignore_sigpipe(void);

/** A new TCP socket, or TN_SOCKET_INVALID. */
tn_socket_t tn_tcp_socket(void);
void tn_socket_close(tn_socket_t s);
/** Wakes a thread blocked in accept()/recv() on `s` (both directions shut down). */
void tn_socket_shutdown(tn_socket_t s);

/** Best-effort option setters (the result of the call is not reported). */
void tn_socket_set_reuseaddr(tn_socket_t s);
void tn_socket_set_nodelay(tn_socket_t s);
/** Receive and send time limit in seconds; 0 leaves the socket blocking without limit. */
void tn_socket_set_timeouts(tn_socket_t s, int seconds);

/** Binds to 127.0.0.1 (loopback_only) or every interface, on `port`. */
int tn_socket_bind_ipv4(tn_socket_t s, int port, int loopback_only);
int tn_socket_listen(tn_socket_t s, int backlog);
/**
 * Accepts one connection. `peer_ipv4` (may be NULL) receives the peer address in network byte
 * order. Returns the new socket, or TN_SOCKET_INVALID (interrupted, shut down, failed).
 */
tn_socket_t tn_socket_accept(tn_socket_t listener, uint32_t *peer_ipv4);
/** Resolves `host` (name or dotted quad) and connects; TN_SOCKET_INVALID on any failure. */
tn_socket_t tn_tcp_connect(const char *host, int port);

/** send(): bytes sent (may be fewer than `len`) or < 0; a closed peer is an error, not a signal. */
long tn_send(tn_socket_t s, const void *buf, size_t len);
/**
 * Writes to a connection descriptor the way the HTTP layer always has: POSIX write() (so a pipe
 * or socketpair works too, which the tests rely on), Windows send(). Bytes written or < 0.
 */
long tn_socket_write(tn_socket_t s, const void *buf, size_t len);
/** recv(): at most `len` bytes; 0 = peer closed, < 0 = error. */
long tn_recv(tn_socket_t s, void *buf, size_t len);

#endif /* TN_PLATFORM_TN_SOCKET_H */
