#include "platform/tn_socket.h"

#if TN_WIN32

#include <stdio.h>
#include <string.h>
#include <winsock2.h>
#include <ws2tcpip.h>

/* A Winsock handle in the int the rest of the code stores; INVALID_SOCKET maps to -1. */
static tn_socket_t to_tn(SOCKET s) {
    return s == INVALID_SOCKET ? TN_SOCKET_INVALID : (tn_socket_t)s;
}
static SOCKET to_ws(tn_socket_t s) {
    return s < 0 ? INVALID_SOCKET : (SOCKET)s;
}

/* WSAStartup is reference-counted by Windows, so calling it again is harmless and needs no
 * process-wide flag (the count is released when the process exits). */
int tn_net_init(void) {
    WSADATA wd;
    return WSAStartup(MAKEWORD(2, 2), &wd) == 0 ? 0 : -1;
}

/* Windows has no SIGPIPE: a send to a closed peer returns an error. */
void tn_net_ignore_sigpipe(void) {}

tn_socket_t tn_tcp_socket(void) {
    if (tn_net_init() != 0) return TN_SOCKET_INVALID;
    return to_tn(socket(AF_INET, SOCK_STREAM, 0));
}

void tn_socket_close(tn_socket_t s) {
    closesocket(to_ws(s));
}

void tn_socket_shutdown(tn_socket_t s) {
    shutdown(to_ws(s), SD_BOTH);
}

void tn_socket_set_reuseaddr(tn_socket_t s) {
    /* SO_REUSEADDR on Windows would let a second process steal the port; the default (a port in
     * TIME_WAIT can be rebound) is what POSIX's option gives, so nothing is set. */
    (void)s;
}

void tn_socket_set_nodelay(tn_socket_t s) {
    BOOL one = TRUE;
    setsockopt(to_ws(s), IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof(one));
}

void tn_socket_set_timeouts(tn_socket_t s, int seconds) {
    if (seconds <= 0) return;
    DWORD ms = (DWORD)seconds * 1000u; /* Winsock takes milliseconds in a DWORD */
    setsockopt(to_ws(s), SOL_SOCKET, SO_RCVTIMEO, (const char *)&ms, sizeof(ms));
    setsockopt(to_ws(s), SOL_SOCKET, SO_SNDTIMEO, (const char *)&ms, sizeof(ms));
}

int tn_socket_bind_ipv4(tn_socket_t s, int port, int loopback_only) {
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family      = AF_INET;
    a.sin_port        = htons((unsigned short)port);
    a.sin_addr.s_addr = htonl(loopback_only ? INADDR_LOOPBACK : INADDR_ANY);
    return bind(to_ws(s), (struct sockaddr *)&a, sizeof(a)) == SOCKET_ERROR ? -1 : 0;
}

int tn_socket_listen(tn_socket_t s, int backlog) {
    return listen(to_ws(s), backlog) == SOCKET_ERROR ? -1 : 0;
}

tn_socket_t tn_socket_accept(tn_socket_t listener, uint32_t *peer_ipv4) {
    struct sockaddr_in peer;
    int len  = (int)sizeof(peer);
    SOCKET c = accept(to_ws(listener), peer_ipv4 ? (struct sockaddr *)&peer : NULL,
                      peer_ipv4 ? &len : NULL);
    if (c != INVALID_SOCKET && peer_ipv4) *peer_ipv4 = peer.sin_addr.s_addr;
    return to_tn(c);
}

tn_socket_t tn_tcp_connect(const char *host, int port) {
    if (tn_net_init() != 0) return TN_SOCKET_INVALID;
    char ps[16];
    snprintf(ps, sizeof(ps), "%d", port);
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, ps, &hints, &res) != 0 || !res) return TN_SOCKET_INVALID;
    SOCKET fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd != INVALID_SOCKET && connect(fd, res->ai_addr, (int)res->ai_addrlen) != 0) {
        closesocket(fd);
        fd = INVALID_SOCKET;
    }
    freeaddrinfo(res);
    return to_tn(fd);
}

long tn_send(tn_socket_t s, const void *buf, size_t len) {
    int n = send(to_ws(s), (const char *)buf, (int)(len > 0x40000000u ? 0x40000000u : len), 0);
    return n == SOCKET_ERROR ? -1 : (long)n;
}

long tn_socket_write(tn_socket_t s, const void *buf, size_t len) {
    return tn_send(s, buf, len); /* a Winsock SOCKET is not a CRT descriptor: send() is the write */
}

long tn_recv(tn_socket_t s, void *buf, size_t len) {
    int n = recv(to_ws(s), (char *)buf, (int)(len > 0x40000000u ? 0x40000000u : len), 0);
    return n == SOCKET_ERROR ? -1 : (long)n;
}

#else  /* a translation unit may not be empty (-Wpedantic) */
typedef int tn_win32_socket_unused;
#endif /* TN_WIN32 */
