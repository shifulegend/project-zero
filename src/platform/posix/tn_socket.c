#include "platform/tn_socket.h"

#if TN_POSIX

#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdio.h>
#include <fcntl.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

int tn_net_init(void) {
    return 0;
}

void tn_net_ignore_sigpipe(void) {
    signal(SIGPIPE, SIG_IGN);
}

/* 2026-12-25: a child process (agent commands, the catalogue's `pz pull`) must not inherit the
 * listener or a client connection: it would keep both open after the server closed them, and keep
 * the port bound after the server exited. Set on every socket this layer hands out. */
static int cloexec(int fd) {
    if (fd >= 0) fcntl(fd, F_SETFD, fcntl(fd, F_GETFD, 0) | FD_CLOEXEC);
    return fd;
}

tn_socket_t tn_tcp_socket(void) {
    return cloexec(socket(AF_INET, SOCK_STREAM, 0));
}

void tn_socket_close(tn_socket_t s) {
    close(s);
}

void tn_socket_shutdown(tn_socket_t s) {
    shutdown(s, SHUT_RDWR);
}

void tn_socket_set_reuseaddr(tn_socket_t s) {
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
}

void tn_socket_set_nodelay(tn_socket_t s) {
    int one = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

void tn_socket_set_timeouts(tn_socket_t s, int seconds) {
    if (seconds <= 0) return;
    struct timeval tv;
    tv.tv_sec  = seconds;
    tv.tv_usec = 0;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

int tn_socket_bind_ipv4(tn_socket_t s, int port, int loopback_only) {
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family      = AF_INET;
    a.sin_port        = htons((uint16_t)port);
    a.sin_addr.s_addr = htonl(loopback_only ? INADDR_LOOPBACK : INADDR_ANY);
    return bind(s, (struct sockaddr *)&a, sizeof(a)) < 0 ? -1 : 0;
}

int tn_socket_listen(tn_socket_t s, int backlog) {
    return listen(s, backlog) < 0 ? -1 : 0;
}

tn_socket_t tn_socket_accept(tn_socket_t listener, uint32_t *peer_ipv4) {
    if (!peer_ipv4) return cloexec(accept(listener, NULL, NULL));
    struct sockaddr_in peer;
    socklen_t len = sizeof(peer);
    int c         = accept(listener, (struct sockaddr *)&peer, &len);
    if (c >= 0) *peer_ipv4 = peer.sin_addr.s_addr;
    return cloexec(c);
}

tn_socket_t tn_tcp_connect(const char *host, int port) {
    char ps[16];
    snprintf(ps, sizeof(ps), "%d", port);
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, ps, &hints, &res) != 0 || !res) return TN_SOCKET_INVALID;
    int fd = cloexec(socket(res->ai_family, res->ai_socktype, res->ai_protocol));
    if (fd >= 0 && connect(fd, res->ai_addr, res->ai_addrlen) != 0) {
        close(fd);
        fd = TN_SOCKET_INVALID;
    }
    freeaddrinfo(res);
    return fd;
}

long tn_send(tn_socket_t s, const void *buf, size_t len) {
    return (long)send(s, buf, len, MSG_NOSIGNAL);
}

long tn_socket_write(tn_socket_t s, const void *buf, size_t len) {
    return (long)write(s, buf, len);
}

long tn_recv(tn_socket_t s, void *buf, size_t len) {
    return (long)recv(s, buf, len, 0);
}

#else  /* a translation unit may not be empty (-Wpedantic) */
typedef int tn_posix_socket_unused;
#endif /* TN_POSIX */
