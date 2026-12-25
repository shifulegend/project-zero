#include "distributed/tensor_rpc.h"

#include <stdio.h>
#include <string.h>

#include "platform/tn_socket.h"

static int send_all(int fd, const void *buf, size_t len) {
    const char *p = (const char *)buf;
    while (len > 0) {
        long n = tn_send(fd, p, len);
        if (n <= 0) return -1;
        p += n;
        len -= (size_t)n;
    }
    return 0;
}

static int recv_all(int fd, void *buf, size_t len) {
    char *p = (char *)buf;
    while (len > 0) {
        long n = tn_recv(fd, p, len);
        if (n <= 0) return -1;
        p += n;
        len -= (size_t)n;
    }
    return 0;
}

TernaryError rpc_listen(int port, int loopback_only, int *server_fd) {
    if (!server_fd || port <= 0 || port > 65535) return TN_ERR_INVALID_ARGS;
    if (tn_net_init() != 0) return TN_ERR_SOCKET_CREATE;
    int fd = tn_tcp_socket();
    if (fd < 0) return TN_ERR_SOCKET_CREATE;
    tn_socket_set_reuseaddr(fd);
    if (tn_socket_bind_ipv4(fd, port, loopback_only) != 0) {
        tn_socket_close(fd);
        return TN_ERR_SOCKET_BIND;
    }
    if (tn_socket_listen(fd, 4) != 0) {
        tn_socket_close(fd);
        return TN_ERR_SOCKET_LISTEN;
    }
    *server_fd = fd;
    return TN_OK;
}

TernaryError rpc_accept(int server_fd, int *conn_fd) {
    int c = tn_socket_accept(server_fd, NULL);
    if (c < 0) return TN_ERR_SOCKET_CREATE;
    tn_socket_set_nodelay(c);
    *conn_fd = c;
    return TN_OK;
}

TernaryError rpc_connect(const char *host, int port, int *sockfd) {
    if (!host || !sockfd) return TN_ERR_INVALID_ARGS;
    int fd = tn_tcp_connect(host, port);
    if (fd < 0) return TN_ERR_SOCKET_CREATE;
    tn_socket_set_nodelay(fd);
    *sockfd = fd;
    return TN_OK;
}

void rpc_close(int fd) {
    if (fd >= 0) tn_socket_close(fd);
}

TernaryError rpc_send(int fd, RpcType type, int32_t arg, const void *data, uint32_t count) {
    RpcHeader h = {RPC_MAGIC, (uint32_t)type, arg, count};
    if (send_all(fd, &h, sizeof(h)) != 0) return TN_ERR_SOCKET_CREATE;
    if (count && (!data || send_all(fd, data, (size_t)count * 4u) != 0))
        return TN_ERR_SOCKET_CREATE;
    return TN_OK;
}

TernaryError rpc_recv(int fd, RpcHeader *hdr, void *data, uint32_t max_count) {
    if (!hdr) return TN_ERR_INVALID_ARGS;
    if (recv_all(fd, hdr, sizeof(*hdr)) != 0) return TN_ERR_SOCKET_CREATE;
    if (hdr->magic != RPC_MAGIC) return TN_ERR_INVALID_MAGIC;
    if (hdr->count > max_count || (hdr->count && !data)) return TN_ERR_DIMENSION_MISMATCH;
    if (hdr->count && recv_all(fd, data, (size_t)hdr->count * 4u) != 0) return TN_ERR_SOCKET_CREATE;
    return TN_OK;
}
