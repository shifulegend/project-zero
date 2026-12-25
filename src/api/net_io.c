#include "api/net_io.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>

#include "platform/tn_socket.h"

int net_write_all(int fd, const void *buf, size_t len) {
    const char *p = (const char *)buf;
    while (len > 0) {
        long n = tn_socket_write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1; /* no progress: treat as failure, never spin */
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

void net_format_peer_masked(const uint32_t *ipv4_be, char *out, size_t cap) {
    if (!out || cap == 0) return;
    if (!ipv4_be) {
        snprintf(out, cap, "?");
        return;
    }
    unsigned char b[4]; /* network order: the first octet is the first byte in memory */
    memcpy(b, ipv4_be, sizeof b);
    snprintf(out, cap, "%u.%u.%u.x", (unsigned)b[0], (unsigned)b[1], (unsigned)b[2]);
}
