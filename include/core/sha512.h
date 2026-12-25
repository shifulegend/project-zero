#ifndef TN_CORE_SHA512_H
#define TN_CORE_SHA512_H

/*
 * core/sha512 — FIPS 180-4 SHA-512 (2026-12-25), the hash Ed25519 (core/ed25519) is built on.
 */

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint64_t h[8];
    uint64_t len; /* bytes hashed so far (messages stay far below 2^61 bytes) */
    unsigned char buf[128];
    size_t nbuf;
} Sha512;

void sha512_init(Sha512 *s);
void sha512_update(Sha512 *s, const void *data, size_t n);
void sha512_final(Sha512 *s, unsigned char out[64]);

#endif /* TN_CORE_SHA512_H */
