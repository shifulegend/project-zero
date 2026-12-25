#ifndef TN_CORE_ED25519_H
#define TN_CORE_ED25519_H

/*
 * core/ed25519 — Ed25519 signature verification, RFC 8032 section 5.1 (2026-12-25), for the model
 * catalogue's detached signature (catalog/catalog_verify). Verification only: signing happens
 * offline in tools/catalog_sign.py and the private key never reaches this repository. The field
 * and group arithmetic follows TweetNaCl (public domain, Bernstein et al.); the constants were
 * recomputed, not copied, and tests/test_ed25519.c checks the RFC 8032 section 7.1 vectors.
 * Verification handles public data, so it makes no constant-time promise.
 */

#include <stddef.h>

#define TN_ED25519_PUBKEY_BYTES 32
#define TN_ED25519_SIG_BYTES 64

/* 1 when `sig` is a valid signature of msg[0..n) under `pk`; 0 for anything else (a bad
 * signature, a scalar S >= the group order L, a public key that is not a curve point). */
int tn_ed25519_verify(const unsigned char sig[TN_ED25519_SIG_BYTES], const unsigned char *msg,
                      size_t n, const unsigned char pk[TN_ED25519_PUBKEY_BYTES]);

#endif /* TN_CORE_ED25519_H */
