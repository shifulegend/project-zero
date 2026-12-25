#ifndef TN_CATALOG_CATALOG_VERIFY_H
#define TN_CATALOG_CATALOG_VERIFY_H

/*
 * catalog/catalog_verify — trust checks for a catalogue that came over the network
 * (2026-12-25, phase 4). The manifest bytes are signed offline with Ed25519
 * (tools/catalog_sign.py);
 * the detached signature is the raw 64 bytes in catalog.json.sig, computed over the exact bytes of
 * catalog.json. The binary embeds two public keys, `current` and `next`, so a key can be rotated:
 * a manifest passes when either signs it. A slot of all zero bytes is "not set" and never matches,
 * so a build whose keys are not set yet refuses every network manifest. The embedded snapshot and a
 * $PZ_CATALOG file are local and trusted: they are never checked here.
 */

#include <stddef.h>

#include "catalog/catalog.h"

#define CAT_KEY_SLOTS 2
#define CAT_KEY_BYTES 32
#define CAT_SIG_BYTES 64

/* The keys compiled in (src/catalog/catalog_keys.c): slot 0 current, slot 1 next. */
extern const unsigned char catalog_embedded_keys[CAT_KEY_SLOTS][CAT_KEY_BYTES];

/* The embedded keys plus, when the environment variable PZ_CATALOG_PUBKEY holds 64 hex digits, that
 * key as one more (a private mirror that signs its own catalogue, and the end-to-end tests).
 * Whoever controls the process environment controls the process anyway; the variable only adds a
 * trusted key, it never turns the check off. */
#define CAT_MAX_TRUSTED (CAT_KEY_SLOTS + 1)
int catalog_trusted_keys(unsigned char out[CAT_MAX_TRUSTED][CAT_KEY_BYTES]);

typedef enum {
    CAT_SIG_OK,
    CAT_SIG_MISSING, /* no signature, or not 64 bytes */
    CAT_SIG_NO_KEY,  /* no public key is set in this build, so nothing can be verified */
    CAT_SIG_BAD      /* no set key produced this signature for these bytes */
} CatSigResult;

/* 1 when the key slot holds a key (is not all zero). */
int catalog_key_is_set(const unsigned char key[CAT_KEY_BYTES]);

/* Verifies sig over text[0..n) under any set key of keys[0..nkeys). */
CatSigResult catalog_verify_signature(const char *text, size_t n, const unsigned char *sig,
                                      size_t sig_n, const unsigned char (*keys)[CAT_KEY_BYTES],
                                      int nkeys);

/* A plain-language reason for a result other than CAT_SIG_OK. */
const char *catalog_sig_message(CatSigResult r);

/* Why a parsed manifest from the network may not be used, written to why; 0 when it may.
 * `seen` is the highest catalog_version ever accepted (0 = none), `floor` the embedded snapshot's;
 * a lower catalog_version, or an expiry at or before `now` (> 0), is refused. */
int catalog_trust_check(const Catalog *c, int seen, int floor, long long now, char *why, size_t n);

#endif /* TN_CATALOG_CATALOG_VERIFY_H */
