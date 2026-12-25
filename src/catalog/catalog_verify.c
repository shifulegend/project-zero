/*
 * catalog/catalog_verify.c — see catalog/catalog_verify.h.
 */
#include "catalog/catalog_verify.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/ed25519.h"

/* 64 hex digits into out; 0 on success. */
static int parse_hex_key(const char *hex, unsigned char out[CAT_KEY_BYTES]) {
    if (!hex || strlen(hex) != 2 * CAT_KEY_BYTES) return -1;
    for (int i = 0; i < CAT_KEY_BYTES; i++) {
        char pair[3] = {hex[2 * i], hex[2 * i + 1], 0};
        char *end;
        long v = strtol(pair, &end, 16);
        if (*end || !isxdigit((unsigned char)pair[0]) || !isxdigit((unsigned char)pair[1]))
            return -1;
        out[i] = (unsigned char)v;
    }
    return 0;
}

int catalog_trusted_keys(unsigned char out[CAT_MAX_TRUSTED][CAT_KEY_BYTES]) {
    int n = CAT_KEY_SLOTS;
    memcpy(out, catalog_embedded_keys, sizeof(catalog_embedded_keys));
    if (parse_hex_key(getenv("PZ_CATALOG_PUBKEY"), out[n]) == 0) n++;
    return n;
}

int catalog_key_is_set(const unsigned char key[CAT_KEY_BYTES]) {
    for (int i = 0; i < CAT_KEY_BYTES; i++)
        if (key[i]) return 1;
    return 0;
}

CatSigResult catalog_verify_signature(const char *text, size_t n, const unsigned char *sig,
                                      size_t sig_n, const unsigned char (*keys)[CAT_KEY_BYTES],
                                      int nkeys) {
    if (!sig || sig_n != CAT_SIG_BYTES) return CAT_SIG_MISSING;
    int any = 0;
    for (int i = 0; i < nkeys; i++) {
        if (!catalog_key_is_set(keys[i])) continue;
        any = 1;
        if (tn_ed25519_verify(sig, (const unsigned char *)text, n, keys[i])) return CAT_SIG_OK;
    }
    return any ? CAT_SIG_BAD : CAT_SIG_NO_KEY;
}

const char *catalog_sig_message(CatSigResult r) {
    switch (r) {
        case CAT_SIG_OK:
            return "signature ok";
        case CAT_SIG_MISSING:
            return "the catalogue is not signed (no catalog.json.sig of 64 bytes)";
        case CAT_SIG_NO_KEY:
            return "this build has no catalogue signing key set, so a downloaded catalogue "
                   "cannot be verified";
        default:
            return "the signature does not match the catalogue (or its key)";
    }
}

int catalog_trust_check(const Catalog *c, int seen, int floor, long long now, char *why, size_t n) {
    if (c->schema > CAT_SCHEMA) {
        snprintf(why, n, "its schema %d is newer than this pz understands", c->schema);
        return -1;
    }
    if (c->version < seen) {
        snprintf(why, n, "catalog_version %d is older than %d, which was already seen", c->version,
                 seen);
        return -1;
    }
    if (c->version < floor) {
        snprintf(why, n, "catalog_version %d is older than the built-in list (%d)", c->version,
                 floor);
        return -1;
    }
    long long expires = catalog_stamp_epoch(c->expires_at);
    if (now > 0 && expires >= 0 && expires <= now) {
        snprintf(why, n, "it expired on %s", c->expires_at);
        return -1;
    }
    return 0;
}
