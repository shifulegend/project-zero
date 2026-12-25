/*
 * catalog/catalog_keys.c — the public keys a network catalogue must be signed with.
 *
 * MAINTAINER ACTION REQUIRED: both slots below are PLACEHOLDERS (all zero = "not set"). Until a
 * maintainer replaces slot 0, every catalogue fetched from the network is refused as unsigned, and
 * pz keeps using the built-in list. To set a key: generate the pair offline with
 * `python3 tools/catalog_sign.py keygen <keyfile>` (the private key never enters this repository),
 * paste the printed C initializer into slot 0, and publish catalog.json.sig with every catalogue
 * (docs/CATALOG.md, "Sign and publish"). To rotate: put the new public key in slot 1 and ship that
 * release first; once clients carry it, sign with the new key and move it to slot 0.
 */
#include "catalog/catalog_verify.h"

const unsigned char catalog_embedded_keys[CAT_KEY_SLOTS][CAT_KEY_BYTES] = {
    /* current: PLACEHOLDER, replace with the production public key */
    {0},
    /* next (rotation): PLACEHOLDER, leave all zero until a rotation is planned */
    {0},
};
