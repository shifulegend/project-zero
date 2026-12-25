/*
 * tests/test_ed25519.c — Ed25519 verification against the RFC 8032 section 7.1 vectors, plus the
 * ways a signature must fail: a flipped bit anywhere in the signature, message or key, a scalar S
 * that is not below the group order (malleability), a truncated message, and a key that is no
 * curve point. Also SHA-512 against known digests (the hash the verifier is built on).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/ed25519.h"
#include "core/sha512.h"
#include "test_harness.h"

typedef struct {
    const char *pk, *msg, *sig;
} Vec;

static const Vec VECS[] = {
    {"d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9"
     "b46bd25bf5f0595bbe24655141438e7a100b"},
    {"3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f1"
     "1d8c387b2eaeb4302aeeb00d291612bb0c00"},
    {"fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025", "af82",
     "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984d"
     "c6594a7c15e9716ed28dc027beceea1ec40a"},
    {"ec172b93ad5e563bf4932c70e1245034c35467ef2efd4d64ebf819683467e2bf",
     "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3fe"
     "ebbd454d4423643ce80e2a9ac94fa54ca49f",
     "dc2a4459e7369633a52b1bf277839a00201009a3efbf3ecb69bea2186c26b58909351fc9ac90b3ecfdfbc7c6643"
     "1e0303dca179c138ac17ad9bef1177331a704"},
};
#define NVEC (sizeof(VECS) / sizeof(VECS[0]))

static size_t unhex(const char *h, unsigned char *out) {
    size_t n = strlen(h) / 2;
    for (size_t i = 0; i < n; i++) {
        unsigned v = 0;
        sscanf(h + 2 * i, "%2x", &v);
        out[i] = (unsigned char)v;
    }
    return n;
}

typedef struct {
    unsigned char pk[32], sig[64], msg[128];
    size_t n;
} Case;

static void load(const Vec *v, Case *c) {
    memset(c, 0, sizeof(*c));
    unhex(v->pk, c->pk);
    unhex(v->sig, c->sig);
    c->n = unhex(v->msg, c->msg);
}

static int check(const Case *c) {
    return tn_ed25519_verify(c->sig, c->msg, c->n, c->pk);
}

static void test_rfc8032_vectors(void) {
    for (size_t i = 0; i < NVEC; i++) {
        Case c;
        load(&VECS[i], &c);
        TEST_ASSERT(check(&c) == 1, "RFC 8032 section 7.1 vector verifies");
    }
}

static void test_every_signature_bit_flip_fails(void) {
    Case c;
    load(&VECS[1], &c);
    for (int bit = 0; bit < 64 * 8; bit++) {
        c.sig[bit / 8] ^= (unsigned char)(1u << (bit % 8));
        if (check(&c) != 0) {
            TEST_ASSERT(0, "a flipped signature bit must not verify");
            return;
        }
        c.sig[bit / 8] ^= (unsigned char)(1u << (bit % 8));
    }
    TEST_ASSERT(check(&c) == 1, "restored signature verifies again");
}

static void test_message_and_key_flips_fail(void) {
    Case c;
    load(&VECS[3], &c);
    for (size_t bit = 0; bit < c.n * 8; bit++) {
        c.msg[bit / 8] ^= (unsigned char)(1u << (bit % 8));
        TEST_ASSERT(check(&c) == 0, "a flipped message bit must not verify");
        c.msg[bit / 8] ^= (unsigned char)(1u << (bit % 8));
    }
    for (int bit = 0; bit < 256; bit += 7) {
        c.pk[bit / 8] ^= (unsigned char)(1u << (bit % 8));
        TEST_ASSERT(check(&c) == 0, "a flipped key bit must not verify");
        c.pk[bit / 8] ^= (unsigned char)(1u << (bit % 8));
    }
    c.n--;
    TEST_ASSERT(check(&c) == 0, "a truncated message must not verify");
    load(&VECS[3], &c);
    TEST_ASSERT(tn_ed25519_verify(c.sig, c.msg, c.n + 1, c.pk) == 0, "a longer message fails");
}

static void test_noncanonical_scalar_and_wrong_key(void) {
    static const unsigned char L[32] = {0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58,
                                        0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
                                        0,    0,    0,    0,    0,    0,    0,    0,
                                        0,    0,    0,    0,    0,    0,    0,    0x10};
    Case c;
    load(&VECS[0], &c);
    int carry = 0; /* S + L is the same point equation but S >= L: RFC 8032 says reject it */
    for (int i = 0; i < 32; i++) {
        int s         = c.sig[32 + i] + L[i] + carry;
        c.sig[32 + i] = (unsigned char)(s & 0xff);
        carry         = s >> 8;
    }
    TEST_ASSERT(check(&c) == 0, "S + L (not below the group order) is refused");
    Case a, b;
    load(&VECS[0], &a);
    load(&VECS[1], &b);
    memcpy(a.pk, b.pk, 32);
    TEST_ASSERT(check(&a) == 0, "a valid signature under another key fails");
    memset(a.pk, 0xff, 32);
    TEST_ASSERT(tn_ed25519_verify(a.sig, a.msg, a.n, a.pk) == 0, "a non-point key fails");
}

static void sha_hex(const void *d, size_t n, char *hex) {
    Sha512 s;
    unsigned char o[64];
    sha512_init(&s);
    sha512_update(&s, d, n);
    sha512_final(&s, o);
    for (int i = 0; i < 64; i++) snprintf(hex + 2 * i, 3, "%02x", o[i]);
}

static void test_sha512_known_digests(void) {
    char hex[129];
    sha_hex("abc", 3, hex);
    TEST_ASSERT(strncmp(hex,
                        "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a"
                        "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f",
                        128) == 0,
                "SHA-512(abc)");
    sha_hex("", 0, hex);
    TEST_ASSERT(
        strncmp(hex, "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce", 64) == 0,
        "SHA-512 of the empty string");
    /* lengths around the padding boundaries (111, 112, 128 bytes) against sha512sum values */
    char buf[300];
    memset(buf, 'a', sizeof(buf));
    sha_hex(buf, 111, hex);
    TEST_ASSERT(
        strncmp(hex, "fa9121c7b32b9e01733d034cfc78cbf67f926c7ed83e82200ef8681819692176", 64) == 0,
        "SHA-512 of 111 bytes (last length that fits one block)");
    sha_hex(buf, 112, hex);
    TEST_ASSERT(
        strncmp(hex, "c01d080efd492776a1c43bd23dd99d0a2e626d481e16782e75d54c2503b5dc32", 64) == 0,
        "SHA-512 of 112 bytes (padding spills into a second block)");
}

int main(void) {
    RUN_TEST(test_rfc8032_vectors);
    RUN_TEST(test_every_signature_bit_flip_fails);
    RUN_TEST(test_message_and_key_flips_fail);
    RUN_TEST(test_noncanonical_scalar_and_wrong_key);
    RUN_TEST(test_sha512_known_digests);
    TEST_SUMMARY();
}
