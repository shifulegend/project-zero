#ifndef TN_TESTS_CATALOG_FIXTURE_H
#define TN_TESTS_CATALOG_FIXTURE_H

/* A small valid manifest and helpers to damage it, shared by the catalogue tests. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "catalog/catalog.h"
#include "test_harness.h"

#define HEX64A "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
#define HEX64B "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"

/* alpha: alpha-small (Q4_K_M 1.0 GB, Q8_0 1.7 GB), alpha-big (Q4_K_M 9 GB); beta: beta-one. */
#define FIXTURE_JSON                                                                               \
    "{\"schema\":1,\"catalog_version\":3,\"generated_at\":\"2026-12-25T00:00:00Z\","               \
    "\"expires_at\":\"2027-01-25T00:00:00Z\",\"families\":["                                       \
    "{\"id\":\"alpha\",\"name\":\"Alpha\",\"vendor\":\"Acme\",\"blurb\":\"Small and big.\","       \
    "\"arch\":\"llama\",\"models\":["                                                              \
    "{\"id\":\"alpha-small\",\"name\":\"Alpha Small\",\"params\":1700000000,"                      \
    "\"context_length\":4096,\"tags\":[\"chat\"],\"license\":{\"spdx\":\"mit\","                   \
    "\"url\":\"https://example.org/mit\"},\"gated\":false,\"support\":\"tested\","                 \
    "\"source\":{\"repo\":\"acme/alpha-GGUF\",\"revision\":\"main\"},\"variants\":["               \
    "{\"quant\":\"Q4_K_M\",\"file\":\"alpha-Q4_K_M.gguf\",\"bytes\":1000000000,"                   \
    "\"sha256\":\"" HEX64A "\",\"recommended\":true},"                                             \
    "{\"quant\":\"Q8_0\",\"file\":\"alpha-Q8_0.gguf\",\"bytes\":1700000000,"                       \
    "\"sha256\":\"" HEX64B "\"}]},"                                                                \
    "{\"id\":\"alpha-big\",\"name\":\"Alpha Big\",\"params\":13000000000,"                         \
    "\"license\":{\"spdx\":\"apache-2.0\"},\"support\":\"expected\","                              \
    "\"source\":{\"repo\":\"acme/alpha-big-GGUF\"},\"variants\":["                                 \
    "{\"quant\":\"Q4_K_M\",\"file\":\"alpha-big-Q4_K_M.gguf\",\"bytes\":9000000000,"               \
    "\"sha256\":\"" HEX64A "\"}]}]},"                                                              \
    "{\"id\":\"beta\",\"name\":\"Beta\",\"models\":["                                              \
    "{\"id\":\"beta-one\",\"name\":\"Beta One\",\"params\":500000000,"                             \
    "\"license\":{\"spdx\":\"mit\"},\"support\":\"unknown\","                                      \
    "\"source\":{\"repo\":\"acme/beta-GGUF\"},\"variants\":["                                      \
    "{\"quant\":\"i2_s\",\"file\":\"ggml-model-i2_s.gguf\",\"bytes\":500000000,"                   \
    "\"sha256\":\"" HEX64B "\"}]}]}]}"

/* A copy of `text` with the one occurrence of `from` replaced by `to`; NULL when `from` is not
 * found exactly once (the test then fails instead of testing nothing). */
static char *fx_replace(const char *text, const char *from, const char *to) TEST_MAYBE_UNUSED;
static char *fx_replace(const char *text, const char *from, const char *to) {
    const char *at = strstr(text, from);
    if (!at || strstr(at + 1, from)) return NULL;
    size_t head = (size_t)(at - text), n = strlen(text) - strlen(from) + strlen(to) + 1;
    char *out = (char *)malloc(n);
    if (!out) return NULL;
    memcpy(out, text, head);
    strcpy(out + head, to);
    strcpy(out + head + strlen(to), at + strlen(from));
    return out;
}

#endif /* TN_TESTS_CATALOG_FIXTURE_H */
