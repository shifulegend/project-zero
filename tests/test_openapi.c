/*
 * tests/test_openapi.c
 *
 * Phase 22 — Static OpenAPI JSON + docs page content.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/openapi.h"

#define PASS(name) printf("[PASS] %s\n", name)
#define FAIL(name, msg)                                                                            \
    do {                                                                                           \
        printf("[FAIL] %s: %s\n", name, msg);                                                      \
        g_failures++;                                                                              \
    } while (0)

static int g_failures = 0;

static void test_openapi_json_has_routes(void) {
    char *json = openapi_json();
    if (!json) {
        FAIL("openapi_json_has_routes", "NULL json");
        return;
    }
    const char *routes[] = {"/v1/models",
                            "/v1/chat/completions",
                            "/v1/chat/completions/cancel",
                            "/v1/completions",
                            "/v1/embeddings",
                            "/health",
                            "/metrics",
                            "/docs",
                            "/v1/config",
                            "/v1/watermark/detect",
                            "/v1/prompt_cache",
                            "/v1/catalog",
                            "/v1/catalog/pull"};
    for (size_t i = 0; i < sizeof(routes) / sizeof(routes[0]); i++) {
        if (!strstr(json, routes[i])) {
            char msg[128];
            snprintf(msg, sizeof(msg), "missing route %s", routes[i]);
            FAIL("openapi_json_has_routes", msg);
            free(json);
            return;
        }
    }
    free(json);
    PASS("openapi_json_has_routes");
}

/* The catalogue's pull path carries three methods in one object. */
static void test_openapi_catalog_pull_methods(void) {
    char *json    = openapi_json();
    const char *p = json ? strstr(json, "\"/v1/catalog/pull\":{\"post\"") : NULL;
    const char *g = p ? strstr(p, "\"get\":{\"summary\"") : NULL;
    const char *d = g ? strstr(g, "\"delete\":{\"summary\"") : NULL;
    if (!d)
        FAIL("openapi_catalog_pull_methods", "POST, GET and DELETE of /v1/catalog/pull");
    else
        PASS("openapi_catalog_pull_methods");
    free(json);
}

static void test_openapi_json_is_valid_shape(void) {
    char *json  = openapi_json();
    char *again = openapi_json();
    if (!json || !again || strcmp(json, again) != 0 || json == again) {
        FAIL("openapi_json_is_valid_shape", "each call must return its own identical copy");
    } else if (!strstr(json, "\"openapi\":\"3.0.0\"")) {
        FAIL("openapi_json_is_valid_shape", "missing openapi version field");
    } else if (!strstr(json, "\"paths\":{")) {
        FAIL("openapi_json_is_valid_shape", "missing paths object");
    } else {
        PASS("openapi_json_is_valid_shape");
    }
    free(json);
    free(again);
}

static void test_docs_html_references_openapi(void) {
    const char *html = openapi_docs_html();
    if (!html) {
        FAIL("docs_html_references_openapi", "NULL html");
        return;
    }
    if (!strstr(html, "/openapi.json")) {
        FAIL("docs_html_references_openapi", "docs page must fetch /openapi.json");
        return;
    }
    if (!strstr(html, "<html>")) {
        FAIL("docs_html_references_openapi", "not a valid HTML page");
        return;
    }
    PASS("docs_html_references_openapi");
}

/* Issue #135: the page lists routes and says so; it must not be described as interactive. And on
 * a server with --api-key it must send the key the web UI stored (/openapi.json needs it). */
static void test_docs_html_is_an_honest_reference(void) {
    const char *html = openapi_docs_html();
    if (!html || !strstr(html, "route reference") || !strstr(html, "read-only")) {
        FAIL("docs_html_is_an_honest_reference", "page must call itself a read-only reference");
        return;
    }
    if (strstr(html, "nteractive") || strstr(html, "Try it")) {
        FAIL("docs_html_is_an_honest_reference", "page must not claim to be interactive");
        return;
    }
    if (!strstr(html, "pz_api_key") || !strstr(html, "Bearer ")) {
        FAIL("docs_html_is_an_honest_reference", "page must send the stored API key");
        return;
    }
    PASS("docs_html_is_an_honest_reference");
}

int main(void) {
    printf("=== Phase 22 OpenAPI Tests ===\n");
    test_openapi_json_has_routes();
    test_openapi_catalog_pull_methods();
    test_openapi_json_is_valid_shape();
    test_docs_html_references_openapi();
    test_docs_html_is_an_honest_reference();

    printf("\n");
    if (g_failures == 0) {
        printf("=== All openapi tests passed ===\n");
        return 0;
    }
    printf("=== %d test(s) FAILED ===\n", g_failures);
    return 1;
}
