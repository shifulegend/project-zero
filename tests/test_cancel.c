/*
 * tests/test_cancel.c
 *
 * Phase 22 — In-flight generation cancellation registry.
 */

#include <stdio.h>

#include "api/cancel.h"

#define PASS(name) printf("[PASS] %s\n", name)
#define FAIL(name, msg)                                                                            \
    do {                                                                                           \
        printf("[FAIL] %s: %s\n", name, msg);                                                      \
        g_failures++;                                                                              \
    } while (0)

static int g_failures = 0;

static void test_no_active_generation(void) {
    CancelState cs;
    cancel_state_init(&cs);
    if (cancel_registry_request(&cs, "abc")) {
        FAIL("no_active_generation", "should not match with nothing active");
        goto done;
    }
    if (cancel_registry_check(&cs, "abc")) {
        FAIL("no_active_generation", "check should be false with nothing active");
        goto done;
    }
    PASS("no_active_generation");
done:
    cancel_state_destroy(&cs);
}

static void test_begin_request_check_lifecycle(void) {
    CancelState cs;
    cancel_state_init(&cs);
    cancel_registry_begin(&cs, "req-1");

    if (cancel_registry_check(&cs, "req-1")) {
        FAIL("begin_request_check_lifecycle", "should not be cancelled yet");
        goto done;
    }
    if (!cancel_registry_request(&cs, "req-1")) {
        FAIL("begin_request_check_lifecycle", "request should match active id");
        goto done;
    }
    if (!cancel_registry_check(&cs, "req-1")) {
        FAIL("begin_request_check_lifecycle", "check should now report cancelled");
        goto done;
    }
    cancel_registry_end(&cs, "req-1");
    if (cancel_registry_check(&cs, "req-1")) {
        FAIL("begin_request_check_lifecycle", "check must be false after end()");
        goto done;
    }
    PASS("begin_request_check_lifecycle");
done:
    cancel_state_destroy(&cs);
}

static void test_id_mismatch_does_not_cancel(void) {
    CancelState cs;
    cancel_state_init(&cs);
    cancel_registry_begin(&cs, "req-A");

    if (cancel_registry_request(&cs, "req-B")) {
        FAIL("id_mismatch_does_not_cancel", "mismatched id must not match");
        goto done;
    }
    if (cancel_registry_check(&cs, "req-A")) {
        FAIL("id_mismatch_does_not_cancel", "req-A must not be cancelled");
        goto done;
    }
    PASS("id_mismatch_does_not_cancel");
done:
    cancel_registry_end(&cs, "req-A");
    cancel_state_destroy(&cs);
}

static void test_second_begin_resets_flag(void) {
    CancelState cs;
    cancel_state_init(&cs);
    cancel_registry_begin(&cs, "req-1");
    cancel_registry_request(&cs, "req-1");
    cancel_registry_end(&cs, "req-1");

    /* A fresh generation with a new id must not inherit a stale cancel flag. */
    cancel_registry_begin(&cs, "req-2");
    if (cancel_registry_check(&cs, "req-2")) {
        FAIL("second_begin_resets_flag", "new generation must start uncancelled");
        goto done;
    }
    PASS("second_begin_resets_flag");
done:
    cancel_registry_end(&cs, "req-2");
    cancel_state_destroy(&cs);
}

/* Begins CANCEL_MAX_ACTIVE ids ("req-0".."req-N"); 1 when every begin succeeded. */
static int begin_all(CancelState *cs) {
    char id[32];
    int all = 1;
    for (int i = 0; i < CANCEL_MAX_ACTIVE; i++) {
        snprintf(id, sizeof(id), "req-%d", i);
        if (cancel_registry_begin(cs, id) != 0) all = 0;
    }
    return all;
}

/* Exercises the registry with CANCEL_MAX_ACTIVE ids in flight; returns why it misbehaved, or
 * NULL when it behaved. */
static const char *concurrent_failure(CancelState *cs) {
    if (!begin_all(cs)) return "registry must hold CANCEL_MAX_ACTIVE ids";
    if (cancel_registry_begin(cs, "one-too-many") != -1)
        return "begin past capacity must report -1";
    if (!cancel_registry_request(cs, "req-7")) return "req-7 must match";
    if (!cancel_registry_check(cs, "req-7") || cancel_registry_check(cs, "req-8"))
        return "only the requested generation is cancelled";
    cancel_registry_end(cs, "req-7");
    if (cancel_registry_request(cs, "req-7")) return "ended id must not match";
    if (cancel_registry_begin(cs, "late") != 0 || cancel_registry_check(cs, "late"))
        return "a freed entry is reused, uncancelled";
    return NULL;
}

/* Phase 23 stage 2b: several generations in flight at once. */
static void test_concurrent_generations(void) {
    CancelState cs;
    cancel_state_init(&cs);
    const char *why = concurrent_failure(&cs);
    if (why)
        FAIL("concurrent_generations", why);
    else
        PASS("concurrent_generations");
    cancel_state_destroy(&cs);
}

int main(void) {
    printf("=== Phase 22 Cancel Registry Tests ===\n");
    test_no_active_generation();
    test_begin_request_check_lifecycle();
    test_id_mismatch_does_not_cancel();
    test_second_begin_resets_flag();
    test_concurrent_generations();

    printf("\n");
    if (g_failures == 0) {
        printf("=== All cancel tests passed ===\n");
        return 0;
    }
    printf("=== %d test(s) FAILED ===\n", g_failures);
    return 1;
}
