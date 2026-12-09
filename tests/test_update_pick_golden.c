/*
 * tests/test_update_pick_golden.c — update_pick_latest (and next_element, which walks the array)
 * over generated GitHub release listings: zero to eight releases with tags of every shape
 * (plain, v-prefixed, pre-release, build metadata, junk), draft and prerelease flags, https, http
 * and missing page links, long values, and strings holding brackets, commas, quotes and escapes
 * (inside the tag, the notes body, a nested object and a nested array); odd spacing; every
 * listing also cut at 40 points, and non-array and empty inputs. Each is picked from for the
 * stable, auto and prerelease channels and against different running versions (older, equal,
 * newer, a build ahead of a tag, a pre-release, junk, none). A hash of the return code and
 * every UpdateInfo field, recorded from the functions before they were split into steps.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "update/update_check.h"

#define EXPECTED_HASH 0x3e07947be81258beull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static uint64_t g_rng = 0x2545f4914f6cdd1dull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

static const char *const TAGS[] = {
    "v0.1.0",
    "v0.2.0",
    "v0.2.1",
    "v0.10.0",
    "v1.0.0",
    "1.2.3",
    "v0.2.0-rc.1",
    "v0.3.0-beta",
    "v0.3.0-rc.2",
    "v1.0.0-rc.1",
    "v0.2.0+build.5",
    "v2.0.0",
    "junk",
    "v1",
    "",
    "v0.2.0-rc.1-3-gabc1234",
    "release-5",
    "v0.1.0-alpha",
    "v9.9.9",
    "v0.2.0-rc.\\\"x\\\"",
};
static const char *const URLS[] = {
    "https://github.com/o/n/releases/tag/v1",
    "http://github.com/o/n/releases/tag/v1",
    "ftp://x",
    "",
    "https://",
};
static const char *const BODIES[] = {
    "notes",
    "see [link], {braces} and \\\"quotes\\\"",
    "a,b,c",
    "]}[{",
    "back\\\\slash\\\\",
    "esc \\\"]}\\\" more",
    "",
};
static const char *const CURRENTS[] = {"v0.1.0",
                                       "v0.2.0",
                                       "v0.2.0-rc.1",
                                       "v0.2.0-3-gabc1234",
                                       "v0.2.0-rc.1-3-gabc1234",
                                       "v1.0.0",
                                       "v9.9.9",
                                       "junk",
                                       "",
                                       NULL};

static void add(char *buf, size_t cap, const char *s) {
    size_t n = strlen(buf);
    snprintf(buf + n, cap - n, "%s", s);
}

/* The tail of a release object: draft/prerelease flags, page link, publication date. */
static void release_tail(char *buf, size_t cap) {
    char tmp[512];
    int is_draft = rnd(5) == 0;
    int is_pre   = rnd(3) == 0;
    snprintf(tmp, sizeof tmp, "\"draft\":%s,\"prerelease\":%s,", is_draft ? "true" : "false",
             is_pre ? "true" : "false");
    add(buf, cap, tmp);
    if (rnd(5) != 0) {
        snprintf(tmp, sizeof tmp, "\"html_url\":\"%s\",", URLS[rnd(5)]);
        add(buf, cap, tmp);
    }
    if (rnd(4) != 0) {
        snprintf(tmp, sizeof tmp, "\"published_at\":\"2026-01-0%uT10:00:00Z\"", 1 + rnd(9));
        add(buf, cap, tmp);
    }
    size_t n = strlen(buf);
    if (buf[n - 1] == ',') buf[n - 1] = '\0';
}

static void make_release(char *buf, size_t cap) {
    const char *sp = rnd(3) == 0 ? "\n  " : (rnd(2) ? " " : "");
    char tmp[512];
    add(buf, cap, "{");
    if (rnd(4) == 0) {
        snprintf(tmp, sizeof tmp, "%s\"body\":\"%s\",", sp, BODIES[rnd(7)]);
        add(buf, cap, tmp);
    }
    if (rnd(5) == 0) add(buf, cap, "\"assets\":[{\"name\":\"a,b]\",\"n\":{\"x\":[1,2]}},{}],");
    if (rnd(6) != 0) {
        snprintf(tmp, sizeof tmp, "%s\"tag_name\":\"%s\",", sp, TAGS[rnd(20)]);
        add(buf, cap, tmp);
    }
    release_tail(buf, cap);
    add(buf, cap, "}");
}

static void pick(const char *json) {
    for (int ch = 0; ch < 3; ch++) {
        for (int ci = 0; CURRENTS[ci]; ci++) {
            UpdateInfo u;
            memset(&u, 0x5a, sizeof u);
            u.error[0] = '\0';
            int rc     = update_pick_latest(json, CURRENTS[ci], ch, &u);
            mix(&rc, sizeof rc);
            mix(&u.status, sizeof u.status);
            mix(u.latest, strlen(u.latest) + 1);
            mix(u.url, strlen(u.url) + 1);
            mix(u.published, strlen(u.published) + 1);
            mix(&u.latest_prerelease, sizeof u.latest_prerelease);
            mix(&u.channel, sizeof u.channel);
            mix(u.current, strlen(u.current) + 1);
        }
    }
}

static void test_pick_golden(void) {
    static char json[8192];
    for (int t = 0; t < 120; t++) {
        json[0]      = '\0';
        unsigned cnt = rnd(9);
        add(json, sizeof json, rnd(4) == 0 ? "  [" : "[");
        for (unsigned i = 0; i < cnt; i++) {
            if (i) add(json, sizeof json, rnd(2) ? "," : " ,\n");
            make_release(json, sizeof json);
        }
        add(json, sizeof json, rnd(5) == 0 ? " ]" : "]");
        pick(json);
        size_t len = strlen(json);
        for (int k = 0; k < 40; k++) { /* the same listing cut short */
            char cut[8192];
            size_t at = rnd((unsigned)len + 1);
            memcpy(cut, json, at);
            cut[at] = '\0';
            pick(cut);
        }
    }
    pick("");
    pick("{}");
    pick("[]");
    pick("[ ]");
    pick("not json");
    pick("[1,2,3]");
    pick("[\"a\",\"b\"]");
    pick("[[],[[]],{}]");
    pick("[{\"tag_name\":\"v1.0.0\"},");
    pick(" \n\t [ {\"tag_name\":\"v3.0.0\",\"html_url\":\"https://x/y\"} ] ");
    UpdateInfo u;
    int rc = update_pick_latest(NULL, "v1", 0, &u);
    mix(&rc, sizeof rc);
    rc = update_pick_latest("[]", "v1", 0, NULL);
    mix(&rc, sizeof rc);
    if (getenv("UPDATE_PICK_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "release picks match the recorded hash");
}

int main(void) {
    printf("=== update_pick_latest golden ===\n");
    RUN_TEST(test_pick_golden);
    TEST_SUMMARY();
}
