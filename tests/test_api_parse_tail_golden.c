/*
 * tests/test_api_parse_tail_golden.c -- the request parsers before and after their long
 * functions were split: chat_request_parse (with parse_stop and parse_watermark) on generated
 * bodies that mix stop and watermark values with other fields and are cut at random points,
 * json_too_deep (against a verbatim copy of the old function) on generated bracket / string /
 * escape text, the json_field_* readers (find_top_level) and json_field_string_list on generated
 * objects, and request_mcts_resolve on a grid of defaults, request values and caps. Every field
 * is hashed one by one (never a struct's bytes); the hash was recorded from the old code on gcc
 * and clang.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/chat_request.h"
#include "api/json_scan.h"
#include "api/request_params.h"
#include "core/json_fields.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x1836cac6b15b104eull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static void mix_i(long long v) {
    mix(&v, sizeof v);
}
static void mix_f(double v) {
    mix_i((long long)(v * 1000.0));
}
static void mix_s(const char *s) {
    if (!s) {
        mix("\1NULL", 5);
        return;
    }
    mix(s, strlen(s) + 1);
}

static unsigned long long g_rng = 0x9e3779b97f4a7c15ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

/* ── chat_request_parse ─────────────────────────────────────────────────────────────────── */

static const char *const STOPS[] = {
    "\"stop\":\"x\"",
    "\"stop\":null",
    "\"stop\":[\"a\",\"b\"]",
    "\"stop\":[\"a\",,\"b\"]",
    "\"stop\":[]",
    "\"stop\":[\"\",\"\"]",
    "\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\",\"f\",\"g\",\"h\",\"i\",\"j\"]",
    "\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\",\"f\",\"g\"]",
    "\"stop\":[1]",
    "\"stop\":[\"a\"",
    "\"stop\":\"open",
    "\"stop\":5",
    "\"stop\": [ \"a\" , \"b\" ]",
    "\"stop\":\"\"",
    "\"stop\":[\"a\\n\",\"b\\u0041\"]",
    "\"stop\":[\"a\" \"b\"]",
    "\"stop\":{}"};
static const char *const MARKS[]  = {"\"watermark\":true",
                                     "\"watermark\":false",
                                     "\"watermark\":{\"enabled\":true}",
                                     "\"watermark\":{\"enabled\":1}",
                                     "\"watermark\":{\"key\":\"k1\",\"gamma\":0.3,\"delta\":2}",
                                     "\"watermark\":{\"key\":\"a\",\"key\":\"b\"}",
                                     "\"watermark\":{\"unknown\":[1,{\"x\":2}],\"gamma\":0.1}",
                                     "\"watermark\":{\"enabled\":true,\"gamma\":}",
                                     "\"watermark\":{\"key\":5}",
                                     "\"watermark\":{",
                                     "\"watermark\":{\"enabled\":true",
                                     "\"watermark\":{\"averyveryveryverylongkeyname\":1}",
                                     "\"watermark\":{ \"delta\" : 1.5 , }",
                                     "\"watermark\":{}",
                                     "\"watermark\":null",
                                     "\"watermark\":\"str\"",
                                     "\"watermark\":5",
                                     "\"watermark\":{\"gamma\":0.25,\"delta\":3,}",
                                     "\"watermark\":{\"enabled\":false,\"key\":\"zz\"}"};
static const char *const OTHERS[] = {"\"model\":\"m\"",
                                     "\"temperature\":0.5",
                                     "\"seed\":7",
                                     "\"stream\":true",
                                     "\"x\":[1,2]",
                                     "\"top_p\":0.9",
                                     "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]",
                                     "\"n\":2",
                                     "\"max_tokens\":9"};

#define COUNT(a) ((int)(sizeof(a) / sizeof((a)[0])))

/* Build one body: 1-4 fields, then sometimes cut short. */
static void make_body(char *buf, size_t cap) {
    size_t n = 0;
    buf[n++] = '{';
    int k    = 1 + (int)rnd(4);
    for (int i = 0; i < k; i++) {
        unsigned kind = rnd(3);
        const char *piece;
        if (kind == 0)
            piece = STOPS[rnd((unsigned)COUNT(STOPS))];
        else if (kind == 1)
            piece = MARKS[rnd((unsigned)COUNT(MARKS))];
        else
            piece = OTHERS[rnd((unsigned)COUNT(OTHERS))];
        if (i && n + 1 < cap) buf[n++] = ',';
        size_t l = strlen(piece);
        if (n + l + 2 >= cap) break;
        memcpy(buf + n, piece, l);
        n += l;
    }
    buf[n++] = '}';
    buf[n]   = '\0';
    if (rnd(5) == 0) buf[rnd((unsigned)n)] = '\0'; /* cut anywhere */
}

static void mix_request(int status, const ChatRequest *r) {
    mix_i(status);
    mix_i(r->set_mask);
    mix_s(r->model);
    mix_i(r->num_messages);
    mix_i(r->output.n_stop);
    for (int i = 0; i < r->output.n_stop; i++) mix_s(r->output.stop[i]);
    mix_i(r->watermark.enabled);
    mix_s(r->watermark.key);
    mix_f(r->watermark.gamma);
    mix_f(r->watermark.delta);
    mix_f(r->sampling.temperature);
    mix_f(r->sampling.top_p);
    mix_i(r->sampling.seed);
    mix_i(r->output.stream);
    mix_i(r->output.max_tokens);
    mix_s(r->unsupported);
    mix_s(r->invalid);
    mix_s(r->chat_template);
}

static void test_chat_request_bodies(void) {
    char body[1024];
    int ok_count = 0;
    for (int it = 0; it < 6000; it++) {
        make_body(body, sizeof body);
        ChatRequest req;
        chat_request_init(&req);
        int status = (int)chat_request_parse(body, &req);
        mix_request(status, &req);
        if (status == 0) ok_count++;
        chat_request_free(&req);
    }
    TEST_ASSERT(ok_count > 1000, "a good share of the generated bodies parse");
    TEST_ASSERT(ok_count < 5900, "and a good share does not");
}

/* ── json_too_deep ──────────────────────────────────────────────────────────────────────── */

/* The old json_too_deep, its string skip and bracket test cut out as helpers (same statements,
 * same order). */
static const char *old_skip_string(const char *s) {
    for (s++; *s && *s != '"'; s++)
        if (*s == '\\' && s[1]) s++;
    return s;
}

static int old_bracket(char c, int *depth, int max) {
    if (c == '{' || c == '[') {
        if (++*depth > max) return 1;
    } else if (c == '}' || c == ']') {
        if (*depth > 0) --*depth;
    }
    return 0;
}

static int old_too_deep(const char *s, int max) {
    int depth = 0;
    for (; *s; s++) {
        if (*s == '"') {
            s = old_skip_string(s);
            if (!*s) break;
        } else if (old_bracket(*s, &depth, max)) {
            return 1;
        }
    }
    return 0;
}

static void test_too_deep(void) {
    static const char ALPHA[] = "{}[]\"\\ab:, 1";
    char s[64];
    int agree = 1;
    for (int it = 0; it < 30000; it++) {
        int n = (int)rnd(40);
        for (int i = 0; i < n; i++) s[i] = ALPHA[rnd(sizeof(ALPHA) - 1)];
        s[n]    = '\0';
        int max = (int)rnd(8) - 1;
        int o   = old_too_deep(s, max);
        mix_i(o);
        if (o != json_too_deep(s, max)) agree = 0;
    }
    TEST_ASSERT(agree, "json_too_deep equals the old function on generated text");
    char deep[400];
    memset(deep, '[', 300);
    deep[300] = '\0';
    TEST_ASSERT_EQ(json_too_deep(deep, JSON_MAX_DEPTH), 1, "300 levels is too deep");
    TEST_ASSERT_EQ(json_too_deep("{\"a\":\"[[[[\"}", 1), 0, "brackets in a string do not count");
}

/* ── json_field_* ───────────────────────────────────────────────────────────────────────── */

static const char *const OBJECTS[] = {
    "{\"a\":\"x\",\"b\":12,\"c\":true,\"d\":[\"p\",\"q\"]}",
    "{\"d\":[\"p\",\"q\",\"r\"],\"a\":\"y\"}",
    "  { \"a\" : \"z\" , \"b\" : -3.5e2 , \"c\" : false }",
    "{\"x\":{\"a\":\"nested\"},\"a\":\"top\"}",
    "{\"a\":1,\"a\":\"second\"}",
    "{\"d\":[1,2]}",
    "{\"d\":[\"p\",]}",
    "{\"d\":[\"p\"",
    "{\"d\":\"notalist\"}",
    "{\"d\":[]}",
    "{\"d\":[ \"p\" , \"q\" ]}",
    "{\"b\":+5}",
    "{\"b\":\"12\"}",
    "{\"c\":1}",
    "[\"a\"]",
    "",
    "{\"a\"",
    "{\"a\":}",
    "{,\"a\":\"x\"}",
    ("{\"averyveryverylongkey0123456789012345678901234567890123456789012345678901234567890123456789"
     "01234567890123456789012345678901234567890123456789\":1,\"a\":\"after\"}"),
    "{\"a\":\"x\"}trailing",
    "{\"b\":1e5,\"d\":[\"a\",\"b\",\"c\",\"d\"]}"};
static const char *const KEYS[] = {"a", "b", "c", "d", "x", "zz", ""};

static void mix_list(const char *obj, const char *key, int max) {
    char *out[4] = {NULL, NULL, NULL, NULL};
    int n        = json_field_string_list(obj, key, out, max);
    mix_i(n);
    for (int i = 0; i < n; i++) {
        mix_s(out[i]);
        free(out[i]);
    }
}

static void mix_fields(const char *obj, const char *key) {
    char *s = json_field_string(obj, key);
    mix_s(s);
    free(s);
    double d = -77.0;
    mix_i(json_field_number(obj, key, &d));
    mix_f(d);
    int b = -9;
    mix_i(json_field_bool(obj, key, &b));
    mix_i(b);
    char *t = json_field_number_text(obj, key);
    mix_s(t);
    free(t);
    for (int max = 0; max <= 4; max++) mix_list(obj, key, max);
}

static void test_json_fields(void) {
    for (int o = 0; o < COUNT(OBJECTS); o++)
        for (int k = 0; k < COUNT(KEYS); k++) mix_fields(OBJECTS[o], KEYS[k]);
    char *x[1];
    mix_i(json_field_string_list(NULL, "a", x, 1));
    mix_i(json_field_string_list("{}", NULL, x, 1));
    mix_s(json_field_string(NULL, "a"));
    mix_s(json_field_string("{}", NULL));
    TEST_ASSERT(1, "readers run");
}

/* ── request_mcts_resolve ───────────────────────────────────────────────────────────────── */

static void mix_mcts(const MctsOptions *o) {
    mix_i(o->simulations);
    mix_i(o->expand);
    mix_i(o->max_depth);
    mix_i(o->step_tokens);
    mix_f(o->c_ucb);
    mix_f(o->temperature);
    mix_s(o->step_delim);
}

/* One request value set against every cap, with and without defaults. */
static void mcts_row(int s, int e, int f, int *tick) {
    static const int ints[]       = {0, 1, 3, 50, 100000, -4};
    static const float flts[]     = {0.0f, 0.5f, 1.5f, 40.0f, -1.0f};
    static const int caps[]       = {-3, 0, 2, 100, 100000};
    static const MctsOptions defs = {4, 2, 3, 16, 1.25f, 0.75f, "\n"};
    for (int m = 0; m < 2; m++) {
        ChatRequest req;
        chat_request_init(&req);
        req.set_mask                = m ? CHAT_SET_MCTS : 0;
        req.search.mcts.simulations = ints[s];
        req.search.mcts.expand      = ints[e];
        req.search.mcts.max_depth   = ints[(s + e) % COUNT(ints)];
        req.search.mcts.step_tokens = ints[(s + 1) % COUNT(ints)];
        req.search.mcts.c_ucb       = flts[f];
        req.search.mcts.temperature = flts[(f + 1) % COUNT(flts)];
        for (int c = 0; c < COUNT(caps); c++) {
            MctsOptions out;
            memset(&out, 0xAB, sizeof out);
            request_mcts_resolve(&req, ((*tick)++ & 1) ? &defs : NULL, caps[c], &out);
            mix_mcts(&out);
        }
        chat_request_free(&req);
    }
}

static void test_mcts_resolve(void) {
    MctsOptions defs = {4, 2, 3, 16, 1.25f, 0.75f, "\n"};
    int tick         = 0;
    for (int s = 0; s < 6; s++)
        for (int e = 0; e < 6; e += 2)
            for (int f = 0; f < 5; f++) mcts_row(s, e, f, &tick);
    MctsOptions out;
    request_mcts_resolve(NULL, &defs, 10, &out);
    mix_mcts(&out);
    request_mcts_resolve(NULL, NULL, 10, &out);
    mix_mcts(&out);
    request_mcts_resolve(NULL, &defs, 10, NULL);
    TEST_ASSERT(1, "resolved");
}

static void test_hash(void) {
    if (getenv("API_PARSE_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "results match the recorded hash");
}

int main(void) {
    printf("=== api parse tail golden ===\n");
    RUN_TEST(test_chat_request_bodies);
    RUN_TEST(test_too_deep);
    RUN_TEST(test_json_fields);
    RUN_TEST(test_mcts_resolve);
    RUN_TEST(test_hash);
    TEST_SUMMARY();
}
