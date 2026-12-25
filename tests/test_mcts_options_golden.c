/*
 * tests/test_mcts_options_golden.c — mcts_options_clamp (and the defaults it applies) over
 * generated options: values below, on and above every limit, NaN and infinities, a null delimiter,
 * every simulation cap including negative. Hashes every field of the result; the constant was
 * recorded from the function before it was split. PZ_GOLDEN_PRINT=1 prints the current hash.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "reasoning/mcts_options.h"
#include "test_harness.h"

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static const int INTS[]     = {-5, 0, 1, 2, 3, 15, 16, 17, 255, 256, 257, 4095, 4096, 4097, 100000};
static const float FLOATS[] = {-1.f, 0.f,      0.5f, 1.4f, 2.f,      2.0001f,  9.f,
                               10.f, 10.0001f, 99.f, NAN,  INFINITY, -INFINITY};
#define NI ((int)(sizeof INTS / sizeof *INTS))
#define NF ((int)(sizeof FLOATS / sizeof *FLOATS))

static uint32_t g_rng = 12345;
static uint32_t rnd(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng >> 8;
}

static void run_one(const MctsOptions *in, int cap) {
    MctsOptions o = *in;
    mcts_options_clamp(&o, cap);
    mix(&o.simulations, sizeof o.simulations);
    mix(&o.expand, sizeof o.expand);
    mix(&o.max_depth, sizeof o.max_depth);
    mix(&o.step_tokens, sizeof o.step_tokens);
    mix(&o.c_ucb, sizeof o.c_ucb);
    mix(&o.temperature, sizeof o.temperature);
    mix(o.step_delim, strlen(o.step_delim) + 1);
}

int main(void) {
    static const char *delims[] = {NULL, "", "\n", "##"};
    for (int i = 0; i < 30000; i++) {
        MctsOptions o;
        o.simulations = INTS[rnd() % NI];
        o.expand      = INTS[rnd() % NI];
        o.max_depth   = INTS[rnd() % NI];
        o.step_tokens = INTS[rnd() % NI];
        o.c_ucb       = FLOATS[rnd() % NF];
        o.temperature = FLOATS[rnd() % NF];
        o.step_delim  = delims[rnd() % 4];
        run_one(&o, INTS[rnd() % NI]);
    }
    mcts_options_clamp(NULL, 5);
    uint64_t got = g_hash;
    if (getenv("PZ_GOLDEN_PRINT")) {
        printf("mcts_options 0x%016llxULL\n", (unsigned long long)got);
        return 0;
    }
    TEST_ASSERT(got == 0x2cfa6a33bfda6b6bULL, "mcts_options_clamp hash");
    TEST_SUMMARY();
}
