/*
 * tests/test_pretokenize.c — BPE pre-tokenization (tokenizer/pretokenize.c):
 * fragment boundaries for each llama.cpp pipeline (default, gpt2, llama3,
 * qwen2, smollm, deepseek-llm/coder) on contractions, digits, punctuation, whitespace runs and
 * UTF-8, plus name mapping and capacity handling. Expected splits follow
 * llama.cpp's unicode_regex_split_custom_* behaviour.
 */
#include <stdint.h>
#include <string.h>

#include "test_harness.h"
#include "tokenizer/pretokenize.h"

#define PRETOK_CP_CLASS_HASH 0xccba9eb1b14f3e86ull

/* Joins fragments with '|' for compact comparison. */
static const char *split(PretokType t, const char *s) {
    static char out[1024];
    size_t st[256], ln[256];
    int n    = pretokenize(t, s, strlen(s), st, ln, 256);
    size_t k = 0;
    out[0]   = '\0';
    for (int i = 0; i < n && k + 2 < sizeof(out); i++) {
        if (i) out[k++] = '|';
        memcpy(out + k, s + st[i], ln[i]);
        k += ln[i];
    }
    out[k] = '\0';
    return n < 0 ? "<error>" : out;
}

#define EXPECT(type, in, want)                                                                     \
    do {                                                                                           \
        const char *_g = split(type, in);                                                          \
        TEST_ASSERT(strcmp(_g, want) == 0, #type ": " #in);                                        \
        if (strcmp(_g, want) != 0) printf("    got  [%s]\n    want [%s]\n", _g, want);             \
    } while (0)

static void test_gpt2(void) {
    EXPECT(PRETOK_GPT2, "I'm here", "I|'m| here");
    EXPECT(PRETOK_GPT2, "they'll go", "they|'ll| go");
    EXPECT(PRETOK_GPT2, "a  b", "a| | b"); /* \s+(?!\S) keeps one space for the word */
    EXPECT(PRETOK_GPT2, "x 12345 y", "x| 12345| y");
    EXPECT(PRETOK_GPT2, "Hi!!  (ok)", "Hi|!!| | (|ok|)");
    EXPECT(PRETOK_GPT2, "?\n\nB", "?|\n|\n|B");
}

static void test_llama3(void) {
    EXPECT(PRETOK_LLAMA3, "?\n\nBIT", "?\n\n|BIT"); /* punctuation absorbs trailing newlines */
    EXPECT(PRETOK_LLAMA3, "x 12345", "x| |123|45");
    EXPECT(PRETOK_LLAMA3, "I'M here", "I|'M| here"); /* contractions case-insensitive */
    EXPECT(PRETOK_LLAMA3, "a\n\n  b", "a|\n\n| | b");
}

static void test_qwen2_smollm_default(void) {
    EXPECT(PRETOK_QWEN2, "x 123", "x| |1|2|3"); /* one digit per piece */
    EXPECT(PRETOK_SMOLLM, "x 123 y", "x| |1|2|3| y");
    EXPECT(PRETOK_DEFAULT, "What?\n\nBIT", "What|?|\n|\n|BIT");
    EXPECT(PRETOK_DEFAULT, "v 12345", "v| |123|45");
    EXPECT(PRETOK_DEFAULT, "a+=b", "a|+=|b"); /* [\p{P}$+<=>^~|]+ first */
}

/* Ternary-Bonsai / Qwen3.5 pre=qwen35: the qwen2 split with \p{M} joining the letters. Token counts
 * verified identical to llama.cpp on README text (176 tokens for the first 600 bytes). */
static void test_qwen35(void) {
    EXPECT(PRETOK_QWEN35, "hello\n\nworld", "hello|\n\n|world");
    EXPECT(PRETOK_QWEN35, "a.b_c-d", "a|.b|_c|-d");
    EXPECT(PRETOK_QWEN35, "x 123", "x| |1|2|3");
    /* "e" + U+0301 combining acute: one word under qwen35, a symbol piece under qwen2 */
    EXPECT(PRETOK_QWEN35, "cafe\xcc\x81 ok", "cafe\xcc\x81| ok");
    EXPECT(PRETOK_QWEN2, "cafe\xcc\x81 ok", "cafe|\xcc\x81| ok");
}

/* DeepSeek-V2 pre=deepseek-llm: a space joins the following letter or punctuation run, so
 * " (`" is one piece; the default pipeline split it into " ", "(", "`" and the model saw
 * token sequences it was never trained on (perplexity 11.5 against 6.6 in llama.cpp).
 * Splits verified identical to llama.cpp's tokenizer on a 3556-token text. */
static void test_deepseek(void) {
    EXPECT(PRETOK_DEEPSEEK_LLM, "Hello, world!", "Hello|,| world|!");
    EXPECT(PRETOK_DEEPSEEK_LLM, "x (`y`)", "x| (`|y|`)");
    EXPECT(PRETOK_DEEPSEEK_LLM, "a 123", "a| |123");
    EXPECT(PRETOK_DEEPSEEK_LLM, "a\n\nb", "a|\n|\n|b");
    EXPECT(PRETOK_DEEPSEEK_LLM, "hi \xe4\xbd\xa0\xe5\xa5\xbd", "hi| |\xe4\xbd\xa0\xe5\xa5\xbd");
    EXPECT(PRETOK_DEEPSEEK_LLM, "[a]", "[|a|]");
    EXPECT(PRETOK_DEEPSEEK_CODER, "x (y)", "x| (|y|)");
    EXPECT(PRETOK_DEEPSEEK_CODER, "a 12", "a| |1|2");   /* one digit per piece */
    EXPECT(PRETOK_DEFAULT, "x (`y`)", "x| |(|`|y|`|)"); /* what pz did before */
}

static void test_utf8(void) {
    EXPECT(PRETOK_GPT2, "café naïve", "café| naïve");
    EXPECT(PRETOK_LLAMA3, "東京は首都", "東京は首都");
    EXPECT(PRETOK_GPT2, "a — b", "a| —| b");  /* em dash is punctuation */
    EXPECT(PRETOK_GPT2, "go 🚀!", "go| 🚀!"); /* symbol + punct share [^\s\p{L}\p{N}]+ */
    /* A truncated UTF-8 tail must not be split mid-sequence nor read past. */
    const char bad[] = {'a', (char)0xE6, (char)0x9D, 0};
    size_t st[8], ln[8];
    int n        = pretokenize(PRETOK_GPT2, bad, 3, st, ln, 8);
    size_t total = 0;
    for (int i = 0; i < n; i++) total += ln[i];
    TEST_ASSERT(n > 0 && total == 3, "fragments cover malformed UTF-8 exactly");
}

static void test_api(void) {
    TEST_ASSERT_EQ(pretok_type_from_name(NULL), PRETOK_DEFAULT, "absent key -> default");
    TEST_ASSERT_EQ(pretok_type_from_name("smollm"), PRETOK_SMOLLM, "smollm");
    TEST_ASSERT_EQ(pretok_type_from_name("qwen2"), PRETOK_QWEN2, "qwen2");
    TEST_ASSERT_EQ(pretok_type_from_name("qwen35"), PRETOK_QWEN35, "qwen35");
    TEST_ASSERT_EQ(pretok_type_from_name("llama-bpe"), PRETOK_LLAMA3, "llama-bpe");
    TEST_ASSERT_EQ(pretok_type_from_name("olmo"), PRETOK_GPT2, "olmo");
    TEST_ASSERT_EQ(pretok_type_from_name("deepseek-llm"), PRETOK_DEEPSEEK_LLM, "deepseek-llm");
    TEST_ASSERT_EQ(pretok_type_from_name("deepseek-coder"), PRETOK_DEEPSEEK_CODER,
                   "deepseek-coder");
    TEST_ASSERT_EQ(pretok_type_from_name("brand-new"), PRETOK_DEFAULT, "unknown -> default");
    size_t st[2], ln[2];
    TEST_ASSERT_EQ(pretokenize(PRETOK_GPT2, "a b c d", 7, st, ln, 2), -1, "too few slots -> -1");
    TEST_ASSERT_EQ(pretokenize(PRETOK_NONE, "a b", 3, st, ln, 2), 1, "none = one fragment");
    TEST_ASSERT_EQ(pretokenize(PRETOK_GPT2, "", 0, st, ln, 2), 0, "empty input");
}

/* The class of every code point (and a few non-code-point values) hashed: the table was rewritten
 * from an if-chain to a range table and compared against the old function over all of 0..0x110005
 * before this hash was taken, so one changed code point anywhere changes it. */
static void test_cp_class_table(void) {
    uint64_t h = 1469598103934665603ull;
    for (uint32_t c = 0; c <= 0x110005u; c++) {
        h = (h ^ (uint64_t)pretok_cp_class(c)) * 1099511628211ull;
    }
    TEST_ASSERT(pretok_cp_class('a') == 1 && pretok_cp_class('7') == 2 && pretok_cp_class(' ') == 4,
                "ASCII classes");
    TEST_ASSERT(pretok_cp_class(0xA0) == 4 && pretok_cp_class(0x3000) == 4, "non-ASCII spaces");
    TEST_ASSERT_EQ(pretok_cp_class(0xFFFFFFFFu), 0,
                   "a value that is not a code point has no class");
    TEST_ASSERT(h == PRETOK_CP_CLASS_HASH, "every code point keeps its class");
}

int main(void) {
    printf("=== BPE Pre-tokenization Tests ===\n");
    RUN_TEST(test_cp_class_table);
    RUN_TEST(test_gpt2);
    RUN_TEST(test_llama3);
    RUN_TEST(test_qwen2_smollm_default);
    RUN_TEST(test_qwen35);
    RUN_TEST(test_deepseek);
    RUN_TEST(test_utf8);
    RUN_TEST(test_api);
    TEST_SUMMARY();
}
