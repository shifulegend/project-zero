/*
 * tests/test_pz_config.c — Phase 40.1 persistent configuration: schema,
 * validation, TOML-subset parsing, save/load round trip, environment overlay
 * and argv merging (config tokens before the user's own flags).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "config/pz_config.h"
#include "core/platform.h"
#include "test_harness.h"
#if TN_POSIX
#include <sys/stat.h>
#include <unistd.h>
#endif

static int g_warnings;
static void count_warn(const char *m) {
    (void)m;
    g_warnings++;
}

static void test_schema_and_validate(void) {
    int n             = 0;
    const PzCfgKey *s = pz_config_schema(&n);
    TEST_ASSERT(s && n > 20, "schema has entries");
    TEST_ASSERT(pz_config_find_key("threads") != NULL, "threads in schema");
    TEST_ASSERT(pz_config_find_key("prompt") == NULL, "per-run inputs are not settings");
    char err[256];
    const PzCfgKey *t = pz_config_find_key("threads");
    TEST_ASSERT(pz_config_validate(t, "8", err, sizeof(err)) == 0, "int ok");
    TEST_ASSERT(pz_config_validate(t, "8x", err, sizeof(err)) != 0, "trailing junk rejected");
    TEST_ASSERT(pz_config_validate(t, "-1", err, sizeof(err)) != 0, "below range rejected");
    const PzCfgKey *kv = pz_config_find_key("kv-type");
    TEST_ASSERT(pz_config_validate(kv, "i4", err, sizeof(err)) == 0, "choice ok");
    TEST_ASSERT(pz_config_validate(kv, "i3", err, sizeof(err)) != 0 && strstr(err, "f32|i8|i4"),
                "bad choice rejected with the allowed list");
    const PzCfgKey *tp = pz_config_find_key("top-p");
    TEST_ASSERT(pz_config_validate(tp, "0.95", err, sizeof(err)) == 0, "float ok");
    TEST_ASSERT(pz_config_validate(tp, "1.5", err, sizeof(err)) != 0, "float range");
    const PzCfgKey *cors = pz_config_find_key("cors");
    TEST_ASSERT(pz_config_validate(cors, "maybe", err, sizeof(err)) != 0,
                "bool rejects a non-word");
    TEST_ASSERT(pz_config_validate(cors, "", err, sizeof(err)) != 0, "bool rejects empty");
    TEST_ASSERT(pz_config_validate(cors, "truee", err, sizeof(err)) != 0, "bool rejects a suffix");
    TEST_ASSERT(pz_config_validate(cors, "tru", err, sizeof(err)) != 0, "bool rejects a prefix");
}

/* Issue #141: PZ_NO_UPDATE_CHECK=1 (as --help documents) must not be rejected. */
static void test_bool_words(void) {
    const char *yes[] = {"true", "1", "yes", "on", "TRUE", "Yes", "ON"};
    const char *no[]  = {"false", "0", "no", "off", "False", "NO", "oFf"};
    for (size_t i = 0; i < sizeof yes / sizeof yes[0]; i++)
        TEST_ASSERT(pz_config_bool_canonical(yes[i]) &&
                        strcmp(pz_config_bool_canonical(yes[i]), "true") == 0,
                    "a true word canonicalises to true");
    for (size_t i = 0; i < sizeof no / sizeof no[0]; i++)
        TEST_ASSERT(pz_config_bool_canonical(no[i]) &&
                        strcmp(pz_config_bool_canonical(no[i]), "false") == 0,
                    "a false word canonicalises to false");
    TEST_ASSERT(pz_config_bool_canonical("2") == NULL && pz_config_bool_canonical(NULL) == NULL,
                "other text is not a boolean");

    PzConfig c;
    pz_config_init(&c);
    setenv("PZ_NO_UPDATE_CHECK", "1", 1);
    setenv("PZ_CORS", "off", 1);
    g_warnings = 0;
    TEST_ASSERT_EQ(pz_config_apply_env(&c, count_warn), 2, "1 and off are applied");
    TEST_ASSERT_EQ(g_warnings, 0, "no warning for 1 / off");
    TEST_ASSERT(strcmp(pz_config_get(&c, "no-update-check")->v[0], "true") == 0,
                "1 is stored true");
    TEST_ASSERT(strcmp(pz_config_get(&c, "cors")->v[0], "false") == 0, "off is stored false");
    unsetenv("PZ_NO_UPDATE_CHECK");
    unsetenv("PZ_CORS");
    pz_config_free(&c);
}

static void test_set_add_unset(void) {
    PzConfig c;
    TEST_ASSERT(pz_config_init(&c) == 0, "init");
    char err[256];
    TEST_ASSERT(pz_config_set(&c, "threads", "4", err, sizeof(err)) == 0, "set");
    TEST_ASSERT(pz_config_set(&c, "nope", "1", err, sizeof(err)) != 0 && strstr(err, "unknown"),
                "unknown key");
    TEST_ASSERT(pz_config_add(&c, "stop", "</s>", err, sizeof(err)) == 0 &&
                    pz_config_add(&c, "stop", ">>UNUSED_1<<", err, sizeof(err)) == 0,
                "list add");
    const PzCfgEntry *e = pz_config_get(&c, "stop");
    TEST_ASSERT(e && e->n == 2 && strcmp(e->v[1], ">>UNUSED_1<<") == 0, "list holds both");
    TEST_ASSERT(pz_config_set(&c, "stop", "x", err, sizeof(err)) == 0 &&
                    pz_config_get(&c, "stop")->n == 1,
                "set on a list replaces it");
    pz_config_unset(&c, "threads");
    TEST_ASSERT(pz_config_get(&c, "threads") == NULL, "unset");
    pz_config_free(&c);
}

static void test_parse(void) {
    PzConfig c;
    pz_config_init(&c);
    const char *text = "# comment\n"
                       "threads = 6   # trailing comment\n"
                       "kv_type = \"i8\"\n" /* underscore spelling accepted */
                       "system-prompt = \"Say \\\"hi\\\"\\nthen stop\"\n"
                       "cors = true\n"
                       "stop = [\"</s>\", \"<|end|>\"]\n"
                       "bogus = 1\n"         /* unknown: warned, skipped */
                       "temperature = hot\n" /* invalid: warned, skipped */
                       "[server]\n";         /* tables unsupported: warned */
    g_warnings = 0;
    int n      = pz_config_parse(&c, text, count_warn);
    TEST_ASSERT_EQ(n, 5, "five values loaded");
    TEST_ASSERT_EQ(g_warnings, 3, "unknown key, bad value and table each warned");
    TEST_ASSERT(strcmp(pz_config_get(&c, "threads")->v[0], "6") == 0, "int");
    TEST_ASSERT(strcmp(pz_config_get(&c, "kv-type")->v[0], "i8") == 0, "underscore key");
    TEST_ASSERT(strcmp(pz_config_get(&c, "system-prompt")->v[0], "Say \"hi\"\nthen stop") == 0,
                "escapes");
    TEST_ASSERT(pz_config_get(&c, "stop")->n == 2, "list");
    TEST_ASSERT(pz_config_get(&c, "temperature") == NULL, "invalid value not stored");
    pz_config_free(&c);
}

static void test_round_trip_and_save(void) {
    PzConfig c, d;
    pz_config_init(&c);
    pz_config_init(&d);
    char err[256];
    pz_config_set(&c, "model", "/models/a b \"q\".gguf", err, sizeof(err));
    pz_config_set(&c, "port", "8081", err, sizeof(err));
    pz_config_set(&c, "api-key", "s3cret", err, sizeof(err));
    pz_config_add(&c, "cors-origin", "http://a", err, sizeof(err));
    pz_config_add(&c, "cors-origin", "http://b", err, sizeof(err));
    char dir[] = "/tmp/pz_cfg_test_XXXXXX";
    TEST_ASSERT(mkdtemp(dir) != NULL, "temp dir");
    char path[256];
    snprintf(path, sizeof(path), "%s/sub/config.toml", dir);
    TEST_ASSERT(pz_config_save(&c, path) == 0, "save creates parents");
#if TN_POSIX
    struct stat st;
    TEST_ASSERT(stat(path, &st) == 0 && (st.st_mode & 077) == 0, "file is private (0600)");
#endif
    TEST_ASSERT(pz_config_load(&d, path, NULL) == 4, "load back 4 values");
    TEST_ASSERT(strcmp(pz_config_get(&d, "model")->v[0], "/models/a b \"q\".gguf") == 0,
                "string round trip");
    TEST_ASSERT(pz_config_get(&d, "cors-origin")->n == 2, "list round trip");
    char missing[300];
    snprintf(missing, sizeof(missing), "%s/none.toml", dir);
    TEST_ASSERT(pz_config_load(&d, missing, NULL) == 0, "missing file is not an error");
    char cmd[300];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", dir);
    if (system(cmd) != 0) printf("(cleanup failed)\n");
    pz_config_free(&c);
    pz_config_free(&d);
}

static void test_env_and_path(void) {
    PzConfig c;
    pz_config_init(&c);
    setenv("PZ_THREADS", "3", 1);
    setenv("PZ_KV_TYPE", "nonsense", 1);
    g_warnings = 0;
    TEST_ASSERT_EQ(pz_config_apply_env(&c, count_warn), 1, "valid env applied");
    TEST_ASSERT_EQ(g_warnings, 1, "invalid env warned, not applied");
    TEST_ASSERT(strcmp(pz_config_get(&c, "threads")->v[0], "3") == 0, "PZ_THREADS");
    unsetenv("PZ_THREADS");
    unsetenv("PZ_KV_TYPE");
    char p[512];
    setenv("PZ_CONFIG", "/x/y.toml", 1);
    TEST_ASSERT(pz_config_path(p, sizeof(p)) == 0 && strcmp(p, "/x/y.toml") == 0, "PZ_CONFIG wins");
    unsetenv("PZ_CONFIG");
    setenv("XDG_CONFIG_HOME", "/cfg", 1);
    TEST_ASSERT(pz_config_path(p, sizeof(p)) == 0 &&
                    strcmp(p, "/cfg/project-zero/config.toml") == 0,
                "XDG");
    unsetenv("XDG_CONFIG_HOME");
    pz_config_free(&c);
}

static void test_merge_argv_results_are_independent(void) {
    PzConfig c1, c2;
    pz_config_init(&c1);
    pz_config_init(&c2);
    char err[256];
    pz_config_set(&c1, "threads", "2", err, sizeof(err));
    pz_config_set(&c2, "top-k", "5", err, sizeof(err));
    char *argv[] = {"pz", NULL};
    char **a = NULL, **b = NULL;
    int na = pz_config_merge_argv(&c1, 1, argv, &a);
    int nb = pz_config_merge_argv(&c2, 1, argv, &b);
    TEST_ASSERT(na == 3 && nb == 3, "one setting each");
    TEST_ASSERT(strcmp(a[1], "--threads") == 0, "the first result keeps its flag name");
    TEST_ASSERT(strcmp(b[1], "--top-k") == 0, "the second result has its own");
    free(a);
    free(b);
    pz_config_free(&c1);
    pz_config_free(&c2);
}

static void test_merge_argv(void) {
    PzConfig c;
    pz_config_init(&c);
    char err[256];
    pz_config_set(&c, "threads", "2", err, sizeof(err));
    pz_config_set(&c, "cors", "true", err, sizeof(err));
    pz_config_set(&c, "metrics", "false", err, sizeof(err));
    pz_config_add(&c, "stop", "a", err, sizeof(err));
    char *argv[] = {"pz", "--threads", "8", NULL};
    char **out   = NULL;
    int n        = pz_config_merge_argv(&c, 3, argv, &out);
    /* pz --threads 2 --stop a --cors --threads 8 */
    TEST_ASSERT_EQ(n, 8, "argc = 1 + 2 (threads) + 2 (stop) + 1 (cors) + 2 (user)");
    int ok = n == 8 && strcmp(out[0], "pz") == 0 && strcmp(out[1], "--threads") == 0 &&
             strcmp(out[2], "2") == 0 && strcmp(out[6], "--threads") == 0 &&
             strcmp(out[7], "8") == 0 && out[8] == NULL;
    TEST_ASSERT(ok, "config first, user flags last (so they win)");
    int saw_cors = 0, saw_metrics = 0;
    for (int i = 1; i < n; i++) {
        saw_cors |= strcmp(out[i], "--cors") == 0;
        saw_metrics |= strcmp(out[i], "--metrics") == 0;
    }
    TEST_ASSERT(saw_cors && !saw_metrics, "true bool adds the flag, false omits it");
    free(out);
    pz_config_free(&c);
}

#if TN_POSIX
static void test_save_is_private_and_safe(void) {
    PzConfig c;
    pz_config_init(&c);
    char err[256];
    pz_config_set(&c, "api-key", "s3cret", err, sizeof(err));
    char dir[] = "/tmp/pz_cfg_priv_XXXXXX";
    TEST_ASSERT(mkdtemp(dir) != NULL, "temp dir");
    char path[256], tmp[300], victim[256];
    snprintf(path, sizeof(path), "%s/config.toml", dir);
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    snprintf(victim, sizeof(victim), "%s/victim.txt", dir);

    /* a hostile pre-planted symlink at the predictable temp name must not be followed */
    FILE *v = fopen(victim, "w");
    fputs("untouched", v);
    fclose(v);
    TEST_ASSERT(symlink(victim, tmp) == 0, "plant symlink at the temp name");
    mode_t old = umask(0); /* worst case: a umask that would make files world-readable */
    TEST_ASSERT(pz_config_save(&c, path) == 0, "save succeeds despite the planted temp name");
    umask(old);
    struct stat st;
    TEST_ASSERT(stat(path, &st) == 0 && (st.st_mode & 0777) == 0600,
                "config is exactly 0600 even with umask 0");
    char buf[32] = {0};
    v            = fopen(victim, "r");
    size_t n     = fread(buf, 1, sizeof(buf) - 1, v);
    fclose(v);
    (void)n;
    TEST_ASSERT(strcmp(buf, "untouched") == 0, "symlink target was not written through");
    TEST_ASSERT(access(tmp, F_OK) != 0, "no temp file is left behind");

    /* a stale world-readable temp file from a crashed save is replaced, not reused */
    FILE *s = fopen(tmp, "w");
    fputs("stale", s);
    fclose(s);
    chmod(tmp, 0644);
    TEST_ASSERT(pz_config_save(&c, path) == 0, "save over a stale temp file");
    TEST_ASSERT(stat(path, &st) == 0 && (st.st_mode & 0777) == 0600,
                "still 0600 after a stale temp file");
    char cmd[300];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", dir);
    TEST_ASSERT(system(cmd) == 0, "cleanup");
    pz_config_free(&c);
}
#endif

/* config.toml.example must stay in step with the schema: every commented
 * "key = value" line is a real key whose value passes validation. */
static void test_example_file_matches_schema(void) {
    FILE *f = fopen("config.toml.example", "r");
    TEST_ASSERT(f != NULL, "config.toml.example exists (tests run from the repo root)");
    if (!f) return;
    char line[512];
    int checked = 0, bad = 0;
    PzConfig c;
    pz_config_init(&c);
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "# ", 2) != 0) continue;
        char key[64], val[256];
        if (sscanf(line + 2, "%63s = %255[^\n]", key, val) != 2) continue;
        size_t vl = strlen(val);
        if (vl >= 2 && val[0] == '"' && val[vl - 1] == '"') {
            val[vl - 1] = 0;
            memmove(val, val + 1, vl - 1);
        }
        char err[256];
        checked++;
        if (pz_config_set(&c, key, val, err, sizeof(err)) != 0) {
            printf("  bad example line: %s", line);
            bad++;
        }
    }
    fclose(f);
    TEST_ASSERT(checked >= 8 && bad == 0, "every example setting is a valid key and value");
    pz_config_free(&c);
}

int main(void) {
    printf("=== pz config (Phase 40.1) ===\n");
    RUN_TEST(test_schema_and_validate);
    RUN_TEST(test_set_add_unset);
    RUN_TEST(test_parse);
    RUN_TEST(test_round_trip_and_save);
#if TN_POSIX
    RUN_TEST(test_save_is_private_and_safe);
#endif
    RUN_TEST(test_env_and_path);
    RUN_TEST(test_bool_words);
    RUN_TEST(test_example_file_matches_schema);
    RUN_TEST(test_merge_argv);
    RUN_TEST(test_merge_argv_results_are_independent);
    TEST_SUMMARY();
}
