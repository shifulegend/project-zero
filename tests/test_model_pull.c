/*
 * tests/test_model_pull.c — `pz pull` / `pz list` / `pz run` (issue #132) without a network: the
 * "hub" is a folder served through file:// (listing under api/models/<repo>/tree/main, files under
 * <repo>/resolve/main/), and a fake `curl` on PATH records what a token-bearing run would send.
 */
#include "cli/model_catalog.h"
#include "model_pull_fixture.h"

static void test_ref_parse(void) {
    PzModelRef r;
    TEST_ASSERT(pz_model_ref_parse("acme/tiny-GGUF", &r) == 0 && !strcmp(r.owner, "acme") &&
                    !strcmp(r.repo, "tiny-GGUF") && r.quant[0] == '\0',
                "owner/repo");
    TEST_ASSERT(pz_model_ref_parse("acme/tiny.v2:Q4_K_M", &r) == 0 && !strcmp(r.quant, "Q4_K_M"),
                "owner/repo:quant");
    const char *bad[] = {
        "",           "acme",    "acme/",           "/tiny",        "acme/tiny/x",
        "../tiny",    "acme/..", ".hid/den",        "acme/tiny:",   "acme/tiny:a/b",
        "acme/ti ny", "a:b/c",   "acme/tiny:Q4;rm", "./model.gguf", "acme/ti\nny"};
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++)
        TEST_ASSERT(pz_model_ref_parse(bad[i], &r) != 0, bad[i]);
}

static void test_names_and_quants(void) {
    TEST_ASSERT(pz_gguf_name_ok("m-Q4_K_M.gguf"), "plain name");
    TEST_ASSERT(!pz_gguf_name_ok("../m.gguf") && !pz_gguf_name_ok("a/b.gguf"), "no path parts");
    TEST_ASSERT(!pz_gguf_name_ok(".m.gguf") && !pz_gguf_name_ok("m.bin"), "hidden / not gguf");
    TEST_ASSERT(!pz_gguf_name_ok("mmproj-F16.gguf"), "projector is not a model");
    TEST_ASSERT(!pz_gguf_name_ok("m-00001-of-00003.gguf"), "a shard is not a whole model");
    TEST_ASSERT(pz_name_has_quant("Foo-7B-q4_k_m.gguf", "Q4_K_M"), "case-insensitive");
    TEST_ASSERT(!pz_name_has_quant("Foo-7B-Q4_K_M.gguf", "Q4_K"), "a prefix of a quant is not it");
    TEST_ASSERT(!pz_name_has_quant("Foo-7B-Q4_K_M.gguf", "Q4"), "nor is a fragment");
    TEST_ASSERT(pz_name_has_quant("model.i2_s.gguf", "i2_s"), "dot separated");
}

static void test_ambiguous(void) {
    const char *two[] = {"a-Q8_0.gguf", "b-Q8_0.gguf", "a-Q4_0.gguf"};
    TEST_ASSERT_EQ(pz_select_file(two, 3, "Q8_0"), PZ_SEL_AMBIGUOUS, "two files, one quant");
    TEST_ASSERT_EQ(pz_select_file(two, 3, "Q4_0"), 2, "one file for its quant");
    TEST_ASSERT_EQ(pz_select_file(two, 3, "Q2_K"), PZ_SEL_NONE, "no file for a quant");
    TEST_ASSERT_EQ(pz_select_file(two, 3, NULL), PZ_SEL_AMBIGUOUS, "no default among three");
    TEST_ASSERT_EQ(pz_select_file(two, 0, NULL), PZ_SEL_NONE, "empty");
    char err[256];
    PzRepoFile f;
    const char *zero = "[{\"type\":\"file\",\"size\":0,\"lfs\":{\"oid\":"
                       "\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"},"
                       "\"path\":\"z.gguf\"}]";
    TEST_ASSERT(pz_repo_pick(zero, NULL, &f, err, sizeof(err)) != 0, "a zero-byte file is refused");
}

static const char *kListing =
    "[{\"type\":\"directory\",\"path\":\"sub\"},"
    "{\"type\":\"file\",\"size\":10,\"lfs\":{\"oid\":\"%s\"},\"path\":\"m-Q4_K_M.gguf\"},"
    "{\"type\":\"file\",\"size\":20,\"lfs\":{\"oid\":\"%s\"},\"path\":\"m-Q8_0.gguf\"},"
    "{\"type\":\"file\",\"size\":30,\"path\":\"m-Q2_K.gguf\"},"
    "{\"type\":\"file\",\"size\":40,\"lfs\":{\"oid\":\"%s\"},\"path\":\"../evil-Q3.gguf\"},"
    "{\"type\":\"file\",\"size\":50,\"lfs\":{\"oid\":\"%s\"},\"path\":\"mmproj-F16.gguf\"}]";

static void test_pick(void) {
    char a[65], b[65], json[1500], err[512];
    memset(a, 'a', 64), a[64] = '\0';
    memset(b, 'B', 64), b[64] = '\0';
    snprintf(json, sizeof(json), kListing, a, b, a, a);
    PzRepoFile f;
    TEST_ASSERT(
        pz_repo_pick(json, "Q8_0", &f, err, sizeof(err)) == 0 && !strcmp(f.file, "m-Q8_0.gguf") &&
            f.bytes == 20 &&
            !strcmp(f.sha256, "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
        "quant picks its file, checksum lower-cased");
    TEST_ASSERT(pz_repo_pick(json, NULL, &f, err, sizeof(err)) == 0 &&
                    !strcmp(f.file, "m-Q4_K_M.gguf"),
                "no quant takes Q4_K_M when there is a choice");
    TEST_ASSERT(pz_repo_pick(json, "Q2_K", &f, err, sizeof(err)) != 0 && strstr(err, "available"),
                "a file without LFS checksum is not offered");
    TEST_ASSERT(pz_repo_pick(json, "Q3", &f, err, sizeof(err)) != 0, "a path-like name is refused");
    TEST_ASSERT(pz_repo_pick(json, "F16", &f, err, sizeof(err)) != 0, "mmproj is refused");
    TEST_ASSERT(pz_repo_pick("{\"error\":\"nope\"}", NULL, &f, err, sizeof(err)) != 0,
                "not a listing");
    TEST_ASSERT(pz_repo_pick("[{\"type\":\"file\",\"path\":\"README.md\"}]", NULL, &f, err,
                             sizeof(err)) != 0 &&
                    strstr(err, "no usable"),
                "no gguf at all");
}

static void test_pull_and_verify(void) {
    unsigned char img[IMG_SIZE];
    char text[2048], path[1024], got[IMG_SIZE];
    new_world();
    make_gguf(img, sizeof(img), "llama", 1);
    hub_add("tiny-Q8_0.gguf", img, sizeof(img), NULL, 1);
    TEST_ASSERT_EQ(pull(REPO ":Q8_0", NULL, text, sizeof(text), path), 0, "pull succeeds");
    TEST_ASSERT(get_file(path, (char *)got, sizeof(got)) == sizeof(img) &&
                    !memcmp(got, img, sizeof(img)),
                "the file is the hub's bytes");
    char part[1100];
    snprintf(part, sizeof(part), "%s.part", path);
    TEST_ASSERT(!exists(part), "no part file left");
    TEST_ASSERT(strstr(path, "/acme/tiny-GGUF/tiny-Q8_0.gguf") != NULL, "stored under owner/repo");
    TEST_ASSERT_EQ(pull(REPO, NULL, text, sizeof(text), path), 0, "no quant: the single file");
    TEST_ASSERT(strstr(text, "Already downloaded and verified") != NULL, "second pull reuses it");
    /* a damaged copy under the final name is replaced, not trusted */
    img[100] ^= 1;
    put_file(path, img, sizeof(img));
    img[100] ^= 1;
    TEST_ASSERT_EQ(pull(REPO, NULL, text, sizeof(text), path), 0, "a damaged local file is fixed");
    TEST_ASSERT(get_file(path, got, sizeof(got)) == sizeof(img) && !memcmp(got, img, sizeof(img)),
                "and now matches");
}

static void test_checksum_mismatch(void) {
    unsigned char img[IMG_SIZE];
    char text[2048], path[1024], bad[65];
    new_world();
    make_gguf(img, sizeof(img), "llama", 2);
    memset(bad, '0', 64), bad[64] = '\0';
    hub_add("tiny-Q8_0.gguf", img, sizeof(img), bad, 1);
    TEST_ASSERT(pull(REPO, NULL, text, sizeof(text), path) != 0, "wrong checksum is refused");
    char part[1100];
    snprintf(part, sizeof(part), "%s.part", path);
    TEST_ASSERT(!exists(path) && !exists(part), "neither the file nor a part file is kept");
}

static void test_resume(void) {
    unsigned char img[IMG_SIZE];
    char text[2048], path[1024], part[1100], got[IMG_SIZE];
    new_world();
    make_gguf(img, sizeof(img), "llama", 3);
    hub_add("tiny-Q8_0.gguf", img, sizeof(img), NULL, 1);
    snprintf(path, sizeof(path), "%s/acme/tiny-GGUF/tiny-Q8_0.gguf", g_models);
    snprintf(part, sizeof(part), "%s.part", path);
    put_file(part, img, 25000);
    TEST_ASSERT_EQ(pull(REPO, NULL, text, sizeof(text), path), 0, "resumes a partial file");
    TEST_ASSERT(strstr(text, "Resuming") != NULL, "and says so");
    TEST_ASSERT(get_file(path, got, sizeof(got)) == sizeof(img) && !memcmp(got, img, sizeof(img)),
                "the result is the whole file");
    TEST_ASSERT(!exists(part), "part file consumed");
    /* a part file already complete is only verified, one too long is dropped */
    unlink(path);
    put_file(part, img, sizeof(img));
    TEST_ASSERT_EQ(pull(REPO, NULL, text, sizeof(text), path), 0, "complete part verified");
    unlink(path);
    unsigned char big[IMG_SIZE + 500];
    memset(big, 7, sizeof(big));
    put_file(part, big, sizeof(big));
    TEST_ASSERT_EQ(pull(REPO, NULL, text, sizeof(text), path), 0, "a too long part restarts");
    TEST_ASSERT(get_file(path, got, sizeof(got)) == sizeof(img) && !memcmp(got, img, sizeof(img)),
                "from the start");
    /* a part with wrong bytes cannot pass the checksum and is deleted, never resumed twice */
    unlink(path);
    put_file(part, big, 20000);
    TEST_ASSERT(pull(REPO, NULL, text, sizeof(text), path) != 0, "corrupt part is refused");
    TEST_ASSERT(!exists(part) && !exists(path), "and removed");
    TEST_ASSERT_EQ(pull(REPO, NULL, text, sizeof(text), path), 0, "the next run starts afresh");
}

static void test_refusals(void) {
    unsigned char img[IMG_SIZE];
    char text[2048], path[1024];
    new_world();
    make_gguf(img, sizeof(img), "llama", 4);
    TEST_ASSERT(pull("acme/missing", NULL, text, sizeof(text), path) != 0, "unknown repository");
    hub_add("a-Q4_K_M.gguf", img, sizeof(img), NULL, 1);
    hub_add("a-Q8_0.gguf", img, sizeof(img), NULL, 1);
    hub_add("a-Q2_K.gguf", img, sizeof(img), NULL, 0);
    TEST_ASSERT(pull(REPO ":Q5_K_S", NULL, text, sizeof(text), path) != 0, "no such quant");
    TEST_ASSERT(pull(REPO ":Q2_K", NULL, text, sizeof(text), path) != 0,
                "no checksum, no download");
    PzModelRef ref;
    PzPullOpts o = {g_models, "ftp://example.org", NULL};
    pz_model_ref_parse(REPO, &ref);
    TEST_ASSERT(pz_pull_model(&o, &ref, stdout, path, sizeof(path)) != 0, "ftp endpoint refused");
    o.endpoint = "http://example.org";
    TEST_ASSERT(pz_pull_model(&o, &ref, stdout, path, sizeof(path)) != 0, "remote http refused");
}

/* A fake curl: records its argv and the -K config (with its mode), then writes an empty file. */
static void test_token_handling(void) {
    char bin[300], old_path[4096], new_path[5000], text[512], dest[400];
    snprintf(bin, sizeof(bin), "%s/bin", g_root);
    mkdir(bin, 0700);
    install_fake_curl(bin);
    const char *old = getenv("PATH");
    snprintf(old_path, sizeof(old_path), "%s", old ? old : "/usr/bin:/bin");
    snprintf(new_path, sizeof(new_path), "%s:%s", bin, old_path);
    setenv("PATH", new_path, 1);
    snprintf(dest, sizeof(dest), "%s/out.bin", g_root);
    PzFetch f = {"https://huggingface.co/x", dest, "https", "hf_SECRET_token-123", 0, 0};
    TEST_ASSERT_EQ(pz_fetch(&f), 0, "fake curl ran");
    char argv[1024], cfg[512], mode[16];
    snprintf(text, sizeof(text), "%s/argv.txt", bin);
    argv[get_file(text, argv, sizeof(argv) - 1)] = '\0';
    snprintf(text, sizeof(text), "%s/cfg.txt", bin);
    cfg[get_file(text, cfg, sizeof(cfg) - 1)] = '\0';
    snprintf(text, sizeof(text), "%s/mode.txt", bin);
    mode[get_file(text, mode, sizeof(mode) - 1)] = '\0';
    TEST_ASSERT(strstr(argv, "hf_SECRET") == NULL, "the token is not on the command line");
    TEST_ASSERT(strstr(cfg, "Bearer hf_SECRET_token-123") != NULL, "it reaches curl in a config");
    TEST_ASSERT(strncmp(mode, "600", 3) == 0, "the config is private");
    snprintf(text, sizeof(text), "%s.curlcfg", dest);
    TEST_ASSERT(!exists(text), "and removed afterwards");
    TEST_ASSERT(strstr(argv, "--proto =https") != NULL, "the scheme is pinned");
    f.proto = "file";
    TEST_ASSERT_EQ(pz_fetch(&f), 0, "a file endpoint runs");
    snprintf(text, sizeof(text), "%s/cfg.txt", bin);
    unlink(text);
    TEST_ASSERT_EQ(pz_fetch(&f), 0, "again");
    TEST_ASSERT(!exists(text), "no token config for a non-https scheme");
    f.proto = "https";
    f.token = "bad token\"; url = \"x";
    TEST_ASSERT_EQ(pz_fetch(&f), PZ_FETCH_BAD_TOKEN, "a token that could inject config is refused");
    TEST_ASSERT(pz_token_ok("hf_abcDEF012-_.~+/=") && !pz_token_ok("") && !pz_token_ok("a b"),
                "token alphabet");
    setenv("PATH", old_path, 1);
}

static void test_list_and_run(void) {
    unsigned char img[IMG_SIZE];
    char text[4096], path[1024], full[1700];
    new_world();
    make_gguf(img, sizeof(img), "qwen2", 5);
    hub_add("tiny-Q8_0.gguf", img, sizeof(img), NULL, 1);
    TEST_ASSERT_EQ(pull(REPO, NULL, text, sizeof(text), path), 0, "pull for list");
    snprintf(full, sizeof(full), "%s/starter-model.gguf", g_models);
    make_gguf(img, 8000, "llama", 6);
    put_file(full, img, 8000);
    snprintf(full, sizeof(full), "%s/acme/other/x.gguf.part", g_models);
    put_file(full, img, 3000);
    snprintf(full, sizeof(full), "%s/junk.gguf", g_models);
    put_file(full, "not a model at all, just text", 29);
    FILE *out = tmpfile();
    int n     = pz_models_list(g_models, out);
    rewind(out);
    text[fread(text, 1, sizeof(text) - 1, out)] = '\0';
    fclose(out);
    TEST_ASSERT_EQ(n, 4, "four rows");
    TEST_ASSERT(strstr(text, "acme/tiny-GGUF/tiny-Q8_0.gguf") && strstr(text, "qwen2"),
                "pulled model with arch");
    TEST_ASSERT(strstr(text, "starter-model.gguf") && strstr(text, "llama"),
                "starter model with arch");
    const char *row = strstr(text, "x.gguf.part");
    TEST_ASSERT(row && strstr(row, "  - (unfinished download)"),
                "a partial's header is not parsed");
    TEST_ASSERT(strstr(text, "unfinished download") != NULL, "a partial download is marked");
    TEST_ASSERT(strstr(text, "unreadable") != NULL, "a file that is not GGUF is flagged");
    TEST_ASSERT(strstr(text, "MB") != NULL, "sizes shown");
    /* pz run: a pulled name resolves to its path without any network */
    setenv("XDG_DATA_HOME", g_root, 1);
    char dir[400];
    snprintf(dir, sizeof(dir), "%s/project-zero", g_root);
    mkdir(dir, 0700);
    snprintf(full, sizeof(full),
             "rm -rf '%s/project-zero/models' && ln -s '%s' '%s/project-zero/models'", g_root,
             g_models, g_root);
    if (system(full) != 0) fprintf(stderr, "link failed\n");
    char *argv[] = {"pz", "run", REPO ":q8_0", "--prompt", "hi", NULL};
    char **v     = NULL;
    setenv("PZ_HF_ENDPOINT", "file:///nonexistent", 1);
    int argc = pz_run_prepare(5, argv, &v);
    TEST_ASSERT_EQ(argc, 5, "run keeps the argument count");
    TEST_ASSERT(v && !strcmp(v[1], "--model") && strstr(v[2], "tiny-Q8_0.gguf") &&
                    !strcmp(v[4], "hi"),
                "run becomes --model <path> + the flags");
    pz_run_argv_free(v);
    char *bad1[] = {"pz", "run", NULL};
    TEST_ASSERT(pz_run_prepare(2, bad1, &v) < 0, "run needs a model");
    char *bad2[] = {"pz", "run", "acme/none", "--prompt", "x", NULL};
    TEST_ASSERT(pz_run_prepare(5, bad2, &v) < 0, "an unknown model is pulled, fails offline");
    unsetenv("PZ_HF_ENDPOINT");
    unsetenv("XDG_DATA_HOME");
}

/* PZ_MODELS_DIR moves the models folder; unset or empty falls back to the data home. */
static void test_models_dir_env(void) {
    char dir[256];
    setenv("XDG_DATA_HOME", "/tmp/pz-data", 1);
    setenv("PZ_MODELS_DIR", "/mnt/big/models", 1);
    TEST_ASSERT_EQ(pz_models_dir(dir, sizeof(dir)), 0, "resolves");
    TEST_ASSERT(!strcmp(dir, "/mnt/big/models"), "PZ_MODELS_DIR is used as given");
    TEST_ASSERT(pz_models_dir(dir, 4) != 0, "a path that does not fit is refused");
    setenv("PZ_MODELS_DIR", "", 1);
    TEST_ASSERT_EQ(pz_models_dir(dir, sizeof(dir)), 0, "empty falls back");
    TEST_ASSERT(!strcmp(dir, "/tmp/pz-data/project-zero/models"), "to the data home");
    unsetenv("PZ_MODELS_DIR");
    unsetenv("XDG_DATA_HOME");
}

int main(void) {
    unsetenv("PZ_MODELS_DIR"); /* the caller's setting must not steer the tests below */
    snprintf(g_root, sizeof(g_root), "/tmp/pz_pull_XXXXXX");
    if (!mkdtemp(g_root)) return 1;
    test_ref_parse();
    test_names_and_quants();
    test_pick();
    test_ambiguous();
    test_pull_and_verify();
    test_checksum_mismatch();
    test_resume();
    test_refusals();
    test_token_handling();
    test_list_and_run();
    test_models_dir_env();
    char cmd[400];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", g_root);
    if (system(cmd) != 0) fprintf(stderr, "cleanup failed\n");
    TEST_SUMMARY();
}
