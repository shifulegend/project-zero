/*
 * tests/test_model_pull_pinned.c — a catalogue pull (issue #150): the pinned revision's bytes,
 * checked against the catalogue's sha256, with no listing and before any network request a disk
 * check; refusals for wrong bytes, a missing pin and malformed names.
 */
#include "model_pull_fixture.h"

#define PIN_REV "0123456789abcdef0123456789abcdef01234567"

/* Puts bytes at <repo>/resolve/<rev>/<name> only (no listing). */
static void hub_put_at(const char *rev, const char *name, const unsigned char *img, size_t size) {
    char path[600];
    snprintf(path, sizeof(path), "%s/%s/resolve/%s/%s", g_hub, REPO, rev, name);
    put_file(path, img, size);
}

static int pull_pinned(const PzPinnedFile *pin, char *path) {
    PzModelRef ref;
    PzPullOpts o = {g_models, g_endpoint, NULL};
    FILE *out    = tmpfile();
    pz_model_ref_parse(REPO ":Q8_0", &ref);
    int rc = pz_pull_pinned(&o, &ref, pin, out, path, 1024);
    fclose(out);
    return rc;
}

/* Issue #150 acceptance 1 and 3: a catalogue pull takes the pinned revision's bytes, checks them
 * against the catalogue's sha256, and needs no listing; owner/repo still takes main. */
static void test_pinned_pull_takes_pinned_bytes(void) {
    unsigned char pinned[IMG_SIZE], latest[IMG_SIZE];
    char path[1024], got[IMG_SIZE], hex[65], text[2048];
    new_world();
    make_gguf(pinned, sizeof(pinned), "llama", 7);
    make_gguf(latest, sizeof(latest), "llama", 8);
    hub_put_at(PIN_REV, "tiny-Q8_0.gguf", pinned, sizeof(pinned));
    snprintf(path, sizeof(path), "%s/%s/resolve/%s/tiny-Q8_0.gguf", g_hub, REPO, PIN_REV);
    sha256_file_hex(path, hex);
    PzPinnedFile pin = {PIN_REV, "tiny-Q8_0.gguf", hex, (long long)sizeof(pinned)};
    TEST_ASSERT_EQ(pull_pinned(&pin, path), 0, "pinned pull with no listing on the hub");
    TEST_ASSERT(get_file(path, got, sizeof(got)) == sizeof(pinned) &&
                    !memcmp(got, pinned, sizeof(pinned)),
                "the file is the pinned revision's bytes");
    TEST_ASSERT_EQ(pull_pinned(&pin, path), 0, "a second pinned pull reuses the verified file");
    new_world();
    hub_put_at(PIN_REV, "tiny-Q8_0.gguf", pinned, sizeof(pinned));
    hub_add("tiny-Q8_0.gguf", latest, sizeof(latest), NULL, 1);
    TEST_ASSERT_EQ(pull_pinned(&pin, path), 0, "pinned beside a different main");
    TEST_ASSERT(get_file(path, got, sizeof(got)) == sizeof(pinned) &&
                    !memcmp(got, pinned, sizeof(pinned)),
                "still the pinned bytes, not main's");
    new_world();
    hub_put_at(PIN_REV, "tiny-Q8_0.gguf", pinned, sizeof(pinned));
    hub_add("tiny-Q8_0.gguf", latest, sizeof(latest), NULL, 1);
    TEST_ASSERT_EQ(pull(REPO ":Q8_0", NULL, text, sizeof(text), path), 0, "owner/repo pull");
    TEST_ASSERT(get_file(path, got, sizeof(got)) == sizeof(latest) &&
                    !memcmp(got, latest, sizeof(latest)),
                "owner/repo still takes main");
}

/* Acceptance 2: wrong bytes at the pin leave neither the file nor a part file. */
static void test_pinned_pull_refuses_wrong_bytes(void) {
    unsigned char img[IMG_SIZE];
    char path[1024], part[1100], bad[65];
    new_world();
    make_gguf(img, sizeof(img), "llama", 9);
    hub_put_at(PIN_REV, "tiny-Q8_0.gguf", img, sizeof(img));
    memset(bad, 'a', 64), bad[64] = '\0';
    PzPinnedFile pin = {PIN_REV, "tiny-Q8_0.gguf", bad, (long long)sizeof(img)};
    TEST_ASSERT(pull_pinned(&pin, path) != 0, "a checksum mismatch is refused");
    snprintf(path, sizeof(path), "%s/%s/tiny-Q8_0.gguf", g_models, REPO);
    snprintf(part, sizeof(part), "%s.part", path);
    TEST_ASSERT(!exists(path) && !exists(part), "no final file and no part file");
}

/* A pin the hub does not have fails with nothing kept; a malformed pin never runs. */
static void test_pinned_pull_missing_revision(void) {
    char path[1024], part[1100];
    new_world();
    PzPinnedFile pin = {PIN_REV, "tiny-Q8_0.gguf",
                        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", 1000};
    TEST_ASSERT(pull_pinned(&pin, path) != 0, "a missing pinned file fails");
    snprintf(path, sizeof(path), "%s/%s/tiny-Q8_0.gguf", g_models, REPO);
    snprintf(part, sizeof(part), "%s.part", path);
    TEST_ASSERT(!exists(path) && !exists(part), "and keeps nothing");
    PzPinnedFile bad_rev = pin;
    bad_rev.revision     = "../x";
    TEST_ASSERT(pull_pinned(&bad_rev, path) != 0, "a revision with a path is refused");
    PzPinnedFile bad_file = pin;
    bad_file.file         = "a/b.gguf";
    TEST_ASSERT(pull_pinned(&bad_file, path) != 0, "a file name with a slash is refused");
}

/* Acceptance 6: the disk check refuses before any network request. */
static void test_pinned_pull_disk_check_first(void) {
    char bin[300], old_path[4096], new_path[5000], argv_file[400], path[1024];
    new_world();
    snprintf(bin, sizeof(bin), "%s/bin_disk", g_root);
    mkdir(bin, 0700);
    install_fake_curl(bin);
    snprintf(argv_file, sizeof(argv_file), "%s/argv.txt", bin);
    unlink(argv_file);
    const char *old = getenv("PATH");
    snprintf(old_path, sizeof(old_path), "%s", old ? old : "/usr/bin:/bin");
    snprintf(new_path, sizeof(new_path), "%s:%s", bin, old_path);
    setenv("PATH", new_path, 1);
    PzPinnedFile pin = {PIN_REV, "huge-Q8_0.gguf",
                        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                        4000000000000000000LL};
    TEST_ASSERT(pull_pinned(&pin, path) != 0, "a file larger than the disk is refused");
    TEST_ASSERT(!exists(argv_file), "and curl never ran");
    setenv("PATH", old_path, 1);
}

int main(void) {
    snprintf(g_root, sizeof(g_root), "/tmp/pz_pin_XXXXXX");
    if (!mkdtemp(g_root)) return 1;
    test_pinned_pull_takes_pinned_bytes();
    test_pinned_pull_refuses_wrong_bytes();
    test_pinned_pull_missing_revision();
    test_pinned_pull_disk_check_first();
    char cmd[400];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", g_root);
    if (system(cmd) != 0) fprintf(stderr, "cleanup failed\n");
    TEST_SUMMARY();
}
