#ifndef TN_CLI_MODEL_REF_H
#define TN_CLI_MODEL_REF_H

/*
 * cli/model_ref — a model named as `<owner>/<repo>[:<quant>]` (2026-12-24, issue #132): the
 * syntax, which .gguf file of a repository a quant selects, and where a pulled file lives
 * (`<models dir>/<owner>/<repo>/<file>.gguf`). Everything that arrives from the network (the
 * repository listing, its file names) is checked here before it can become a path.
 */

#include <stddef.h>

#define PZ_REF_SEG_MAX 96
#define PZ_QUANT_MAX 40
#define PZ_FILE_MAX 200

typedef struct {
    char owner[PZ_REF_SEG_MAX + 1];
    char repo[PZ_REF_SEG_MAX + 1];
    char quant[PZ_QUANT_MAX + 1]; /* "" = not given */
} PzModelRef;

/* The file a listing selected. */
typedef struct {
    char file[PZ_FILE_MAX + 1];
    char sha256[65]; /* lower case, from the repository's LFS metadata */
    long long bytes;
} PzRepoFile;

/* Selection results other than an index. */
#define PZ_SEL_NONE (-1)
#define PZ_SEL_AMBIGUOUS (-2)

/* Writes a, b and c one after another into buf; 0, or -1 (buf then holds "") when they do not fit.
 * Any of them may be "". The one place a path or URL is built from parts that come from outside. */
int pz_cat3(char *buf, size_t n, const char *a, const char *b, const char *c);

/* Parses `owner/repo` or `owner/repo:quant`. Returns 0, or -1 when the text is not a reference
 * (a path, a bad character, an empty part, "." / ".." parts). */
int pz_model_ref_parse(const char *text, PzModelRef *out);

/* 1 when `name` is a plain .gguf file name this program would store: letters, digits and
 * `._+-`, not hidden, not a multimodal projector (mmproj) and not one shard of a split model. */
int pz_gguf_name_ok(const char *name);

/* 1 when `quant` (case-insensitive) is a whole dash- or dot-separated part of the file name. */
int pz_name_has_quant(const char *name, const char *quant);

/* Which of names[0..n) a quant selects: the one index, PZ_SEL_NONE or PZ_SEL_AMBIGUOUS. With no
 * quant the only file is chosen, else the only Q4_K_M one. */
int pz_select_file(const char *const *names, int n, const char *quant);

/* Picks the file out of the JSON listing the Hub returns for a repository's file tree. 0 on
 * success; -1 with a plain-language reason in err (no .gguf, ambiguous, no checksum, ...). */
int pz_repo_pick(const char *tree_json, const char *quant, PzRepoFile *out, char *err, size_t errn);

/* `<models_dir>/<owner>/<repo>` (dir) into buf; 0, or -1 when it does not fit. */
int pz_ref_dir(const char *models_dir, const PzModelRef *ref, char *buf, size_t n);

/* Finds the pulled file for a reference in models_dir: 0 and its path in `path`, PZ_SEL_NONE when
 * nothing matches, PZ_SEL_AMBIGUOUS when several do. */
int pz_model_resolve_local(const char *models_dir, const PzModelRef *ref, char *path, size_t n);

#endif /* TN_CLI_MODEL_REF_H */
