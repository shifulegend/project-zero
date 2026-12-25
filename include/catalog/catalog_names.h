#ifndef TN_CATALOG_CATALOG_NAMES_H
#define TN_CATALOG_CATALOG_NAMES_H

/*
 * catalog/catalog_names — the checks a manifest's repository, file and quant names go through
 * (2026-12-25). They are the same rules `pz pull` applies to what it reads from the hub
 * (cli/model_ref: pz_model_ref_parse, pz_gguf_name_ok, pz_name_has_quant), restated here because
 * the catalogue is a layer below the CLI and may not include it. tests/test_catalog_names.c
 * compares the two on a corpus so they cannot drift apart.
 */

#define CAT_SEG_MAX 96   /* owner or repo */
#define CAT_QUANT_MAX 40 /* as PZ_QUANT_MAX */
#define CAT_FILE_MAX 200 /* as PZ_FILE_MAX */

/* "owner/repo" (no quant): two safe segments (letters, digits, `._-`, not starting with '.'). */
int catalog_name_repo_ok(const char *s);
/* A quant: 1..CAT_QUANT_MAX letters, digits, `._-`. */
int catalog_name_quant_ok(const char *s);
/* A plain .gguf file name this program would store (not hidden, not mmproj, not a split shard). */
int catalog_name_file_ok(const char *s);
/* 1 when `quant` (case-insensitive) is a whole dash- or dot-separated part of the file name. */
int catalog_name_has_quant(const char *name, const char *quant);

#endif /* TN_CATALOG_CATALOG_NAMES_H */
