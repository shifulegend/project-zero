# Model catalogue: maintainer guide

`catalog/catalog.json` is the list of models `pz catalog` shows, grouped by
family, with one recommended file per model. It is generated, never edited by
hand, from `catalog/seeds.toml` (what to list) and Hugging Face (what exists).
The manifest layout is schema 1; `tools/check_catalog.py` is its validator.

## Files

| File | Role |
|---|---|
| `catalog/seeds.toml` | Curated families, models, quants, support level |
| `catalog/catalog.json` | Generated manifest (committed) |
| `tools/catalog_gen.py` | Seeds + Hugging Face to `catalog.json` |
| `tools/catalog_hub.py` | Hugging Face client used by the generator |
| `tools/check_catalog.py` | Validates a `catalog.json` against schema 1 |
| `tests/fixtures/catalog_gen/` | Canned Hub answers for the tests |

## Add a family or a model

1. Find an ungated Hugging Face repo that holds the GGUF files at its root,
   with a licence that allows redistribution. Open its file list and note the
   exact quant labels in the file names.
2. Add a `[[family]]` (id, name, vendor, one-line blurb) and one
   `[[family.model]]` per model to `catalog/seeds.toml`: `id` (stable, lower
   case, never reused), `name`, `repo`, `quants`, `recommended` (one of
   `quants`), `support` and `tags`.
3. Set `support` honestly. `tested` only for a model and quant listed as
   tested in the README "Models" table, and then list only those quants.
   `expected` when the architecture loads the same way but no run was made.
   `unknown` otherwise.
4. Add `license = { spdx = "...", url = "https://..." }` when the Hub shows no
   licence. A Hub licence of `other` is recorded by its `license_name`.
5. Regenerate (below) and review the diff.

A quant label must match the tensors in the file: the generator reads the GGUF
header and stops when a file named `Q4_0` holds no `Q4_0` tensors.

## Regenerate

```bash
python3 tools/catalog_gen.py            # reads seeds.toml, writes catalog.json
python3 tools/check_catalog.py          # schema 1 check
python3 -m pytest tools/test_catalog_gen.py tools/test_check_catalog.py
```

For each model the generator lists the repo root (size and LFS sha256 of every
file), pins `source.revision` to the commit sha, downloads only the GGUF header
of each chosen file with a Range request (256 KiB, growing to 16 MiB; the
redirect to the CDN is followed and the token never leaves huggingface.co),
and reads the architecture, parameter count, context length and tensor types.
`min_ram_gb` is the file size plus an f16 KV cache for 4096 tokens plus 0.3 GB,
rounded up to 0.1 GB. A full run takes several minutes because some headers
carry large vocabularies.

Options: `--seeds`, `--out`, `--token` (default `$HF_TOKEN`, raises the rate
limit), `--offline-fixtures DIR` (canned answers, no network). A `429` answer
is retried after the wait its `RateLimit` or `Retry-After` header names.

Each run bumps `catalog_version` by one over the file it overwrites, sets
`generated_at` to now and `expires_at` 31 days later. Clients refuse an
expired manifest and a lower `catalog_version` than they have seen, so
regenerate at least monthly.

## Review the diff

- Only the models you meant to touch changed; `revision`, `bytes` and
  `sha256` change together when a repo is updated.
- `min_ram_gb`, `params` and `context_length` look plausible for the model.
- A `tested` model is still tested per the README.
- No `gated: true` entry, no `http://` URL.

## Publish

Commit `catalog/catalog.json` with the seeds. To serve it to clients, either
attach it to a GitHub release as an asset, or push it to a branch named
`catalog` and serve the raw URL
(`https://raw.githubusercontent.com/<owner>/<repo>/catalog/catalog.json`).
Published releases stay immutable; a new catalogue is a new file at the same
URL (the branch) or a new asset, never an edit of an old release.

## How clients treat it

- The binary carries a snapshot of `catalog/catalog.json`; it is the floor and
  is always accepted.
- A refreshed copy is used only when it is schema 1, has a higher
  `catalog_version` than any seen, is not expired, and passes field checks.
- This catalogue is not signed. Signing (a detached Ed25519 signature) is
  added together with the refresh in a later phase; until then the manifest
  is only as trustworthy as the HTTPS host that serves it.
- The `sha256` of each file is compared with the Hub's LFS oid at download.

## Automation

CI is not run for this repository, so regenerate by hand with the commands
above. An optional workflow that opens a regeneration pull request each month
is in [`docs/catalog-regenerate.workflow.yml`](catalog-regenerate.workflow.yml);
copy it to `.github/workflows/` to enable it.
