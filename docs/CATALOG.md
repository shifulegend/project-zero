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
| `tools/catalog_sign.py` | Offline Ed25519 signer (pure Python, RFC 8032) |
| `tests/fixtures/catalog_gen/` | Canned Hub answers for the tests |
| `tests/fixtures/catalog_sign/` | TEST-key signed manifests for the refresh tests |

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

## Sign and publish

The list is served as two files that are published together: `catalog.json` and
`catalog.json.sig`, the raw 64-byte Ed25519 signature over the exact bytes of
`catalog.json` (never over a re-serialisation). Signing happens **offline, on a
maintainer's machine**. The private key is never in this repository, in CI or in
a release; only TEST keys are (`tests/fixtures/catalog_sign/`, seeds named
`TEST_ONLY_*`).

One-time key setup:

```bash
python3 tools/catalog_sign.py keygen ~/secure/pz-catalog.seed   # private: 32 bytes, hex
python3 tools/catalog_sign.py pubkey ~/secure/pz-catalog.seed   # public key as hex and as C bytes
```

Paste the C bytes into slot 0 of `catalog_embedded_keys` in
`src/catalog/catalog_keys.c` and ship a release. Until a slot holds a real
key (an all-zero slot means
"not set" and never matches), pz refuses every manifest fetched from the
network; the built-in list and a `$PZ_CATALOG` file need no signature and keep
working. Slot 1 is the next key: put the new public key there one release before
you start signing with it, then move it to slot 0 in a later release, so a key
can be rotated without a flag day.

Every publish:

```bash
python3 tools/catalog_gen.py ...                                 # as above, bump catalog_version
python3 tools/catalog_sign.py sign ~/secure/pz-catalog.seed catalog/catalog.json  # writes .sig
python3 tools/catalog_sign.py verify <public key hex> catalog/catalog.json
```

Then push `catalog.json` and `catalog.json.sig` to the branch named `catalog`
(served as `https://raw.githubusercontent.com/<owner>/<repo>/catalog/catalog.json`,
the default `CAT_DEFAULT_URL` in `include/catalog/catalog_fetch.h`). The
signature URL is the manifest URL plus `.sig`. Push both in one commit.
Raise `catalog_version` every time (clients refuse a lower one than they
have seen) and keep `expires_at` about a month ahead, renewing it before it
passes. Published releases stay immutable; a new catalogue is a new file at the
same URL, never an edit of an old release.

## How clients treat it

- The binary carries a snapshot of `catalog/catalog.json`; it is the floor and
  is always accepted, even past its `expires_at` (the list then says so).
- Order of use: `$PZ_CATALOG` (a file; no signature needed), then the refreshed
  copy in the user cache directory (`catalog.json` + `catalog.json.sig`), then
  the built-in snapshot.
- A refreshed copy is used only when its signature verifies under an embedded
  key, it is schema 1, its `catalog_version` is not lower than the highest ever
  seen (kept in `catalog.state` in the cache directory, so wiping the cache does
  not reset it) or than the built-in list, it is not past `expires_at`, and it
  passes the field checks. A manifest that fails any of these is ignored when it
  comes from the cache and refused (with the reason, exit 1) by `--refresh`.
- A catalogue download fetches `<repo>/resolve/<source.revision>/<file>` and
  keeps the file only when its SHA-256 equals the catalogue's `sha256`; the
  Hub's file listing is not read. So `source.revision` must be the commit the
  `sha256` was taken from (the generator pins it; `tools/check_catalog.py`
  accepts a 40-hex commit or `main`, and only test catalogues use `main`). If
  the Hub no longer has the file at that commit, the download says so and asks
  for a newer list. The free disk space is checked before any request.
- A file with a k-quant, `Q8_0`, `Q2_0` or `F16` needs AVX2 on x86 (those
  kernels are built with it and called directly); `I2_S`/`TQ` ternary files run
  without it, slower. `src/catalog/catalog_cpu.c` holds this table, beside
  the Makefile's `AVX2_TUS`; keep the two in step when a kernel changes, and
  `test_catalog_cpu` fails on a quant in the catalogue it does not know.

### Refresh

- `pz catalog --refresh` downloads the newest signed list now. The list is also
  refreshed in the background by `pz catalog` and the chat `/catalog`, at most
  every `catalog-interval` hours (default 24). It never runs at startup, for
  `pz list`, for inference or a model load, and a failure is silent.
- One conditional GET of the URL (`If-None-Match` with the stored ETag),
  then one of the `.sig`. Over https only (plain `http://` only to `127.0.0.1`,
  `localhost` and `[::1]`, for tests); 5 s connect, 10 s total, 4 MiB cap, the
  files are written atomically. The only header pz sets is
  `User-Agent: pz/<version>`; no identifier, no model names, no cookies.
- Switches are settings, not flags of `pz catalog`: `no-catalog-refresh`
  (`pz config set no-catalog-refresh true`, or `PZ_NO_CATALOG_REFRESH=true`)
  turns the background refresh off. `DO_NOT_TRACK=1` and `CI` turn it off too.
  `PZ_OFFLINE=1` (or `pz catalog --offline`) stops every refresh including
  `--refresh`. A set `$PZ_CATALOG` also stops the background one.
  `catalog-url` (`PZ_CATALOG_URL`) uses another host (a mirror);
  `catalog-interval` (1 to 8760 hours, `PZ_CATALOG_INTERVAL`) changes the
  period. The server takes all three as flags of the same names.
- `PZ_CATALOG_PUBKEY=<64 hex>` adds one more trusted public key to the embedded
  ones (for a private mirror you sign yourself, and for tests). It only adds a
  key; it cannot turn the check off.

## Automation

CI is not run for this repository, so regenerate by hand with the commands
above. An optional workflow that opens a regeneration pull request each month
is in [`docs/catalog-regenerate.workflow.yml`](catalog-regenerate.workflow.yml);
copy it to `.github/workflows/` to enable it.
