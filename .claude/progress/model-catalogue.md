# Model catalogue (pz catalog): stories, schema, phases

Status: design agreed 2026-12-25 from three research reports (UX patterns of
Ollama, LM Studio,
Jan, llama.cpp, Hugging Face; auto-update and trust design; a map of the
existing code). Phases end
at a green checkpoint. Remove this file when the feature ships.

## User stories
1. As a new user, I can see the models pz supports grouped by family, with one
   recommended file
   for my RAM, so that I pick without knowing quantisation names. Check: `pz
catalog` golden,
   web UI Models panel e2e.
2. As a user, I can download a catalogue model with one command or button and
   see progress, cancel
   and resume, so that a big download is not a leap of faith. Check: pull e2e
with a `file://` hub.
3. As an expert, I can still run `pz pull owner/repo[:quant]`, `--model
   path.gguf` and every other
   existing command exactly as before. Check: all existing goldens unchanged
(args, config,
   model_catalog, model_pull), SmolLM2 greedy md5
`8df3190965f9b7971384a65605eddf3a`.
4. As a user, the list refreshes itself without being asked, never delays
   startup, works offline
   and sends nothing about me. Check: refresh tests (ETag, expiry, version
rollback, offline).
5. As a maintainer, I can regenerate the list from a curated seed file and a
   Hugging Face check,
   so that new models appear after review. Check: `tools/catalog_gen.py` run
with a stub hub.

## Rules (all phases)
- Additive only: no existing flag, route, output or golden changes.
  `model_catalog.c` (the wizard's
  starter list) is NOT touched; the new code lives in `src/catalog/` +
`include/catalog/`.
- The catalogue is data, never model facts in code. `pz pull`'s
  `owner/repo[:quant]` stays the
  one download path (`pz_pull_model`). A catalogue id with no `/` that is not a
local file resolves
  through the catalogue; anything else behaves as today.
- No network at startup or inference. Refresh only on `pz catalog --refresh`,
  the web UI Models
  panel, or a background check at most every 24 h; honours `DO_NOT_TRACK`, `CI`,
`PZ_OFFLINE`,
  and `--no-catalog-refresh`. Only plain https; HF token never goes to the
catalogue host.
- Untrusted input: size cap 4 MiB, field validation, ids/paths through
  `pz_model_ref_parse` /
  `pz_cat3`; fail closed.
- Fit is text + numbers, never colour alone ("fits / tight / too large", "4.9 GB
  of 16 GB free").

## Manifest schema 1 (`catalog.json`, UTF-8)
```json
{"schema":1,"catalog_version":1,"generated_at":"2026-12-25T00:00:00Z",
 "expires_at":"2027-01-25T00:00:00Z",
 "families":[{"id":"smollm2","name":"SmolLM2","vendor":"Hugging Face","blurb":"...",
  "arch":"llama","models":[{"id":"smollm2-1.7b","name":"SmolLM2 1.7B Instruct","params":1711376384,
   "context_length":8192,"tags":["chat"],"license":{"spdx":"apache-2.0","url":"https://..."},
   "gated":false,"support":"tested",
   "source":{"repo":"bartowski/SmolLM2-1.7B-Instruct-GGUF","revision":"<commit sha or main>"},
   "variants":[{"quant":"Q4_K_M","file":"SmolLM2-1.7B-Instruct-Q4_K_M.gguf","bytes":1055609856,
     "sha256":"<64 hex>","min_ram_gb":2.2,"recommended":true}]}]}]}
```
`support` is `tested` (verified by a pz run), `expected` (arch loads the same
way) or `unknown`.
Download = `pz_pull_model("owner/repo:quant")`; `sha256` is cross-checked
against the Hub's LFS oid.
Clients refuse `schema` > 1, `catalog_version` lower than the highest seen, and
expired manifests
(the bundled snapshot is always accepted as the floor).

## Progress
- P1 (branch `claude/catalog-p1`): done and checkpointed 2026-12-25; see the
  commits and `docs/ai/decision-log.md` (2026-12-25 catalogue entry). Open for
  later phases: the sha256 cross-check against the Hub's LFS oid, the
  `json_dom` node cap, `api`<->`catalog` layering.

- P3 REST + web UI done (branch claude/catalog-p3): see the 2026-12-25
  change-trace entry. Parked: rate limiter unchanged; jobs advance only when
  read (a closed UI leaves a finished child unreaped until the next catalogue
  request or exit); `/proc/self/exe` only, so downloads are off on other
  platforms.

## Phases
- P1 data layer + CLI + REPL:
  `src/catalog/{catalog_parse,catalog_fit,catalog_store,catalog_view}.c`,
  embedded snapshot generated from `catalog/catalog.json` by
`tools/gen_catalog_snapshot.py`,
  installed-model detection, `pz catalog [family] [--all] [--json] [--plain]
[--offline]`,
  `pz pull <catalogue-id>`, REPL `/models`, `/catalog [family]`, `/pull <n|id>`.
- P2 generator: `catalog/seeds.toml`, `tools/catalog_gen.py` (HF tree API +
  range header probe),
  `tools/check_catalog.py`, first real `catalog/catalog.json`.
- P3 REST + web UI: `GET /v1/catalog`, `POST /v1/catalog/pull` (child `pz pull`,
  progress from the
  `.part` size), `GET /v1/catalog/pull/<id>` via query, cancel; OpenAPI; Models
drawer panel.
- P4 refresh + trust: cached remote JSON (ETag, interval, atomic rename),
  version/expiry checks,
  Ed25519 detached signature (RFC 8032 vectors), `no-catalog-refresh` /
`catalog-url` config keys,
  installer text, README, docs.

## Progress
- P2 generator done (branch claude/catalog-p2): seeds,
  `tools/catalog_gen.py`, `tools/check_catalog.py`, tests, `docs/CATALOG.md`,
  first `catalog/catalog.json` (version 1). Regenerate with
  `python3 tools/catalog_gen.py && python3 tools/check_catalog.py` (about 8
  minutes, network).
- P1 data layer, `pz catalog`, `pz pull <id>` and the REPL commands done
  (branch claude/catalog-p1). Open for later phases: the sha256 cross-check
  against the Hub's LFS oid, the `json_dom` node cap, `api`/`catalog` layering.
- P4 refresh + trust done (branch claude/catalog-p4): see the change-trace and
  decision-log entries of 2026-12-25. The Hub cross-check and the json_dom
  node cap are resolved. Left for the maintainer: generate the production key
  offline and paste it into slot 0 of `src/catalog/catalog_keys.c`
  (docs/CATALOG.md, "Sign and publish"), then publish `catalog.json` + `.sig`
  on the `catalog` branch. Verify: `make test CC=gcc`, and
  `tests/e2e_catalog_refresh.sh` after `make release CC=gcc`.
- Issue #150 verdict (on PR #151's branch): pinned pulls with the catalogue's
  sha256 and a disk check first, download queue of 3, AVX2 processor fit with a
  hidden count, `pz catalog TERM` / `/catalog TERM` / `?q=`, fewer `pz catalog`
  flags, web rows with one action button and the Models button on the model
  strip. Not done yet from #150: `pz rm`, `pz pull --json` / `-y`,
  `--details`, `ui.linear` / `PZ_LINEAR`, the line-based progress renderer,
  lock files and the `.pz.json` record, the TTY confirmation, `pz run <id>`,
  "update available", the Playwright axe check.
