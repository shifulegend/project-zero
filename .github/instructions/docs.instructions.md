---
applyTo: "docs/**,**/*.md"
---
# Copilot scoped rules: docs

<!-- Generated from .claude/rules/docs.md by tools/sync_ai_adapters.py; edit that file and re-run the script (CI checks this copy). -->

Adapter for `docs/ai/` policy — read `docs/ai/tool-sync-policy.md` and `commit-log-guidance.md`.

- `docs/ai/**` is canonical; this and all adapter files are dynamic — update proactively, no prompt needed.
- Document non-obvious decisions/risks/workarounds in code comments **with a timestamp**.
- On a durable lesson: update `docs/ai/**` first → sync adapters (Claude/Copilot/Antigravity,
  incl. keeping `gemini/GEMINI.md` ⇄ `AGENTS.md`) → record in `docs/ai/change-trace.md`.
- Scoped rules have one source: `.claude/rules/*.md`. `.agents/rules/*.md` and
  `.github/instructions/*.instructions.md` are generated from it by `tools/sync_ai_adapters.py`
  (CI runs `--check`), so edit the `.claude/rules` file and regenerate.
- Keep docs concise, factual, repository-specific; follow existing report style.
- Mark unknowns as TODO / UNKNOWN / ASSUMPTION rather than guessing a command or architecture
  detail (a wrong doc misleads for longer than a gap does).
- README benchmark table (bottom of `README.md`): after any benchmark, put the
  latest numbers in it in the same commit, keeping the fixed format —
  `engineering-rules.md` § README benchmark table.
- **Changelog** (`docs/ai/changelog-guidance.md`): every user-facing change adds one imperative line
  under `## [Unreleased]` in `CHANGELOG.md` in the same commit (Keep a Changelog sections, order
  Changed/Deprecated/Removed/Added/Fixed/Security; `**Breaking:**` prefix + what to do; deprecations
  name replacement + removal release; perf claims carry numbers). `tools/changelog.py check` passes
  (it is a CI gate).
- **Releases** (`docs/RELEASING.md` § Maintaining published releases): published releases are
  immutable (no asset replacement, tag moves or note rewrites — fixes ship as a new version);
  triage every landed fix against the latest release; security fixes via a private advisory.
- **README review** (DoD #7): any commit with a user-facing change (it has a CHANGELOG
  `[Unreleased]` line) re-reads `README.md` and fixes what it made stale, in the same commit --
  flags vs `./pz --help`, links resolve, numbers match their source, phase status matches the plan.
- **Reader-facing docs style** (`engineering-rules.md` DoD #7, 2026-10-29): README, BENCHMARK,
  INSTALL and benchmark-folder READMEs say only what the reader needs. No "real"/"honest"/"genuine",
  no investigation narrative or process detail (link the report), best-of-N numbers only.
