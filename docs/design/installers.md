# Installer design (Linux and Windows)

Status: agreed direction, 2026-12-25. Synthesised from five AI-agent reviews
(Windows packaging, Linux packaging, install experience, supply-chain security,
release engineering). Claims about Windows rest on MinGW and wine only; nothing
has run on real Windows.

## Release hold

Version `v0.3.0`, GitHub prerelease. It is not cut before all of these are in:

1. the remaining model-catalogue work (#150) and PR #152;
2. start-without-a-model (empty start, "Use" in the web UI, `/use` in the REPL,
   catalogue ids in `pz run`);
3. the installers below.

## Assets

| Asset | Tool |
|---|---|
| `project-zero-<v>-x86_64-unknown-linux-gnu.tar.gz` | `make dist` |
| `.deb` and `.rpm` | one nfpm config |
| `install.sh` | shell |
| `project-zero-<v>-x86_64-pc-windows-gnu.zip` | portable |
| `...-pc-windows-gnu-setup.exe` | NSIS, built on Linux |
| `SHA256SUMS` (every asset), `sbom.cdx.json` | `tools/gen_sbom.py` |

Not now: MSIX (needs a trusted signature), MSI (`wixl` cannot edit PATH), Inno
Setup (compiler is a Windows program), AppImage, Snap, Flatpak, UPX.

## Must have

Linux build
- Build against glibc 2.35 or older (`ubuntu:22.04`, or `zig cc` after an A/B
  benchmark). A build on Ubuntu 24.04 needs 2.38 and would not start on 22.04
  or Debian 12. Gate: `objdump -T pz` shows no newer `GLIBC_` symbol.
- A processor without AVX2 must get a message, not `SIGILL`, when it loads a
  dense model (seen under `qemu -cpu Nehalem`).

`install.sh` (first batch done 2026-12-25)
- Done: `main()` wrapper, run the new binary before replacing the old one, CPU
  check, plain-http redirect refusal under wget, safe prefix handling.
- Open: glibc and disk preflight, `[1/4]` progress steps, shell completions,
  warn when another `pz` is earlier on `PATH`.

Windows setup
- Per user, no administrator, `%LOCALAPPDATA%\Programs\ProjectZero`, silent
  `/S` and `/D=`, upgrade in place, never delete settings or models.
- Edit `PATH` with a long-value-safe plug-in; plain NSIS strings stop at 1024
  characters and can destroy a long `PATH`. Test with more than 4000.
- Start menu entry opens a terminal or starts the server and chat page.
- `pz.exe` needs: model downloads (`curl.exe` by full path), `calibration.bin`
  moved out of the current directory, `<exec>` refused until safe, a UTF-8
  manifest for non-ASCII paths.

First run (both)
- The installer never bundles or silently downloads a model. After install,
  `pz` starts without a model; the person picks one in the web UI ("Use") or
  the REPL (`/use`). The installer's last screen only has to start pz.

Trust
- Unsigned: say so. SmartScreen warns and Smart App Control may block; never
  suggest turning protections off.
- Restore Actions; publish from `release.yml` with build provenance; enable
  GitHub immutable releases (repository setting).
- Reproducible archives: `SOURCE_DATE_EPOCH`, sorted `tar`, `gzip -n`,
  `-Wl,--no-insert-timestamp`.

Cleanup due in 0.3.0
- Remove the `adaptive_ai_engine` alias.

## Test gate

Linux: fresh install, upgrade from 0.2.0, uninstall, tamper refusal, paths with
spaces, on Ubuntu 22.04, 24.04 and Debian 12. Windows under wine: silent
install, upgrade, uninstall, `PATH` added once and removed, golden output,
server. Release notes say "tested under wine only" until someone runs it on a
real Windows PC.

## Decisions for the owner

- Code signing (paid; Azure Artifact Signing is about 10 USD a month) or ship
  unsigned.
- Smoke test on a real Windows PC before publishing.
- Publisher name shown in Add/Remove Programs.
