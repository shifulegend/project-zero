# Installing Project Zero

The short version is in the [README](../README.md#quick-start). This page has the details.

## Installer (Linux x86-64, no compiler, no root)

```bash
curl -fsSL https://raw.githubusercontent.com/shifulegend/project-zero/master/install.sh | sh
```

It finds the newest release (pre-releases included), checks the archive against the release's
`SHA256SUMS` (and refuses to install on a mismatch or a missing entry), puts `pz` in
`~/.local/bin` (and tells you if that is not on your `PATH`), and offers the optional `pz config`
setup. Options: `--version X.Y.Z`, `--prefix DIR`, `--repo OWNER/NAME`, `--yes`, `--no-wizard`,
`--uninstall` (`sh install.sh --help`). Works from release 0.2.0 on; your settings and models are
never touched.

## By hand

```bash
VER=0.2.0   # example: use the version shown on the Releases page
NAME=project-zero-$VER-x86_64-unknown-linux-gnu
wget https://github.com/shifulegend/project-zero/releases/download/v$VER/$NAME.tar.gz
wget https://github.com/shifulegend/project-zero/releases/download/v$VER/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS && tar xf $NAME.tar.gz && cd $NAME
./pz --model /path/to/model.gguf --prompt "What is the capital of France?"
./pz            # no model yet: /catalog, then /use <number>
./pz --server   # the same in the browser, under Models (http://127.0.0.1:8080/)
```

`--model` may be left out with `--server` and at a terminal; anything that runs
once (`--prompt`, a pipe, `--perplexity`, ...) needs it.

The archive holds `pz`, `LICENSE`, `README.md` and `CHANGELOG.md`. Quantized/dense GGUF models need
an AVX2 CPU (Haswell, 2013+); BitNet ternary runs on any x86-64-v2 CPU, and AVX-512/VNNI is used
automatically when present.

## Older releases

v0.1.0 (before the Phase 39 rename) shipped `adaptive_ai_engine-0.1.0-x86_64-linux.tar.gz` with an
`adaptive_ai_engine` binary — same program, old name. v0.2.0 still includes an
`adaptive_ai_engine` → `pz` alias symlink that prints a deprecation notice; it is removed in v0.3.0.

The installer is [`install.sh`](../install.sh); release assets and checksums are described in
[`RELEASING.md`](RELEASING.md#what-gets-shipped).

## Build from source

```bash
git clone https://github.com/shifulegend/project-zero.git
cd project-zero
make demo   # builds engine + downloads SmolLM2-135M + runs a test prompt
```

Expected output: `The capital of France is Paris.` Requirements: GCC or Clang (C and C++
compilers), `make`, and `curl` or `wget`. Build targets are listed in the
[README](../README.md#development).

## Getting models: pull, list, run

`pz pull <owner>/<repo>[:<quant>]` downloads one `.gguf` file of a Hugging
Face repository into `~/.local/share/project-zero/models/<owner>/<repo>/`
(`$XDG_DATA_HOME/project-zero/models` when set) and keeps it only when its
SHA-256 equals the one the hub lists. `:<quant>` is a part of the file name
such as `Q4_K_M` or `Q8_0`; a repository with one `.gguf` file needs none,
otherwise `Q4_K_M` is used when there is a choice. An interrupted download
resumes when you run the same command again; a file that fails the checksum is
deleted. Split models and `mmproj` files are not offered. Needs `curl`.

- `pz catalog [TERM] [--all] [--json] [--plain]`
  (alias `pz models`) lists the models pz knows, grouped by family: parameters,
  the file recommended for this machine, its size, whether it fits the free
  RAM (`fits` up to 70% of it, `tight` up to 90%, else `too large`, with the
  numbers), whether it is already downloaded, licence, and how well it is
  tested (`tested`, `expected`, `unknown`). Models that are too large, and
  on an x86 processor without AVX2 the files that need it, are hidden unless
  `--all`, each with its own count; a ternary (I2_S) file says it runs, but
  much slower, without AVX2. `TERM` is a family (that family's listing), a
  model id (that model's card: every file with its memory and processor fit)
  or words that every listed model must match (`pz catalog ternary`,
  `pz catalog qwen Q4_K_M`); no match exits 2 and suggests close ids.
  `--plain` prints one tab-separated line per model
  (id, family, parameters, quant, bytes, fit, bytes needed, free bytes,
  downloaded yes/no, licence, support, `owner/repo:quant`); `--json` prints
  the same as JSON. The list is built into the binary, and listing it
  downloads nothing; a new release of pz brings new models. `$PZ_CATALOG`
  names a manifest file to use instead (tests, mirrors).
- `pz pull <id>[:<QUANT>]` takes a catalogue id (a name without `/` that is
  not a file) and downloads the recommended file, or the one `:<QUANT>`
  names. It fetches the file at the repository commit the catalogue pins and
  keeps it only when its SHA-256 equals the catalogue's; the hub's file
  listing is not read, and the free disk space is checked before anything is
  downloaded.
- `pz list` shows the models in that folder with size and architecture, and
  marks unfinished downloads.
- `pz run <model> [flags]` is `pz --model <that file> [flags]`. `<model>` is a
  catalogue id (`smollm2-1.7b`, `smollm2-1.7b:Q8_0`; a downloaded file is used
  before anything is fetched), `<owner>/<repo>[:<quant>]` or a path to a
  `.gguf` file; a model that is not downloaded yet is pulled first.
- `HF_TOKEN` is used for private repositories. It goes to curl through a
  private temporary file, only over https, and is never printed or logged.
- `PZ_HF_ENDPOINT` (or `HF_ENDPOINT`) points at another hub: `https://...`, a
  loopback `http://127.0.0.1:...` or a `file://` folder laid out like the hub.

The checksum comes from the hub's own listing, so it proves the file arrived
intact, not who published it.

## Guided setup and persistent settings

`pz config` walks you through five plain-language steps (model,
processor use, memory for long chats, chat-page port, update notices). Each step says what it
means, shows example choices and their effect, and how to change it later. It can download a
checksum-verified starter model suited to your computer's free memory and open the chat page
when you are done. It writes
`~/.config/project-zero/config.toml` (`PZ_CONFIG` overrides the location); `pz config
list|get|set|add|unset|path` edits it non-interactively, and every key can also be set as a
`PZ_<KEY>` environment variable. Precedence: command-line flag > environment > file > default;
`--no-config` ignores the file and environment.

Implementation: [`src/cli/config_cmd.c`](../src/cli/config_cmd.c) (guided setup),
[`src/config/pz_config.c`](../src/config/pz_config.c) (keys, validation, file format).
