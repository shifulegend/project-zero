# Project Zero

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Sponsor](https://img.shields.io/github/sponsors/shifulegend?label=Sponsor&logo=github&color=ea4aaa)](https://github.com/sponsors/shifulegend)

An LLM inference engine for CPUs, written from scratch in C. One binary (`pz`), no GPU, no Python,
no third-party libraries. It runs ternary models (BitNet b1.58, Falcon3-1.58bit, Ternary-Bonsai),
mixture-of-experts models (DeepSeek-V2, Qwen3-MoE) and ordinary GGUF models, and serves them over an
OpenAI-compatible API with a built-in web chat.

<p align="center">
  <a href="docs/launch.mp4"><img src="docs/launch.jpg" width="720" alt="Project Zero in 20 seconds: an LLM on a CPU, no GPU (click to play)"></a><br>
  <sub>Project Zero in 20 seconds. BitNet b1.58 2B at 25.2 tok/s and SmolLM2-135M at 151.8 tok/s on a 4-vCPU Xeon, 128 tokens, best of 3 (<a href="benchmark_results/launch_video_2026-11-16/README.md">details</a>).</sub>
</p>

<p align="center">
  <img src="docs/demo_bitnet.gif" width="720" alt="pz answering a question with BitNet b1.58-2B-4T on a 4-vCPU Xeon">
</p>

## Quick start

Linux x86-64:

```bash
curl -fsSL https://raw.githubusercontent.com/shifulegend/project-zero/master/install.sh | sh
pz pull bartowski/SmolLM2-135M-Instruct-GGUF:f16   # checks the download's SHA-256; `pz list` shows what you have
pz run bartowski/SmolLM2-135M-Instruct-GGUF:f16 --prompt "What is the capital of France?"
pz run bartowski/SmolLM2-135M-Instruct-GGUF:f16 --server --port 8080   # web chat at http://localhost:8080
```

`pz catalog` lists the models pz knows by family, with the file
recommended for your RAM, its size and whether it fits (`fits`, `tight`,
`too large`); without AVX2 it also hides the files this processor cannot run.
`pz catalog ternary` lists the models matching a word, and
`pz catalog smollm2-1.7b` shows one model's card. `pz pull <id>` downloads one
by its catalogue id (`pz pull smollm2-1.7b`, or `pz pull smollm2-1.7b:Q8_0` to
choose the file), at the commit the catalogue pins and checked against its
SHA-256. In the chat, `/catalog` and `/pull <number>` do the same. In the web
UI, the **Models** button browses the catalogue and downloads with a progress
bar, Cancel and Retry; a second download waits its turn. Restart pz with the
new file when it finishes.

The list refreshes itself at most once a day, in the background, only from
`pz catalog` and the chat `/catalog`, never at startup or while a model runs.
What pz sends: nothing but a GET of the catalogue file (and its signature),
with the header `User-Agent: pz/<version>`; no identifier, no prompt, no model
name. The list is signed and checked before use. `pz catalog --refresh`
refreshes now; `pz config set no-catalog-refresh true`, `DO_NOT_TRACK=1`, `CI`
or `PZ_OFFLINE=1` turn it off ([docs/CATALOG.md](docs/CATALOG.md)).

The installer checks the release checksum and needs no root. To build from source instead:

```bash
git clone https://github.com/shifulegend/project-zero.git && cd project-zero
make demo   # builds, downloads SmolLM2-135M, prints "The capital of France is Paris."
```

You need GCC or Clang (with its C++ compiler, for the chat-template parser), make, pthreads and
libm. GGUF models need a CPU with at least AVX2 on x86; BitNet runs on any x86-64-v2 CPU. Installer options, manual install and
`pz config` (saved settings): [docs/INSTALL.md](docs/INSTALL.md).

## Benchmarks

Decode speed in tokens per second, best of 3 runs, temperature 0, nothing else running on the
machine, measured with a native build (`make release`). The portable binary the installer fetches
reaches 92% of that speed on BitNet 2B and about 89% on SmolLM2-135M F16 on an AVX-512 VNNI Xeon
([details](benchmark_results/portable_vs_native_2026-11-18/README.md)). Older runs, other machines and
methods: [docs/BENCHMARK.md](docs/BENCHMARK.md).

### Intel Xeon @ 2.10 GHz (AVX-512 VNNI), 4 vCPU — 2026-11-18

500 tokens per run (DeepSeek: 200). Tok/s at 4 threads; the chart has 1–4 threads. Before a result is
timed, each engine's perplexity on a fixed text must be within 1% of the reference engine's. bitnet.cpp
is built with the squared-ReLU feed-forward activation that BitNet 2B-4T specifies
([patch](tools/bench/patches/bitnetcpp-ffn-relu-sqr.diff)).

| Model | Project Zero | llama.cpp | ik_llama.cpp | bitnet.cpp |
|---|---|---|---|---|
| SmolLM2-135M F16 | **99.4** | 71.0 | 92.7 | – |
| SmolLM2-1.7B Q4_K_M | 18.8 | 17.6 | **22.3** | – |
| BitNet b1.58 2B-4T, official I2_S GGUF | **20.8** | – | **20.8** (converted to IQ2_BN) | 20.2 |
| DeepSeek-V2-Lite-Chat Q4_K_S | 14.9 | 12.3 | **15.4** | – |

<p align="center">
  <img src="benchmark_results/h2h_20261118-053147Z_published-sweep/throughput_vs_threads.png" width="860" alt="Decode tok/s vs threads on the 2.10 GHz Xeon: Project Zero, llama.cpp, ik_llama.cpp and bitnet.cpp">
</p>

Logs and screenshots: [sweep](benchmark_results/h2h_20261118-053147Z_published-sweep/) ·
[DeepSeek](benchmark_results/h2h_20261118-210302Z_deepseek-refresh/).

`--classifier int4` (4-bit output layer) runs BitNet 2B-4T at 26.7 tok/s, 28% above the default, at 4.4%
higher perplexity. The self-check measures about 9% on its short passage, so keeping int4 needs
`--quality-tolerance 10`; the default bar is 1%.

Output quality: perplexity is within 0.9% of llama.cpp on SmolLM2-135M and 1.7B, Mamba-130m and
DeepSeek-V2-Lite ([results](benchmark_results/h2h_20261118-053147Z_published-sweep/summary.md),
[older report](docs/reports/ACCURACY_PARITY_2026-10-19.md)).

Post your own numbers in [Discussion #3](https://github.com/shifulegend/project-zero/discussions/3).

## Models

Tested end to end:

| Model | Format |
|---|---|
| BitNet b1.58 2B-4T | converted `.bin`, official I2_S GGUF |
| Falcon3-3B-Instruct-1.58bit | I2_S GGUF |
| Ternary-Bonsai-27B (Qwen 3.5 hybrid) | Q2_0 GGUF |
| Ternary-Bonsai-2-2B, Ternary-Bonsai-2.5-27B (Prism Hadamard-latent weights) | Q2_0 GGUF (group-64) |
| DeepSeek-V2-Lite-Chat | Q4_K_S, Q2_K GGUF |
| Qwen3-8B, Qwen3-0.6B, Qwen2.5-0.5B-Instruct | Q4_K_M, Q8_0 GGUF |
| SmolLM2-135M / 1.7B-Instruct | F16, Q8_0, Q4_K_M GGUF |
| Mamba-130m | F16 GGUF |

Other models with these architectures load the same way. Qwen3-MoE loads but has not been tested
yet. The official BitNet GGUF's own chat template makes the model generate nothing, so `pz` uses a
built-in corrected one for it; `--chat-template-file` replaces either.

## Features

- Web chat and an OpenAI-compatible `/v1/chat/completions`, `/v1/completions`
  and `/v1/embeddings`, with streaming, cancel, optional API key and CORS,
  `/metrics`, and `--parallel N` to serve several users at once
- Sampling controls, JSON mode (`--json`) and JSON Schema output
  (`response_format` `json_schema`), OpenAI `tools` / `tool_choice` with
  structured `tool_calls`, speculative decoding (`--draft-model`, or `--mtp` for
  Qwen 3.5 files with a built-in MTP block), best-of-N (`--best-of`) and tree
  search (`--mcts`)
- LoRA adapters (`--lora`, standard GGUF or `.lora.bin`), image input
  (`--vision`, also a standard mmproj GGUF; the image is placed where the
  model's chat template puts it, from `--image` and from `image_url` parts
  alike), RAG memory (`--memory-db`), a
  tool-use agent (`/agent` in the terminal chat), watermarking (`--watermark`)
- KV cache in f32, int8 or int4 (`--kv-type`), on disk when RAM runs out (`--kv-offload`), with
  prompt caching (`--prompt-cache`)
- A model's layers split across machines (`--remote-layers`)
- The fastest SIMD path picked at startup: AVX-512 VNNI, AVX-512, AVX-VNNI, AVX2, ARM NEON/dotprod
  or scalar. A first-run calibration changes that choice only when it measures another path
  clearly faster; `--no-calibrate` turns it off (for reproducible benchmarks).
- An accuracy probe (`pz --self-check`, `POST /v1/selfcheck`, Settings in the web UI): a quantised LM
  head (`--classifier int8|int4`) that costs more than `--quality-tolerance` percent perplexity
  (default 1) falls back to BF16; `--act-quant` picks int8 or float activations for ternary models.

- Logs for operators: `--log-format json` writes every diagnostic on stderr as
  one JSON object per
  line (`ts`, `level`, `component`, `msg`), with credentials redacted;
  `--log-level` filters. The
  default text output is unchanged.

Every flag: `pz --help`. Every web UI control and API route: [docs/WEBUI_GUIDE.md](docs/WEBUI_GUIDE.md).

| Web chat, light theme | Settings, dark theme |
|---|---|
| ![Web chat showing a reply with token counts](docs/design/screenshots/webui-reply-light-2026-10-23.png) | ![Settings panel with sampling and server defaults](docs/design/screenshots/webui-settings-dark-2026-10-23.png) |

## Development

```bash
make release   # optimised build for this CPU
make test      # all tests, under AddressSanitizer and UBSan
make dist      # portable x86-64 binary, as shipped in releases
```

Kernels are in [src/math/](src/math/), model loading in [src/core/](src/core/), the forward pass
in [src/transformer/](src/transformer/), the server in [src/api/](src/api/) and the web UI in
[webui/src/](webui/src/). How the kernels work: [docs/KERNEL_INTERNALS.md](docs/KERNEL_INTERNALS.md).
What is done and planned: [docs/architecture/IMPLEMENTATION_PLAN.md](docs/architecture/IMPLEMENTATION_PLAN.md).

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request. Open problems where help is
welcome:

- **Q4_K on dense models.** Qwen3-8B Q4_K_M is 1.6–1.9× slower than llama.cpp on the same machine.
  Six attempts are written up in the
  [investigation](docs/BENCHMARK.md#qwen3-8b-q4_k_m--avx2-only-vm-2026-07-31).

Changes in each release: [CHANGELOG.md](CHANGELOG.md). Reporting a vulnerability: [SECURITY.md](SECURITY.md).

## Support Project Zero

Project Zero is free, MIT-licensed, and written in C99 (plus a small C++17
chat-template module) with zero third-party dependencies. Sponsorships directly
fund multi-architecture test hardware (x86 AVX/ARM64), benchmark runs, and
ongoing maintenance.

- **Individuals & Power Users:** [Sponsor on GitHub](https://github.com/sponsors/shifulegend) (monthly or one-time)
- **Companies:** Logo placement and maintenance sponsorship tiers are available on [GitHub Sponsors](https://github.com/sponsors/shifulegend).

<!-- When you get your first sponsors, you can auto-render their avatars here using SponsorKit -->

## License

[MIT](LICENSE). Third-party notices are in [NOTICE](NOTICE).
