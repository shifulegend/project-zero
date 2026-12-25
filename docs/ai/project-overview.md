# Project Overview — project-zero

> Canonical source of truth. Tool adapters (CLAUDE.md, AGENTS.md, gemini/GEMINI.md,
> .github/copilot-instructions.md) summarize and link here. Keep this current.
> Last updated: 2026-10-22.

## Purpose
`project-zero` is a from-scratch, CPU-optimized LLM inference engine in C/C++ targeting
**BitNet b1.58 ternary weights**, **DeepSeek-V2** (MoE + MLA attention), **Qwen3.5/3.6**
(hybrid Gated-DeltaNet + Gated-Attention), **Mamba-1** state-space models (GGUF arch `mamba`,
`src/transformer/mamba.c`, verified against a numpy reference on mamba-130m), and **Qwen3-MoE** (e.g. Qwen3-30B-A3B — routed MoE
+ plain GQA with per-head QK-norm, `src/transformer/qwen3moe_attention.c`) architectures.
The GGUF loader (`config_from_gguf()` in `src/core/gguf_loader.c`) is **architecture-agnostic**
— it keys metadata off the GGUF `general.architecture` string — so **dense GGUF transformers**
(Llama-family) also run through a generic path; DeepSeek-V2/Qwen3.5/Qwen3-MoE are each
special-cased in `weights_from_gguf()`. **SmolLM2-135M-Instruct F16 is the verified dense model**
(up to 83.79 tok/s); other standard architectures (`llama`/`qwen`/`mistral`/`gemma`/`phi`) load but
are untested. Qwen3-MoE support (fixes issue #32) is verified via a synthetic in-memory GGUF
fixture (`tests/test_gguf_loader_qwen3moe.c`, covers loader + a real forward-pass token through
the new attention path) — real-model golden-output verification against
Qwen3-30B-A3B-Q4_K_M.gguf is a separate follow-up (not run in this environment; see
`docs/ai/decision-log.md`'s 2026-07-24 entry). There is also a
**partial** OpenAI-compatible HTTP API layer (Phase 21 — see below). Goal: high single-machine
CPU throughput with SIMD-tuned kernels, no GPU.

## Stack & key dependencies
- **Languages:** C99 (engine). One **temporary** C++17 translation unit
  (`src/tokenizer/chat_template.cpp`) is slated for a C port — target is 100% C
  (tracked in `.github/ROADMAP.md` → "Language & Dependency Goals").
- **Build systems:** `Makefile` (primary, per-file SIMD flag control) and `CMakeLists.txt`
  (used by the security-audit workflow). Both are first-class — keep them in sync.
- **Runtime deps:** POSIX threads (`-pthread`), libm, libstdc++ (C tests link C++ objects).
- **SIMD:** AVX2 / AVX-512F / AVX-512VNNI / AVX-VNNI(256) / ARM NEON+dotprod, runtime-dispatched.
- **Model format:** GGUF (llama.cpp-compatible) + a native packed `.bin` for BitNet.
- **No third-party ML libs** — kernels, GGUF reader, tokenizer, sampler are all in-tree.
- **Python (tools only, temporary):** conversion/dev/test scripts in `tools/` use
  `huggingface_hub`, `torch`, `transformers`, `safetensors` (not needed to build/run the
  engine). The final product targets **zero Python** — see `.github/ROADMAP.md`.

## Architecture overview
Load (GGUF/`.bin` → weights, mmap) → tokenize (GGUF tokenizer + Jinja-style chat template) →
forward pass (embedding → per-layer {RMSNorm, attention (MHA/GQA or MLA), FFN/MoE} → final
RMSNorm → classifier) → sample → decode. SIMD backend and classifier quantization are selected
at runtime (`--simd`, `--classifier`, or auto/calibration).

## Important directories
| Path | Purpose |
|------|---------|
| `src/core/` | Weight/GGUF loading, quantization, MoE config, run-state, hardware profile |
| `src/math/` | SIMD matmul/elementwise kernels (F16, Q4K, Q5_0/1, Q5K, Q2K, Q8_0, ternary VNNI) |
| `src/transformer/` | Attention (MHA/GQA), MLA attention, MoE routing/FFN, FFN, generation loop |
| `src/tokenizer/` | GGUF tokenizer (encode/decode/load), chat template (C++) |
| `src/api/` | HTTP server, SSE streaming, JSON parse, chat compilation |
| `src/kv_cache/` | KV cache strategy/compression, sliding window |
| `src/sampling/` | RNG, temperature, top-k, top-p, argmax |
| `src/memory/` | Aligned alloc, mmap |
| `src/platform/` | OS layer behind `include/platform/tn_*.h`: threads, sockets, child processes, system queries; `posix/` + `win32/` (issue #92) |
| `src/update/` | Phase 38 update notices: SemVer, GitHub Releases check, cache, background service (notify-only) |
| `src/distributed/` | Phase 28 pipeline split: framed tensor RPC, layer plan, worker loop (`--rpc-worker`, `--remote-layers`) |
| `src/multimodal/` | Vision encoder/projector/bridge, image load (optional/experimental) |
| `src/config/` | Phase 40 persistent settings: schema, config file, `PZ_*` env, argv merge, per-key source (`pz config` lives in `src/cli/config_cmd.c`; web UI save in `src/api/config_endpoint.c`) |
| `src/cli/` | Arg parsing, REPL, `main.c` (builds `pz`); color/progress/live-stats/markdown-render (Phase 22.3, REPL-only) |
| `include/` | Public headers mirroring `src/` |
| `tests/` | Unit + audit + red/blackbox tests (every `tests/*.c` is auto-built & run) |
| `tools/` | Model conversion + benchmark scripts, `changelog.py`, `test_install.sh` |
| `install.sh` | Phase 40.4 installer (release asset; checksum-verified, user-scope) |
| `webui/` | Web chat UI frontend source (Vite+Svelte, Phase 22); build output is embedded into the binary, not shipped as a directory |
| `docs/` | Reports + this `docs/ai/` AI-dev system |
| `docs/design/` | UI/UX design-principles reference used to grade screenshots (Phase 22) |

## Build / test / run (verified)
```bash
make release CC=gcc            # or CC=clang; optimized engine + libs
make test    CC=gcc            # builds & runs EVERY tests/*.c (ASan/UBSan), aborts on first fail
make debug   CC=gcc            # -O0 -g -march=native -fsanitize=address,undefined
make dist    CC=gcc            # PORTABLE binary: -march=x86-64-v2 + per-TU SIMD ISA +
                               # static libstdc++/libgcc; runtime AVX2/AVX-512/VNNI dispatch
cmake -B build && cmake --build build -j$(nproc)   # alternative build (cmake -DPZ_DIST=ON = dist)
./pz --version  # version + detected SIMD backend (no model needed)
# Binary renamed adaptive_ai_engine -> pz in Phase 39 (2026-10-21); `make` keeps an
# adaptive_ai_engine -> pz symlink for one release (prints a deprecation notice; cli/program_name).
./pz --model models/<m>.gguf --prompt "..." \
  --max-tokens 16 --temperature 0.0 --threads 4 [--simd auto] [--classifier auto]
```
CI: `.github/workflows/ci.yml` (release/test/debug/dist × gcc,clang × ubuntu-latest,ubuntu-22.04 +
macOS release/test), `.github/workflows/security_audit.yml` (cmake+ASan/UBSan + `tools/fuzz_config.py`),
and `.github/workflows/release.yml` (tag `v*` → portable `make dist` binary on a GitHub Release;
see `docs/RELEASING.md`).

## Domain terminology
- **Ternary / b1.58** — weights in {-1,0,+1}, packed 4/byte.
- **MoE** — mixture-of-experts; router picks top-k experts per token.
- **MLA** — multi-head latent attention (DeepSeek-V2), compressed KV.
- **Classifier** — the LM head; quantizable (bf16/int8/int4/auto-fast).
- **Backend** — selected SIMD kernel family (scalar/avx2/avx512f/vnni).
- **tok/s** — generation throughput, the primary perf metric.

## Major integration boundaries
- **GGUF metadata** drives config, tokenizer, and quant types — *not* hardcoded constants.
- **Runtime SIMD dispatch** (`src/math/simd_dispatch.c`, `cpu_features.c`) selects kernels.
- **HTTP API** (`src/api/`) exposes the engine; mirrors OpenAI chat schema. **Phase 21** shipped
  `POST /v1/chat/completions` (streaming + non-streaming SSE), `GET /v1/models`, `GET /health`.
  **Phase 22.1** hardened this into a real server: CORS, optional API-key auth, `/metrics`
  (Prometheus), `/docs`+`/openapi.json`, a cancel endpoint, and a concurrency rearchitecture
  (per-connection threads + a `generation_mutex`, replacing the old serial-inline-accept-loop
  model) so static asset/UI serving isn't blocked behind an in-flight generation. Still binds
  loopback-only by default. Logic-level tests in `tests/test_api_server.c` plus
  `tests/test_cors.c`/`test_auth.c`/`test_metrics.c`/`test_cancel.c`/`test_openapi.c`.
- **Parallel serving** (Phase 23 stage 2b, 2026-10-22): `--parallel N` runs plain chat requests
  through `src/api/batch_scheduler.c` — one thread, N slots (RunState + prefix cache each), one
  `transformer_forward_multi_ex()` pass per step across all of them, each request driven by the
  same `transformer/gen_session` state machine `generate_ex()` uses. `GenQueue` units (capacity N)
  admit requests; whole-engine requests (image, best-of, MCTS, cache reset) take all units.
- **Generation settings** (Phase 22-UI, 2026-10-18): one `GenerationParams` value
  (`include/transformer/gen_params.h`) drives `generate_ex()` — sampler chain
  (`sampling/sampler_chain.h`: penalties, top-k, min-p, temperature, top-p), seed, JSON mode,
  Phase 33 watermark (`sampling/watermark.h`), chat history, system prompt, stop strings, and
  usage/finish-reason stats. CLI flags set the server defaults; `GET /v1/config` publishes
  defaults/ranges/features so the web UI hardcodes nothing; requests override any subset.
  `POST /v1/watermark/detect` scores text for the watermark.
  `POST /v1/completions` runs the chat pipeline (`http_chat.c`, flavour flag) on
  a raw prompt (`GenerationParams.raw_prompt`), replying in `text_completion`
  form (`SseIdent.completion`); `POST /v1/embeddings` (`http_embeddings.c`) runs
  `rag/embedder.h` on the whole engine, the `Embedder` created on first use
  (`ApiContext.embed`).
- **Structured output and tools** (2026-12-24): `response_format` `json_schema`
  compiles a JSON Schema subset (`api/json_schema_compile.c`) into a node table
  that `sampling/schema_grammar.c` walks byte by byte inside the token mask
  (`FSMState.schema`). `tools` / `tool_choice` live in `api/chat_tools*.c`:
  parsing and the forced-call schema, the prompt (chat template with `tools` via
  `chat_template_apply_ex`, else a Hermes text block), `<tool_call>` extraction
  from the buffered reply and the `tool_calls` response. `json/json_dom.c` is
  the bounded JSON tree.
- **Web chat UI** (Phase 22.2, `webui/`): a Vite+Svelte SPA served by the HTTP API at `GET /`
  (`GET /health` remains the separate JSON health check). Built bundle is embedded into the C
  binary as a committed generated TU (`src/api/webui_bundle_generated.c`) — default builds need
  no Node; `make webui-bundle` regenerates it when `webui/src` changes. Supports streaming chat,
  a Settings panel for every generation knob (built from `/v1/config`, per-viewer overrides in
  localStorage), new chat, watermark detection, per-reply token usage, stop/cancel, theme toggle, and image upload via the OpenAI
  "content parts" form (`src/api/data_url.c` decodes the base64 payload; the vision pipeline
  itself lives in `src/multimodal/vision_pipeline.c`, shared with the CLI's `--image`, active
  when the server is started with `--vision`/`--proj`).
- **Conversion tools** (`tools/convert_*`, `import_model.py`) bridge HuggingFace → engine formats.

## Reference reports
`docs/REGRESSION_VERIFICATION_2026-06-07.md`, `BENCHMARK_REPORT.md`,
`docs/PERFORMANCE_CEILING_REPORT.md`, `GOLDEN_RULES.md`,
`docs/design/reports/sweep-2026-07-24.html` (full threads×SIMD×classifier sweep vs llama.cpp,
251-token measurements; documents why the INT4 classifier is slower than INT8/BF16 on small
dense models — see `decision-log.md`'s 2026-07-24 entry for the root cause).

## UNKNOWN / TODO
- Vision/multimodal subsystem is experimental; depth of support is UNVERIFIED.
- GitNexus knowledge graph index (`.gitnexus/`) is not built in CI.
