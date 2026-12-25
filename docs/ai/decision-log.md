# Decision Log — project-zero

> Timestamped architectural / tooling / workflow / process decisions. Newest first.
> Read at session start. Last updated: 2026-12-25.

### 2026-12-25 — The model list ships with each release; pz never fetches it
- Decision: no remote catalogue, no signing key. `catalog/catalog.json` is embedded at build
  time; a new model reaches users with the next release, and `$PZ_CATALOG` replaces the list on
  one machine. Each file stays pinned to a commit and checked against its SHA-256, so trust
  comes from the release itself.
- Why: the owner's call; the refresh added a key to manage and a network path for little gain.
### 2026-12-25 — #150: catalogue pulls are pinned; the download queue lives in memory
- Decision: a catalogue id downloads `<endpoint>/<repo>/resolve/<revision>/<file>` and checks the
  catalogue's SHA-256 (`pz_pull_pinned`); the hub is not asked for a listing, so a moved branch or a
  replaced file cannot change what is installed. `owner/repo` pulls keep the old path. Downloads
  queue in memory (FIFO, default 3, one transfer at a time); after a restart queued rows read
  Download again and nothing restarts by itself. The processor table (`catalog_cpu.c`) sits beside
  the kernels it describes; the web takes `cpu`/`cpu_note` and the search from the server and only
  decides which rows go in the Hidden group (recommended file too large or not run here).
- Why: the verdict of issue #150; the owner signed off the queue of 3, the AVX2 hidden line and a
  non-zero chat queue (#149).
### 2026-12-25 — Catalogue downloads from the web UI: a child `pz pull`, polled, no worker thread
- Decision: `POST /v1/catalog/pull` spawns `<this exe> pull <owner/repo:quant>` through `tn_process`
  (own process group, output pipe drained non-blockingly) instead of calling `pz_pull_model` on a
  connection thread: the download code stays the one place (`cli/model_pull`), a failure cannot take the
  server down, and nothing blocks. A job advances only when a request reads it (`catalog_jobs.c` drains
  the pipe and reaps the child under one mutex); progress is the size of the `.part` file against the
  catalogue's byte count (a custom `owner/repo` reports total 0 and an indeterminate bar); verifying is
  "the `.part` reached the size and the child is still running" because the child's stdout is a pipe and
  its text arrives only at exit. One job at a time (409 names it); 8 slots, finished jobs expire after
  10 minutes. Cancel kills the process group and keeps the `.part` (a later pull resumes). The server
  never swaps its model: the UI shows the restart command.
- `api` cannot include `cli`, so `cli/session_server.c` fills `ApiContext.catalog` (models dir, exe path
  from `/proc/self/exe`, installed check); a zero context still answers `GET /v1/catalog`. Downloads and
  both write routes follow `--no-config-write` and `api_config_write_allowed` (DELETE passes the JSON
  content type itself: it is never a "simple" cross-site request). The rate limiter is left as it is:
  the UI polls once a second and the listing is one request per panel open; exempting a route that
  reads the disk and builds ~100 KB of JSON would help a flood, not the UI.
- Layering: `json_write`, `json_dom` and the scanning primitives (`json_scan.c`) moved to `src/json/`
  (depends on `core`, `sampling`); `api/json_scan.h` re-exports them next to the chat-request pieces. No
  behaviour change; `check_include_layers.py` shows `catalog: core, json, platform`.
- The e2e uses a loopback `http://` fake hub (PZ_HF_ENDPOINT accepts it): `file://` copies instantly, so
  there would be no progress or cancel to test.

### 2026-12-25 — Model catalogue: a layer below the CLI, front ends in `src/cli`
- Decision: `src/catalog/` never includes `cli/*` (tools/check_include_layers.py: the include graph is
  acyclic and its baseline empty, `cli` is the top layer). So the data layer restates the three name
  checks of `cli/model_ref` in `catalog/catalog_names.c`, guarded by `tests/test_catalog_names.c`
  (corpus + an exhaustive sweep compared with `pz_model_ref_parse`, `pz_gguf_name_ok`,
  `pz_name_has_quant`), and the listing takes "is this file downloaded" as a callback; everything
  that needs the models folder, `pz_pull_model` or the REPL lives in `src/cli/catalog_cmd.c` and
  `catalog_repl.c`. The generated snapshot is C source (`catalog_snapshot_generated.c`, parts under
  3000 characters each: C99 only promises 4095-byte literals) committed like the web UI bundle.
- Store order: `$PZ_CATALOG` (an error when unreadable, never a fallback) > the user cache
  `catalog.json` (ignored when invalid, expired, or `catalog_version` below the snapshot's) > the
  snapshot (the floor). Fit: need = max(file + file/8 + 256 MiB, `min_ram_gb`); `fits` <= 70% of free
  RAM, `tight` <= 90%; recommended = the largest that fits, Q4_K_M when it fits and the largest is at
  most 25% bigger. Default listings hide models that are `too large` (`--all` shows them; a
  downloaded one is always shown).
- Parked: a catalogue entry's sha256 is not cross-checked against the hub's LFS oid at pull time
  (`pz_pull_model` verifies the file against the hub's own checksum and does not expose it), only the
  size is compared afterwards; `json_dom` caps a document at 8192 nodes, which a catalogue of ~150
  models will exceed; `catalog` includes `api/json_*` and a future `api` route including `catalog`
  would make a cycle (see the phase 1 report).

### 2026-12-25 — Model catalogue phase 4: trust model of the refreshed list
- Decision: a network manifest is used only if an Ed25519 detached signature (`.sig`, raw 64 bytes,
  URL + ".sig") verifies under one of two embedded keys (current + next, for rotation), its schema
  is 1, `catalog_version` is not below the highest ever seen (kept in `catalog.state`, so a cache
  wipe does not reset it) or the snapshot's, and it has not expired. The snapshot stays the floor
  even when expired (a note says so). The embedded slots are all-zero placeholders that never
  match: the production key is generated offline by a maintainer and never enters the repo.
  `PZ_CATALOG_PUBKEY` only adds a trusted key (private mirrors, e2e); it cannot disable the check.
  The data layer cannot include `cli/`/`update/`, so `catalog_curl.c` is its own small curl spawn
  (argv, no shell, body capped by killing curl, headers via a private file).
- Resolved from the phase 1 parked list: the Hub cross-check (`pz_pull_model_ex`, refused before
  any download) and the json_dom node cap (`jd_parse_ex`, catalogue only; default stays 8192).
- Open: `api` -> `catalog` layering for the server endpoint (phase 3 owns it; it can call
  `catalog_refresh_background` and `PzCatalogSettings`); publishing the real key.

### 2026-12-25 — Image input through the chat template: the rendered prompt is cut at the image
- Decision: a templated prompt with an image is rendered whole, cut at the image, and fed as
  `[head text][image embeddings][tail text]`. `gen_prompt_split_image` (`transformer/gen_prompt.c`)
  does the cut: for a template that reads typed content parts (`gen_template_wants_parts`: it renders
  a probe string message to nothing) the messages go in as `[{"type":"image"},{"type":"text",...}]`
  and the cut is wherever the template writes something only the with-image rendering has (the
  difference between rendering with and without the image part), so the marker (`<image>`,
  `<__media__>`, ...) comes from the template, not from a list in the code. A string-only template
  gets a slot byte in front of the image message's text. `vision_pipeline_run_after` prefills the
  head (BOS and the template's opening included), injects the image framed by the loader's tokens
  (`<fake_token_around_image><global-img>` ... when the vocab has them), and the tail is generated
  as a continuation (`GenerationParams.continue_prompt`: tokenized verbatim, no BOS, chat stops
  kept). `GenerationParams.image_at` (1-based) names the message that carries the image.
- Multi-turn: only the newest user message's image is injected; older image parts become the text
  `[An earlier image in this conversation is no longer available.]` in their message
  (`chat_image_prepare`). Every request rebuilds the KV cache from the full history, so nothing
  leaks and a follow-up text question does not re-run the 40 s encoder. An image-only message keeps
  its (empty) text so it stays in the history.
- Cache and slots: an image request is exclusive (all units + `generation_mutex`), unchanged; its
  `pos_offset > 0` keeps it out of the prefix cache and the prompt store (`bind_prefix_cache`,
  `gen_session_consume`), and `chat_setup_prefix_cache(had_image)` resets the cache before and the
  KV start is position 0 for the next request. An undecodable image is a 400 before any KV write;
  tools, `best_of` and `mcts` with an image are a 400 (they re-run generation from one KV state).
- Also fixed on the way: the template engine passed unknown filters through, so `| capitalize`
  (Idefics3) wrote `user:`; `capitalize` and `title` are real filters now (mistakes.md).
  `vision_pipeline.c`'s `feed_text` was capped at 32 tokens; it is sized to the context now.
- Kept: `--raw-prompt`, speculative, tree search and best-of with `--image` still put the image
  first (the legacy `vision_pipeline_run`, with its ChatML `User:` pre-feed).
- Proof: `tests/test_gen_prompt_split.c`; `tests/e2e_vision_chat.sh` (SmolVLM-256M: red square ->
  red, blue square -> blue, CLI, HTTP, streaming, follow-up, two images, bad image); smollm2 md5
  `8df3190965f9b7971384a65605eddf3a` unchanged.
- Parked: image splitting into 512 px crops and the single-threaded encoder (previous entry);
  tools / best-of / mcts with an image.

### 2026-12-25 — mmproj GGUF loads natively (SigLIP + Idefics3 projector); templated image prompts parked (issue #132)
- Decision: `--vision` takes a standard `mmproj` GGUF (sniffed from the magic, like `--lora`); the
  one file supplies both halves, so `--proj` may name the same file (the CLI still demands both
  flags; relaxing that is in files other PRs own). `src/multimodal/mmproj_gguf.c` reads the
  `clip.*` metadata, shape-checks every tensor against it, widens F32/F16/BF16/Q8_0 into one owned
  F32 arena and permutes the patch kernel to the engine's (y, x, channel) order. The encoder gained
  three variants chosen from `VisionConfig` (`layer_norm`, `gelu_ffn`, `norm_eps`) and optional bias
  tables in `VisionWeights`; all-zero is the old RMSNorm + SwiGLU tower, so `vision.bin` is unchanged.
  Refused by name: any `clip.projector_type` but `idefics3`, `use_gelu = false`, an image mean/std
  other than 0.5 (the engine's `(x - 0.5) / 0.5`).
- What the file is (SmolVLM-256M `mmproj-SmolVLM-256M-Instruct-Q8_0.gguf`, 198 tensors): arch `clip`,
  projector `idefics3`; SigLIP-base-512: image 512, patch 16 (1024 positions, learned table
  `v.position_embd.weight` {768, 1024}, no class token), width 768, FFN 3072, 12 layers, 12 heads,
  LayerNorm eps 1e-6 with bias (`ln1`/`ln2`/`post_ln`), biased q/k/v/out, GELU feed-forward, then
  pixel-shuffle x4 + one linear `mm.model.fc.weight` {12288, 576} (no bias) -> 64 tokens of 576.
  Weights Q8_0, norms/biases/patch kernel/positions F32. The file names fc1 `ffn_down` and fc2
  `ffn_up`; the loader picks fc1 as the tensor whose output is `feed_forward_length`.
- Prompt framing: Idefics3 puts `<fake_token_around_image><global-img>` before and
  `<fake_token_around_image>` after the 64 image embeddings and writes `User:` with no space before
  them. The loader sets that frame; the pipeline uses it only when the tokenizer has the tokens.
- Proof: `tools/mmproj_ref.py` (numpy, true convolution, HF pixel-shuffle reshape chain, batched
  softmax) vs the C encoder on a fixed synthetic image: max |diff| 1.2e-4 on SmolVLM-256M (36864
  values), 1.3e-6 on the tiny fixture; the test requires 1e-3 abs + 1e-3 rel. End to end through
  `./pz --raw-prompt` the model answers "The square is red." for a red square on white.
- Parked: (1) the model's chat template -- resolved the same day, see the next entry above. (2) Image splitting
  (SmolVLM tiles large images into 512 px crops; the engine resizes the whole image to one 512 px
  square, so fine detail is lost). (3) The encoder is single-threaded scalar/AVX2: about 40 s per
  image at 1024 patches; other CLIP projector types (`mlp`, `ldp`, ...) are refused.
- Why: the earlier entry parked this for lack of a real file to verify against; with one, the
  tower fits the existing encoder with LayerNorm, biases and GELU, and the numpy comparison proves it.

### 2026-12-25 — Windows port phase 3: the whole tree builds for Windows (issue #92)
- Decision: every direct POSIX use outside `src/platform` that is not tied to one OS now goes
  through `include/platform/*`. New: `tn_fs.h` (stat, exists/readable/executable, mkdir, unlink,
  rename-replace, exclusive create, temp file, fsync, directory sync, exclusive lock, free
  space, realpath, getcwd, getpid, directory listing); `tn_thread.h` (timed condition wait,
  detach, thread-local keys, `TN_MUTEX_INITIALIZER`); `tn_sys.h` (monotonic/wall clocks,
  `tn_gmtime`, `tn_home_dir`, `tn_on_shutdown_signals`); `tn_socket.h` (`tn_socket_write`: POSIX
  `write()` on purpose, so the tests' pipes still work); `tn_process.h` (`tn_environ`);
  `tn_strings.h` (strcasecmp); `tn_os.h` (the `TN_POSIX`/`TN_WIN32` leaf header that
  `core/platform.h` now includes, which removes the core <-> platform include cycle). POSIX
  bodies are the calls the sites made before; the greedy md5 of the smollm2 golden prompt is
  unchanged.
- Kept as they are, on purpose: code already behind its own `#if TN_POSIX` / `__linux__` /
  `__APPLE__` with a Windows alternative or a refusal (`mapped_file.c`, `file_backed.c` (returns
  unsupported on Windows), `free_ram.c`, `cpu_features.c` (auxv/sysctl), the macOS `popen` probes
  in `hardware_profile.c`, the vector-DB v1 upgrade (it renames over a file it holds open, which
  Windows refuses), the curl spawns in `http_fetch.c`, `model_catalog.c`, `update_transport.c`
  (posix_spawn; Windows reports "curl not available" and the update check stays off)).
- `src/platform/win32/tn_compat.c` supplies `setenv`, `unsetenv`, `clock_gettime` and `strndup`
  for call sites that cannot move yet; delete a shim when its last caller migrates.
- Build: `CMakeLists.txt` has the Windows path (no `m`, `ws2_32`, no pthread library, no PIE or
  relro, static runtimes, no `-march=native`); 13 sources that were missing from its lists are
  registered. Linux/macOS Makefile behaviour is unchanged. Cross build:
  `cmake -DCMAKE_TOOLCHAIN_FILE=<mingw toolchain>` (system Windows, x86_64-w64-mingw32-gcc/g++).
- Status: every `src/**/*.c` compiles with MinGW-w64; `pz.exe` links and runs under wine:
  `--help` works and `--model smollm2-q8_0.gguf --prompt "List three colors." --max-tokens 30
  --temperature 0 --threads 4 --no-calibrate` prints the same bytes as the Linux build
  (md5 8df3190965f9b7971384a65605eddf3a). `tools/check_win32_cross.sh` runs the six platform
  tests under wine and compiles every unit.
- DEFERRED (files owned by open PRs #105-#113, not touched):
  `cli/session_server.c` (`sigaction`, `pause()`: the one file that does not compile for
  Windows; use `tn_on_shutdown_signals(handle_shutdown_signal)` and `tn_pause()`),
  `cli/session_checks.c` (`stat`, `isatty`: `tn_fs_stat`, `tn_isatty`), `cli/session_startup.c`
  (`isatty`, `setenv`), `transformer/forward.c` (`clock_gettime`: `tn_monotonic_ns`),
  `math/simd_dispatch.c` and `runtime/calib_run.c` setenv (shim covers them). The cross check
  lists `session_server.c` in `KNOWN_GAPS`; the `pz.exe` proof run compiled that file with the
  two-line change applied to a scratch copy.
- UNVERIFIED: native Windows (wine is not Windows: accept wake-up on shutdown, job-object
  limits, `LockFileEx`, `MoveFileEx` over an open file), MSVC / clang-cl (MinGW headers accept
  POSIX names MSVC does not), a CI job, the MSVC SIMD intrinsic headers, Windows paths with `\`
  (the code splits on `/`, which Windows also accepts), `~/.project-zero` style locations
  (`USERPROFILE` is used for the home directory; there is no `%APPDATA%` handling).

### 2026-12-24 — Windows port phase 2: sockets, child processes, misc helpers (issue #92)
- Decision: `platform/tn_socket.h` (a socket is a plain `int` on both platforms: a Winsock SOCKET
  is a kernel handle that fits 32 bits, so `ApiContext.server_fd` and the RPC fds keep their
  type; -1 is invalid), `platform/tn_process.h` (spawn with stdout+stderr in one pipe, read with
  a wait, try-wait/wait/kill, plus detached start and replace-self) and the `tn_sys.h` helpers
  (`tn_isatty`, `tn_sleep_ms`, `tn_pause`, `tn_page_size`, `tn_total_ram_bytes`,
  `tn_prefetch_pages`). POSIX bodies are the exact calls the call sites made inline.
- Process layer shape: the caller builds the environment and resolves the executable before the
  spawn (cmd_exec's PATH-hijack defence stays in cmd_exec); an unresolved executable is
  `exe == NULL`, which starts nothing and reads as exit 127 with no output on both platforms.
  The exit status is decoded inside the layer (`-1` = killed by a signal), so cmd_exec no longer
  needs `WIFEXITED`. A truncated run keeps reporting exit code 0 as before (golden-tested).
- Windows specifics: no `SO_REUSEADDR` (on Windows it lets another process steal the port; the
  default already allows rebinding a TIME_WAIT port), `SO_RCVTIMEO` in milliseconds, no SIGPIPE,
  child stdin is NUL, limits are a job object (CPU time, process memory), `tn_pause` sleeps 50 ms
  because there is no signal to wait for. `tn_proc_replace_self` has no exec: it runs the child,
  waits and exits with its code.
- Behaviour pinned: `test_cmd_exec_golden` (hash recorded from the old fork/select/waitpid code on
  gcc and clang), the existing `test_cmd_exec*`, `test_tensor_rpc`, `test_net_io`,
  `test_api_server` and the e2e API scripts; new `test_tn_socket`, `test_tn_process`,
  `test_tn_sys` run on POSIX and under wine.
- Status: the Windows files were cross-compiled with MinGW-w64 (`-Wall -Wextra -Wpedantic
  -Werror`) and the three new tests plus the phase 1 tests ran under wine 9.0. Not run on native
  Windows (wine is not Windows: e.g. accept-wakeup on shutdown, job-object limits), not built
  with MSVC / clang-cl: UNVERIFIED there.
- Parked (still POSIX-only, so `pz.exe` does not build yet): `net_write_all` and the connection
  readers use `read`/`write` on the socket fd (`api/net_io.c`, `http_connection.c`); `<pthread.h>`
  in `http_server.c` and the other API files; `nanosleep` aside, `realpath()` in
  `agent/cmd_exec.c` (the symlink check); `/proc/self/exe` in `config_cmd.c`; the
  `cli/session_*` files (`pause`, `isatty`, `sysconf`) and `cli/args*`, which belong to open PRs
  #105-#113 and were not touched; `tn_get_free_ram` (`memory/free_ram.c`) has no Windows branch.
### 2026-12-24 — Windows port: platform modules, POSIX forwards, phased migration (issue #92)
- Decision: Windows support sits behind small modules (`include/platform/tn_*.h`), one POSIX and
  one win32 implementation each, migrated one call-site family per step. Phase 1: threads
  (`tn_thread.h`) and processor counts (`tn_sys.h`), used by `thread_pool` only. POSIX functions
  live out of line in `src/platform/posix/*.c` as one-line forwards; the 6-run A/B showed no
  slowdown (the spin path takes no lock; the locked paths run a few hundred times a token).
  Windows types in the header are opaque pointer-sized structs so `<windows.h>` stays out of it.
- Status of the Windows files: cross-compiled with MinGW-w64 and run under wine (thread tests
  and the pool golden). Not run on native Windows, not built with MSVC / clang-cl: UNVERIFIED.
- Why not inline forwards: the issue allows them; out-of-line keeps one definition per platform
  and cost nothing measurable. Revisit if a later module sits on a hot path.
- Parked: API gen_queue/cancel migration (own `<pthread.h>` users), sockets, process, misc.
### 2026-12-24 — pull checks the hub's LFS SHA-256; the transport is curl only
- Decision: a pull takes the file's checksum from the repository listing (`lfs.oid`) and refuses
  a file without one (fail closed) rather than trusting size alone. Files live in
  `<models>/<owner>/<repo>/`; a quant is a whole dash/dot-separated part of the name, so `Q4_K`
  never picks `Q4_K_M`. Resume uses `curl -C -`; a wrong-checksum file (and its part) is deleted.
  The token is written to a private curl config, sent only over https. `PZ_HF_ENDPOINT` allows
  https, loopback http and file:// (mirrors, tests).
- Why not wget: no equivalent of the pinned-scheme + config-file token handling.
- Cost: the checksum proves integrity against the hub, not publisher identity.
### 2026-12-24 — GGUF LoRA adapters load natively; mmproj projector files are parked (issue #132)
- Decision: `--lora` takes a standard GGUF adapter (`general.type = adapter`, `adapter.type =
  lora`, `adapter.lora.alpha`, `blk.N.<proj>.weight.lora_a/_b`, F32/F16/BF16) as well as a
  `.lora.bin`; the format is sniffed from the first four bytes (`lora_load_auto`). The loader is a
  new file (`src/runtime/lora_gguf.c`) that fills the same `LoRAWeights`, so the apply path is
  untouched. GGUF's {n_in, rank} / {rank, n_out} dims are the `.lora.bin` A / B bytes as they
  are, so there is no transpose; the scale is alpha / rank per module. Per-layer gaps stay
  inactive (rank 0). An adapter tensor the engine cannot apply (embedding or output head, a layer
  past the model) is refused by name: dropping it silently would give a wrong, quiet result.
- Parked: standard `mmproj` GGUF files for `--vision` / `--proj`. The engine's vision encoder is a
  simplified SigLIP-like tower (RMSNorm, gated SwiGLU FFN, no attention or norm biases, learned
  position table) fed by `vision.bin` / `projector.bin`; a CLIP/SigLIP mmproj (LayerNorm with
  bias, GELU `fc1`/`fc2`, biased attention, class token, 2-layer MLP projector) is a different
  graph. Mapping its tensors onto this one would run but give wrong embeddings, and there is no
  real mmproj file in this container (no network) to prove otherwise. Needs a second encoder
  variant first; until then `tools/extract_multimodal.py` stays the route.
- Why: the GGUF adapter layout matched exactly, so it could be proven bit-for-bit against the
  existing path; the mmproj layout could not be verified.

### 2026-12-24 — tools: one prompt path per template, a buffered reply, a forced call is a schema
- Decision: a template that mentions `tools` renders tools and tool turns itself from message JSON;
  every other template (and no template) gets the Hermes text layout, applied by rewriting the
  request's messages. The reply is buffered while tools are offered: a call cannot be told from
  text before it is whole, and a half-streamed `<tool_call>` could not be taken back. A named
  `tool_choice` (and `required` with one tool) compiles `{"name": const, "arguments": parameters}`
  into the json_schema grammar, so the call always validates; with several tools `required` is a
  400 (the subset has no `anyOf`), and `auto` enforces nothing. Calls count only for an offered name
  with object arguments, and only when generation ended by itself.
- Why not parse in the stream: it would need a second state machine next to the grammar and still
  break on models that write a prose line before the call.
- Cost: no incremental events for a tools request; the whole reply arrives at the end.
- `tojson` now writes real JSON (it was a pass-through), pinned by the filter golden hash
  (the hash of all renders without `tojson` is unchanged).

### 2026-12-24 — json_schema is a schema-driven automaton, not a second JSON grammar
- Decision: the schema compiles to a node table and a byte-level automaton with a frame stack
  (depth 16, 128 nodes, 64 properties and enum values per node); scalars reuse the RFC 8259 states
  of `grammar_json.c`. Properties are written in schema order, optional ones may be skipped, and no
  unlisted property is written; one space or newline may stand between tokens. A keyword outside
  the documented subset is a 400 naming it, never ignored: a schema the server cannot enforce must
  not look enforced.
- Why not general BNF / a grammar compiler: the subset the API needs is regular per node plus a
  stack, and one automaton serves the mask for every generation path through `FSMState`. Fixed
  property order is what makes "always validates" cheap (no set of already-written keys per frame).
- Cost: the mask copies a ~300-byte state per vocabulary token (the JSON-mode copy is about 1 KiB).

### 2026-12-24 — Embeddings API: lazy embedder on the whole engine, 501 for what it cannot serve
- Decision: `POST /v1/embeddings` reuses `rag/embedder.h` (mean-pooled final hidden state,
  L2-normalised, 512-token window). It is created on the first request (`ApiContext.embed`) and
  freed in `api_server_stop`; a request holds every engine unit and `generation_mutex`, since the
  embedder shares the thread pool and weights with generation. Input over the window is a 400
  (never truncated); `dimensions` and token-id inputs are 400; `embedder_supported()` (dense,
  non-MoE/MLA/SSM/Q2_0) false is 501. `encoding_format: "base64"` is served because openai-python
  sends it by default. Floats print with 9 significant digits (float32 round-trip).
- Why lazy: `--memory-db` users already pay for an embedder RunState; servers that never embed pay
  nothing. Why whole engine: the embedder calls `transformer_forward()` with the shared pool.
- `/v1/completions` is not a second pipeline: `gen_route(completion)` shares parse, queue,
  scheduler, stop handling and cancel with chat, so a fix to one reaches both.

### 2026-12-11 — qwen35 pre-tokenizer and per-sequence linear-attention reset
- Decision: `qwen35` is its own pre-tokenizer type sharing the qwen2 steps;
  the one difference (`\p{M}` joins the letters) is a flag on the code-point
  table (`Cpts.marks_as_letters`), not a copy of the splitter.
- Decision: the conv/recurrent state of a linear-attention layer is zeroed
  when the layer runs at position 0 (`q35_run_state_reset_layer`, one call in
  `qwen35_attention_forward`). K/V caches need no reset: attention reads only
  positions written for the current sequence.

### 2026-12-11 — Group-64 Q2_0 runs on the VNNI kernel
- Decision: the group-64 row dot lives in `matmul_q2_0_vnni.c` next to the
  group-128 one (one unpack and one `dpbusds` per 18-byte block, same bias
  trick); `matmul_q2_0_vnni_run` takes the group, so activation
  quantisation, block sums and threading are shared, not copied.
- Why: the portable group-64 kernel ran Ternary-Bonsai-2-2B at 2.1 tok/s,
  about 1 GB/s of weights against the 45 GB/s the profiler measures.
- Measured (4 cores, AVX-512 VNNI host): the 2B 2.1 to 35-39 tok/s; the 27B
  about 1 to 2.65 tok/s (ceiling 6.0). Perplexity of the 2B is unchanged
  (65.93 against 65.98 on the README excerpt), 22.93 against llama.cpp
  22.99 over 4 x 256 tokens once the tokenizer matches.
- Lesson: measure tok/s against the profiler's ceiling before deciding a
  kernel is "good enough"; the portable path was 18x off.

### 2026-12-11 — LoRA on Prism-folded projections reads the primal input
- Decision: a LoRA delta on a folded projection reads the primal input,
  recovered with `prism_site_unapply` (H then signs) only while an adapter is
  active. Orthogonality gives W_f*T(x) + BA*T^-1(T(x)) = (W + BA)*x
  (`tests/test_hadamard.c`). LoRA on Qwen 3.5 attention stays out of scope
  engine-wide (see `core/lora.h`).
- Test: `tests/test_prism_metadata.c` builds in-memory headers and checks
  that every malformed `prism.hadamard.*` case (version, block size,
  transform, axis, sign_mode, sign array shape, width, length, value) is
  refused with TN_ERR_INVALID_WEIGHTS and leaves no descriptor behind.

### 2026-12-10 — Prism Hadamard-latent support: fold applied per activation site, no new dependency
- Decision: `prism.hadamard.*` is parsed once into a `PrismFold` (include/math/prism_fold.h,
  src/runtime/gguf_load_q35_prism.c). Each activation site that feeds folded projections
  (attn in, ssm in, wo, ssm_out, ffn in, ffn down, head) is transformed once per token with the
  signs-then-WHT of `math/hadamard.c`; embedding rows get the inverse (WHT then signs).
  `ssm_alpha`/`ssm_beta` are not folded (F32) and are computed from the raw normed input before
  the in-place transform. The grouped GDN-V order is a permutation of the `ssm_out` input
  (tiled to grouped) before the signs. Block size and sign tables come from the GGUF.
- Why in place, no scratch: every folded input buffer is dead after its matmuls, and the one
  that is not (the linear-attention input) is reordered instead. The grouped permute borrows the
  FFN scratch row, which the loader checks is wide enough.
- Verified against PrismML's llama.cpp `prism` branch used only as an out-of-tree oracle
  (greedy output of the 2B and 27B models; tensor dumps). Nothing from it is vendored or linked:
  the engine stays dependency-free.
- Not done: MTP speculative decoding (the NextN block is excluded from the layer count and
  not loaded), a SIMD transform tier (plain C is auto-vectorised; add one only if the
  measured cost matters), LoRA on folded weights (a LoRA delta would read the transformed input).
- Measured (4 cores, AVX-512 VNNI host, same-host alternating runs): group-128 Ternary-Bonsai-27B
  decodes 4.13 / 4.24 / 3.83 tok/s on this branch against 4.09 / 4.08 / 3.64 on master with
  byte-identical output, so the group-128 path did not regress. The transform costs 3.4 us (2048,
  block 512) to 28.6 us (17408, block 1024) per call: about 0.5 ms per token on the 2B (~2%) and
  3.5 ms on the 27B (~1.4%), so a SIMD tier is not needed yet.
- Group-64 Q2_0 runs the portable float kernel (no VNNI variant yet) behind
  `parallel_matmul_q2_0_g`; group-128 keeps its tuned path untouched.

### 2026-11-21 — The code-point classifier stays an if-chain
- Decision: `pretok_cp_class` (formerly the static `cp_flags`) in
  `src/tokenizer/pretokenize.c` keeps its if-chain over Unicode ranges
  (complexity 92, 36 lines) and its entry in the complexity baseline.
- Why: it runs once per character of every prompt. Rewritten as a sorted
  range table it was identical on all 1,114,122 values checked (every code
  point plus the sentinel and extremes), but `pretokenize()` took 44-54 ms
  instead of 35 ms on 5.4 MB of mixed-script text with binary search (a
  linear scan was far slower in a classification-only benchmark, 177 ms vs
  24 ms). The compiler turns the chain into a decision tree.
- Safety net instead: `tests/test_pretokenize.c` hashes the class of every
  code point (0..0x110005) with the value taken from the old function, so
  any later change to the chain is caught at the first different character.
- Consequence: a deviation row for the hot-path exemption (Q3) is in the
  Deviation approval log; the function's name is exported only so the test
  can reach it.

### 2026-11-21 — Process-wide mutable state: what cannot be removed, what is proposed
- Decision: 40 mutable statics remain in `src/` (down from 69). They fall
  into seven groups; only the first is impossible to remove. The rest are
  exceptions proposed to the owner (Deviation approval log, 2026-11-21);
  nothing is allow-listed until approved.
- Impossible (3): state a POSIX signal handler touches. A handler gets only
  the signal number, so `g_shutdown_requested` (`session_server.c`) and the
  two `sigjmp_buf`s of the CPU-feature probes (`cpu_features.c`) must be
  file-scope. They stay, each with a comment saying why.
- Planned removals: none left. Done since this entry was drafted: the
  request-ID counter and lock, the vision prompt buffer, the OpenAPI
  once-flag, the calibration samples and the active distributed plan.
  The act-quant mode in `simd_dispatch.c` (3) is not a removal: it
  describes the kernel binding that the dispatch function pointers
  themselves form, which is process-wide by design (see below).
- Proposed exception, thread-local scratch (9): `TnTlsScratch` buffers and
  the decode buffer. They are per-thread by construction, not shared state;
  the alternative is a worker-context argument through every matmul call.
- Proposed exception, read-once environment flags (4): memoised `getenv`
  results. The environment is itself process-wide; the flags are atomic.
- Proposed exception, machine facts (8): CPU features, cache sizes and the
  hardware profile are measured once and read-only afterwards.
- Proposed exception, kernel dispatch binding (3): the act-quant mode
  and last forced backend in `simd_dispatch.c`, next to the dispatch
  function pointers they describe; per-context kernels would mean passing
  an ops table through every math call.
- Proposed exception, logging level and format (2): one logger per process.
- Proposed exception, diagnostics (11): `TN_PROFILE`/`TN_STEP_TIMING`
  counters and the expert-hit tracker; planned alternative is a profiler
  object on the `RunState`, which costs signature changes in the forward path.
- Consequence: `tools/check_mutable_statics.py` keeps ratcheting the whole
  count down; approval of an exception group only moves it from "to remove"
  to "documented floor".

### 2026-11-18 — Numerics and quality are settings with one probe, not side effects
- Decision: `--act-quant auto|int8|float` selects the ternary activation numerics independently of the SIMD tier; `eval/selfcheck.c` scores a built-in passage as configured against float activations and a BF16 head; `--quality-tolerance` (default 1.0 %, 0 = no bar) is the bar. An explicitly requested quantised LM head that fails it falls back to BF16 at startup; `--self-check`, `POST /v1/selfcheck` and the web UI run the same probe on demand.
- Why: the int8 numerics were an accident of the dispatcher's tier (`--simd` changed them) and nothing checked that a fast setting still computed the model (`--classifier int4` on Mamba-130M: perplexity 84.8 vs 12.6). Owner decisions: nothing hard-coded, decided by the system and overridable in config, CLI and UI; tolerance 1 % default.
- Consequence: `--classifier int4` on BitNet (about +4 % perplexity) needs `--quality-tolerance 10` or more (the short probe reads about +9 %, the 8-chunk gate text +4.4 %). `auto` is decided by timing already: calibration times the int8 tier (VNNI) against the float tiers (scalar, AVX2, AVX-512F) and replaces the default only on a clear win; the probe is the accuracy check (`--self-check`). The probe runs on request, for an explicit lossy head, and once per model and setting for `auto` on a ternary model (verdict cached in `~/.project-zero/selfcheck.txt`; skipped by `--no-calibrate`, sanitizer builds and an explicit `--act-quant`); it costs two short passes.

### 2026-11-18 — Activation quantisation: one specification, scalar oracle, bit-exact tiers, lint

- Context: the int8 activation quantiser truncated (mistakes.md, 2026-11-18); three copies of it existed and only their agreement with each other was tested.
- Decision: the contract lives in `include/math/quantize_i8.h`: per-row abs_max, scale abs_max/127, `q = clamp(rint_even(x * 127/abs_max), -127, 127)`. The scalar function is the oracle; every tier (AVX2, AVX-512, NEON) must match it bit for bit (`tests/test_quantize_i8_exact.c`), and `tools/check_rounding.py` bans truncating converts in `src/` and `include/`. Ties go to even because that is what `cvtps2dq`, `vcvtn` and `lrintf` do by default and what `q8_0_act.c` already used.
- Alternatives rejected: changing only the two truncating instructions (no spec, no enforcement, the next copy would drift); round half away from zero like bitnet.cpp's `roundf` (needs extra instructions in every SIMD tier to differ only on exact .5 products).
- Follow-up (separate PR): activation numerics as a hardware-decided setting with an accuracy probe (docs/rca/2026-11-18-fix-and-gate-plan.md § 1.3 F2, F6).

### 2026-11-18 — Benchmarks and calibration tests are scripts, not hand-run sessions

- Context: every comparison so far (calibration sweeps, tier A/Bs, native vs portable, head-to-head) was designed and run by hand, with ad-hoc timestamps and no standard record. The owner asked for independent scripts that run the hardware profile, run the test with the full pz branding, capture live-terminal screenshots with date and time, and save them, with every choice a flag.
- Decisions (owner's answers, 2026-11-18): separate independent scripts under `tools/bench/` (`hardware_profile.py`, `calibration_test.py`, `h2h_bench.py`, `build_compare.py`, `setup_engines.py`) sharing one small library; engines and models are selectable and either reused or fetched (`--engine-fetch`, `--model-fetch`, `--ref pinned|latest|<sha>`); results are saved under `benchmark_results/<kind>_<UTC stamp>/` in the working tree of the current branch, and the scripts never commit; pz runs calibrated in its own isolated HOME/cache by default (`--calibration off` for a fixed static choice).
- Method: variants run interleaved (rotating start) so drift hits all alike; screenshots are live pty captures through `capture.mjs`, never images rendered from logs; the engine pins (llama.cpp `ff5a233`, bitnet.cpp `0b341e5`, ik_llama.cpp `06d729c`) and model sizes come from the published 2026-10-29 sweep and from URL checks. bitnet.cpp's fork builds its tools only with `-DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TOOLS=ON`.

### 2026-11-18 — ISA segregation: every tier is compiled into the portable binary and bound at runtime

- Context: the release binary was 35% slower than a native build on BitNet 2B because AVX-512/VNNI/VBMI code sat behind compile-time guards in files built at a lower ISA (mistakes.md, 2026-11-18). Alternatives measured or weighed: raising the portable floor to x86-64-v3/v4 (does not help: 15.2 / 16.3 against native 22.8); several release assets per ISA level chosen by `install.sh` (works, but multiplies release assets, installer logic and CI; revisit only if the segregated build cannot close the gap); GCC `target_clones` (does not help code selected by `#if` on a macro).
- Decision: tier code lives only in files built with the tier's flags and is compiled in every x86 build; `tn_simd_init` (the only file built with `TN_FORCE_DISPATCH_ALL`) binds it through dispatch pointers; no `#if TN_HAS_AVX512*` in baseline/AVX2 files. A kernel with a sub-feature path (VBMI) is compiled twice with a name suffix and bound on the execution-verified CPU flag; the sub-feature flag is never applied to the whole base file. `tools/check_isa_guards.py` enforces it with a PENDING list that may only shrink; `tools/check_dist_isa.sh` inspects the portable binary in CI.
- Staging: stage 1 is the ternary/BitNet path (measured 64% -> 92% of native). The remaining families are listed in PENDING and move one at a time, each with a native-vs-portable A/B.

### 2026-11-18 — A forced SIMD tier runs its own kernel; calibration decides on paired evidence; `--no-calibrate`

- Context: forced tiers did not change the ternary matmul on VNNI native builds, so calibration picked a tier from noise (mistakes.md, 2026-11-18). Leading practice for tuners (Triton, PyTorch Inductor) keys the cache on device and software version; ggml selects CPU variants by CPUID feature score and does not benchmark.
- Decisions:
  - The pre-quantised VNNI path is taken only when `tn_simd_init` bound the AVX-512 VNNI kernel (`tn_simd_ternary_preq()`); a runtime fact from the one place that selects kernels, not a second compile-time guess. Cost: one predictable branch per matmul call; decode A/B unchanged (BitNet 25.0 / 24.6 / 24.4 tok/s default / `--simd vnni` / `--no-calibrate`, 5 interleaved rounds).
  - Static CPUID choice stays the default; calibration overrides it only on strong evidence: interleaved rounds, one-sided sign test p <= 0.005 and a 5% median margin. Asymmetric costs: a wrong override costs speed, a missed small win costs almost nothing.
  - Cache version bumped (3 to 4) rather than "ignore stale entries": the repo rule is to bump `TN_CALIB_VERSION` when selection logic changes, and a stale `avx2` would now be a real 3x slowdown. The key gains the compiled-ISA mask. The cost is one re-calibration (about a minute) per user.
  - `--no-calibrate` (CLI, `PZ_NO_CALIBRATE=true`, `pz config` key) skips load, run and save. `--simd auto` is not redefined: it still means "automatic", so existing scripts and `config.toml` files behave as before.
  - Booleans from the environment stay TOML-style (`true`/`false`), as for every other setting; `PZ_NO_CALIBRATE=1` is rejected with a warning by the existing config layer.

### 2026-11-16 — Known-broken GGUF chat templates are corrected by metadata, with a built-in copy

- Context: the official BitNet b1.58 2B-4T template made the model generate nothing; the only remedy was a repo-relative `--chat-template-file` path that installed users do not have.
- Decision: `template_guard.c` embeds the corrected template and applies it only when `general.architecture` starts with `bitnet` and the GGUF template contains `BITNETAssistant:` followed by `eos_token` (never by file name). Precedence: per-request template > `--chat-template-file` > built-in > GGUF. A generic warning (prompt ends in EOS) covers other models without rewriting their templates. Exit code and HTTP status for an empty reply stay as they are, matching llama.cpp and Ollama; the diagnostic carries the evidence.
- Alternatives rejected: shipping `docs/templates/` in the tarball (the broken default would remain); a non-zero exit on 0 tokens (empty replies are valid for stop-sequence and base-model cases and would break clients).

### 2026-11-11 — GitHub master is the single source of truth; protected; sessions sync first

- Context: the owner works from a server working copy and from cloud sessions. The server copy
  was found 168 commits behind master (150 of them landed by other sessions), with two stale
  clones beside it. Leading practice (GitHub Flow; trunk-based development; DORA) is one shared
  trunk, short-lived branches merged by PR, and every working copy treated as disposable.
- Decisions:
  - `master` is protected: changes only through a PR with the CI checks green; no force push or
    deletion; applies to admins too. Merged branches are deleted.
  - Every session syncs first: `tools/git_sync_check.sh` (Claude Code SessionStart hook in
    `.claude/settings.json`; step 0 of `session-start-checklist.md` for every tool) reports a
    stale copy, a lagging branch, an unpushed branch or local changes. It never pulls by itself;
    the session runs `git pull --ff-only` when clean.
  - Work goes on a short-lived branch and is pushed before the session stops.
  - Scoped rule adapters are generated from `.claude/rules/*.md` (`tools/sync_ai_adapters.py`,
    CI `--check`), replacing three hand-synced copies (`tool-sync-policy.md`).

### 2026-10-23 — v0.1.0 security triage for the v0.2.0 release: advisories, CVEs, release notes

- Checked against the v0.1.0 tag (`4fd4627`) which Security fixes in v0.2.0 reached a shipped release:
  - **Prompt injection through chat messages** — affected. v0.1.0's encoder matched special tokens
    anywhere in the rendered prompt, so `<|im_start|>`-style text inside message content became
    real chat markup (forged system/assistant turns). Reachable via `--server` and the REPL; in
    agent mode a forged turn could request tool runs.
  - **Agent tool sandbox** (symlink escape, `PATH` hijacking, exit-code race) — affected. Fixed in
    `ff83c25` / `402f11a`, both after v0.1.0. Reachable through the REPL's opt-in `/agent`.
  - **Path traversal out of `--static-dir`** — not affected: `--static-dir` did not exist in
    v0.1.0; the bug was introduced and fixed between releases.
- Decision (best practice, RELEASING.md rule 4; recommended to the owner):
  - One GitHub Security Advisory per affected issue (two), affected `<= 0.1.0`, patched `0.2.0`,
    CWE-1427 (LLM prompt neutralization) and CWE-59/CWE-426 (link following / untrusted search
    path); credit: found by the project's own audit. Request a CVE through the advisory for the
    sandbox escape (crosses a command-execution boundary); optional for the injection.
  - No embargo: both fixes are already public on `master`, so the advisories are published together
    with v0.2.0, not held back, and v0.2.0 is not delayed for them.
  - Drafts are created before tagging so their GHSA IDs can be linked from the v0.2.0 Security
    notes (release notes are immutable once published). The `--static-dir` line should not be
    presented as a vulnerability users of a release were exposed to.
  - After publishing: dated notice on v0.1.0's notes ("superseded by v0.2.0 — affected by GHSA-…,
    GHSA-…; upgrade"), no 0.1.1 backport (pre-1.0, SECURITY.md: latest release only).
- Outcome (owner, 2026-10-22/23):
  - v0.2.0 tagged on `a49b9a5` (CI, Independent Security Audit and nightly green on it), published
    as a prerelease 2026-10-22 22:25 UTC by `release.yml` with notes from the `[0.2.0]` changelog
    section.
  - Advisories drafted privately, then published once v0.2.0 was verified:
    [GHSA-6r45-5hm9-j4qc](https://github.com/shifulegend/project-zero/security/advisories/GHSA-6r45-5hm9-j4qc)
    (prompt injection through chat messages, medium) and
    [GHSA-j6vf-qvf9-fc89](https://github.com/shifulegend/project-zero/security/advisories/GHSA-j6vf-qvf9-fc89)
    (`/agent` sandbox escape, low); both affect `<= 0.1.0`, fixed in `0.2.0`.
  - v0.1.0's notes carry a dated notice (2026-10-23): superseded by v0.2.0, links to both advisories,
    upgrade command; assets and original notes unchanged.
  - The published v0.2.0 notes still list the `--static-dir` traversal under Security although no
    release was affected; they are immutable (rule 2), so it stays, and this entry is the record.
    The `[0.2.0]` section of `CHANGELOG.md` is left identical to the published notes.
  - Post-release check (rule 8), 2026-10-23 03:38 UTC, clean directory: tarball, `install.sh` and
    `SHA256SUMS` downloaded from the release, `sha256sum -c` OK for both; archive holds `pz`,
    `adaptive_ai_engine` alias, `LICENSE`, `README.md`, `CHANGELOG.md`; `pz --version` →
    `Project Zero v0.2.0`; `ldd` → libc/libm only; `install.sh --version 0.2.0` into a throwaway
    `HOME` installs `pz`; the installed binary answers "The capital of France is Paris."

### 2026-10-22 — Parallel serving (Phase 23 stage 2b): one scheduler thread, slots, shared KV budget

- `--parallel N` (default 1 = unchanged sequential server). Plain chat requests go to
  `api/batch_scheduler`: one thread, N slots (own RunState + prefix cache; slot 0 is the server's
  existing state), one `transformer_forward_multi_ex()` pass per step over every active request.
  Decode rows first, then prompt chunks (`--parallel-batch` rows per pass, default 128); prompt rows
  that only fill the KV skip the classifier. Requests run the same GenSession code as the CLI, so
  text is byte-identical to sequential serving (verified greedy + seeded, unit + e2e).
- Admission: `GenQueue` became a FIFO of *units* (capacity N). Batched request = 1 unit; image,
  best-of, tree search and cache reset take all N + `generation_mutex` (scheduler idle). Strict FIFO
  so whole-engine requests are not starved; `--queue-size` / 429 semantics unchanged.
- Memory: slot KV is committed lazily; all slots share max(one context, `--kv-ram-fraction` of free
  RAM) positions. An idle slot's KV (and prefix cache) is released (`run_state_kv_release`) when a
  new request needs room; a request waits when active ones hold it all. Chosen over llama.cpp's
  fixed ctx/N split so a single long request still gets the full context.
- Output: pieces are queued per request and written by the request's own thread, so a slow client
  never stalls the batch. Cancel registry holds up to 64 ids (`PZ_PARALLEL_MAX`).
- Unsupported (MoE, MLA, recurrent/SSM, linear attention, Qwen3 independent head_dim, distributed):
  the server stays sequential and `/v1/config features.parallel.note` says why. Rejected for now:
  per-request LoRA in a batch (all slots share the server adapter) and paged KV (23.1/23.2) — lazy
  commit + release gives the memory benefit without a page table.

### 2026-10-22 — Guided setup (owner's Decision A) and the starter-model catalog

- Owner: setup is for anyone who wants to use pz; workflow driven; each step gives a simple
  explanation, example options with their impact, and what can be changed later.
- Step texts live in one table (`STEPS`, config_cmd.c) so wording can be reviewed in one place;
  every step is optional (hardware is auto-detected) and Enter takes the current/suggested value.
- Starter models are a default list, not a hardcoded flow: `$PZ_MODEL_CATALOG` replaces it
  (`id | name | bytes | min_free_ram_gb | sha256 | https-url | description`). Defaults: SmolLM2-135M
  Q8_0 (tiny), SmolLM2-1.7B Q4_K_M (balanced), Falcon3-3B-1.58bit I2_S (best; ternary, on brand).
  Suggestion = largest that fits free RAM. Every download is SHA-256-verified (new `core/sha256`)
  before use; https only; curl, else wget; no shell.
- Opening the chat page: exec `pz --server` (config supplies model/port) and, with a desktop,
  `xdg-open`/`open` after a short delay; the shell command contains only a formatted port number.

### 2026-10-22 — End of turn in chat mode: CONTROL tokens the template never writes

- Falcon3-3B-Instruct-1.58bit ends turns with `>>UNUSED_1<<` (id 127, CONTROL) while its GGUF
  declares EOS `<|endoftext|>` (11); bitnet.cpp's llama-completion generates the same tokens, so
  it is the checkpoint's fine-tuning, not our maths -- and llama.cpp does not stop there either.
- Rule (no per-model names or ids): in chat mode a generated CONTROL token is structure, never
  answer text; if the active template never writes it, the turn is over. Template-written control
  tokens (Llama-3.1 `<|python_tag|>`) and USER_DEFINED tokens (`<think>`, `<tool_call>`) stay
  generatable; BOS ends the turn. Raw prompts keep the declared EOG set (llama-completion parity
  for benchmarks). Recomputed per generation, so a request's own `chat_template` is honoured.
- Rejected: telling users to pass `--stop ">>UNUSED_1<<"` (symptom, per model), and adding names
  to `EOG_NAMES` (hardcoding).

### 2026-10-22 — Release v0.1.0 triage (first use of the release-maintenance rules)

- v0.1.0 (tag `4fd4627`, prerelease, 26 downloads, asset `adaptive_ai_engine-0.1.0-x86_64-linux.tar.gz`)
  contains code later fixed for: the agent tool sandbox (symlink escape, `PATH` hijacking, exit-code
  race; reachable through the REPL's `/agent`), prompt injection through chat messages (reachable
  through `--server`), the VNNI self-test that disabled VNNI kernels (performance only). Not
  affected: `--static-dir` traversal and the VBMI `SIGILL` (code not in 0.1.0).
- Decision: v0.1.0 is not modified (immutable). `[Unreleased]` already holds a release's worth of
  tested work including all these fixes, so **v0.2.0 is the fix release** (owner cuts it); once
  published, v0.1.0's notes get a dated "superseded by v0.2.0 — security fixes" notice, and the
  owner decides on GitHub Security Advisories for the two security items (drafts in the owner
  report). No 0.1.1 backport (pre-1.0, SECURITY.md: latest release only).

### 2026-10-22 — Prompt injection: neutralise control tokens in untrusted text (owner: "fix it")

- Chat message content, tool output and retrieved memories are untrusted; CONTROL special-token
  strings in them are replaced by placeholders (U+F0000 + index) that `tokenizer_encode` turns
  back into the same characters as plain text. The model sees exactly what the user typed, but
  it can never close a turn or forge one. Template text (trusted) keeps real control tokens.
- Follows llama.cpp's `parse_special=false` semantics: USER_DEFINED added tokens (`<think>`,
  `<tool_call>`) remain tokens in message text, which keeps templates that split content on
  `</think>` working.
- Placeholders rather than in-string sentinels, so template string operations (`split`, `trim`)
  on content keep working; trade-off: a user's own U+F0000+ private-use characters that collide
  with a placeholder index become that control token's text (still plain text, never a token).
- Replaces the old guard that rejected any prompt containing an unknown `<|...|>` (and PR #44's
  relaxation of it): such text is now ordinary text.
- `--raw-prompt` and the CLI's single `--prompt` in raw mode stay trusted (operator input).

### 2026-10-22 — Phase 40.4 installer: audience-independent core only

- Built the parts every audience needs (download for this platform, verify against `SHA256SUMS`,
  user-scope install, upgrade in place, uninstall by manifest, optional `pz config`). Things that
  depend on the owner's still-open answer about the first-time user (fetching a starter model,
  starting/opening the web UI, a background service) are deliberately not built.
- Newest release comes from the release list, not `/releases/latest` (every release is a
  prerelease). Only Linux x86-64 has an asset; other platforms get build-from-source steps.
- No signature verification yet: checksums come from the same release as the archive, so they
  protect against corruption and mirror tampering, not a compromised GitHub release. Signed
  release metadata stays the precondition for any self-update (decision-log 2026-10-18).

### 2026-10-22 — Phase 40.3: web UI saves server defaults to the config file, for the next start

- The web UI writes to the same `pz config` file as the CLI (one source of truth), one key per
  `POST /v1/config/defaults`, validated by the config schema; only the `/v1/config` defaults plus
  `ui_title` are saveable (never secrets, paths or server/security settings).
- Saved values apply at the next start; the running server's defaults are not mutated, because
  requests already override every knob per call and live mutation would race generations.
- On by default, as the plan's "local-only" requirement is met by the loopback default + a
  cross-site guard (JSON content type forces a CORS preflight that only `--cors` answers; foreign
  `Origin` refused); `--no-config-write` disables it. With `--api-key` the key gates it as usual.

### 2026-10-21 — `pz config` design calls (Phase 40.1/40.2)

Taken from the plan's defaults while the owner's design answers were pending (any can be revisited):
- Settings are injected as flag tokens before the user's argv, so `parse_args` remains the single
  validator and precedence (flag > env > file > default) falls out of last-wins parsing.
- Keys are the flag names (`threads`, `kv-type`), env `PZ_<KEY>`; flat TOML subset (no tables);
  file `$PZ_CONFIG` | `$XDG_CONFIG_HOME/project-zero/config.toml` | `~/.config/...`; saved 0600.
- Only settings worth persisting are in the schema (per-run inputs like `--prompt` are not).
- Wizard asks five things (model — offering `.gguf` files found in ./models, ~/models,
  ~/.local/share/project-zero/models — threads, KV type, server port, update channel); nothing
  is mandatory.

### 2026-10-21 — int4 KV SIMD kernels via simd_dispatch

- `math/kvq4_avx2.c`, `math/kvq4_avx512.c` (per-file ISA flags, portable `dist` safe), selected
  by `tn_simd_init()` as `tn_kvq4_dot/tn_kvq4_axpy` (default scalar, honours TN_FORCE_BACKEND).
  Dot computed as d*sum(q*c) + m*sum(q), one reduction per row. +27 % long-context decode
  (3 interleaved rounds). F32 control −4.3 % mean, but every F32-path function compiled to
  identical instructions in both builds (objdump diff), so it is run-to-run/layout noise.
  NEON version not written (scalar autovectorises on ARM); open.

### 2026-10-21 — Installer + `pz config` as Phase 40; DoD #6; rea registered as MCP

- Phase 40 (design via superpowers:brainstorming → spec → writing-plans): optional install script and
  `pz config` wizard/CLI over a TOML config file; precedence CLI > env > file > default; zero
  mandatory configuration. DoD #6: settings changes update installer + config schema in the same
  commit (Phase 40 inventory until it lands).
- rea registered project-wide as MCP server (`.mcp.json`, exact version 6.7.0, no install scripts,
  vetted by the MoE agent); objdump/GDB providers work in the container, decompilers do not.
- `tool-sync-policy.md` § Which skill or tool, when: default mapping for superpowers,
  mattpocock-skills and rea.

### 2026-10-21 — Changelog writing rules: Keep a Changelog format + Common Changelog wording

- Canonical rules in `docs/ai/changelog-guidance.md`, researched from Keep a Changelog 1.1.0,
  Common Changelog and SemVer 2.0. Kept from Keep a Changelog: the six change types, `[Unreleased]`,
  ISO dates, `[YANKED]`. Taken from Common Changelog: one-line imperative self-describing entries,
  `**Breaking:**` prefix, breaking-first ordering (sections ordered Changed, Deprecated, Removed,
  Added, Fixed, Security), curation instead of commit dumps, commit the entry before tagging.
- Repo-specific: name the flag/API field/UI control; performance claims need numbers and host;
  security entries follow `SECURITY.md` disclosure; PR/issue references optional (most work lands
  as direct commits); no author names, no AI attribution.
- The linter enforces section order, uniqueness and `[YANKED]` headings; per-tool workflow mirrors
  (`update-changelog`) for Claude, Copilot and Antigravity.

### 2026-10-21 — Version history: Keep a Changelog + SemVer, release notes from the changelog

- `CHANGELOG.md` moved to the repo root and rewritten to Keep a Changelog 1.1.0: one
  `[Unreleased]` section on top, `[0.1.0] - 2026-06-20` for the only published tag, user-facing
  wording, compare links. The old file had several dated "[Unreleased]" headings, stopped in March
  and listed files, not changes; its pre-0.1.0 content is condensed into the 0.1.0 entry (full text
  stays in git history).
- Release notes are the changelog section for the tag (`tools/changelog.py notes`), replacing
  `gh --generate-notes`; a tag without a section fails the release before the build. CI lints the
  format. Every user-facing change adds its line in the same commit (engineering-rules DoD #5).
- SemVer: on 0.x a breaking change bumps MINOR — the Phase 39 rename makes the next release 0.2.0.
- The running build's release-notes / changelog links are computed server-side from the update
  settings (`update/release_links`) so the web UI hardcodes no URLs and forks/GHE get their own.

### 2026-10-21 — Phase 39 rename: binary `pz`, one-release alias, triple-named release assets

- Binary `pz` (user's choice); `adaptive_ai_engine` stays for one release as a symlink that prints
  a deprecation notice (`cli/program_name`), then is removed.
- Release asset `project-zero-<ver>-x86_64-unknown-linux-gnu.tar.gz` (user asked for best
  practice): `<project>-<version>-<target triple>` as ripgrep and Rust/LLVM toolchains do — the
  triple carries arch, vendor and libc, so aarch64/musl/macOS builds can be added without renaming;
  archive unpacks to a same-named directory; `SHA256SUMS` unchanged.
- Historical benchmark logs and dated reports keep the commands as run (rewriting would falsify
  them); each carries a one-line rename note instead.

### 2026-10-21 — Third-party agent skill plugins: superpowers + mattpocock-skills (repo rules win)

- Enabled for everyone working in the repo via `.claude/settings.json` (`enabledPlugins`
  `superpowers@claude-plugins-official`, `mattpocock-skills@claude-plugins-official`, marketplace
  declared in `extraKnownMarketplaces`) — installed as plugins, never also copied into
  `.claude/skills/` (their READMEs warn that both gives every skill twice).
- Precedence: `docs/ai/**` + `CLAUDE.md`/adapters override plugin workflows. Concretely: no AI
  attribution in commits even if a skill suggests one; no PR unless asked (superpowers'
  finishing-a-development-branch offers one); benchmarks stay sequential when its parallel-agent
  skills fan out; scheduled/autonomous goal runs don't stop for brainstorming/grilling questions.
- `/setup-matt-pocock-skills` is interactive (issue tracker, triage labels, glossary/ADR layout)
  and edits `CLAUDE.md`; not run — run it only when the user asks. Details in
  `tool-sync-policy.md` § Third-party skill plugins.

### 2026-10-21 — MoE: fused two-dispatch expert FFN; integer activations for legacy quants; native-format LM head

- Routed + shared experts of one MoE layer run in two thread-pool dispatches
  (`transformer/moe_experts.c`): all gate/up rows, then all down rows summed straight into the
  output, with dynamic row-chunk scheduling (`threadpool_dispatch_chunked`). Modelled on
  llama.cpp's `ggml_compute_forward_mul_mat_id` (quantize activation once, only selected experts
  touched). Anything without a kernel (ternary .bin experts, Q2_K/Q3_K, F32-dequantized shared
  tensors) stays on the legacy path per layer; `PZ_MOE_FUSED=0` forces it.
- Q5_0/Q5_1/Q8_0 weights use Q8_0-quantized activations + integer dots (`math/q8_0_act.c`) — the
  same approximation llama.cpp makes; per-element rounding ~0.4 %, fused-vs-legacy relative L2
  ~1e-3 in `tests/test_moe_experts.c`.
- Quantized LM heads stay in their GGUF format (`TransformerWeights.wcls_raw`) unless
  `--classifier` is passed; INT8/INT4 copies are only built from a BF16 table then.
- Q4_K VNNI: a 256-bit `vpdpwssd` variant (fuses scale-madd+add) instead of a ZMM `vpdpbusd` +
  `vpmulld` one: equal in L2, the ZMM version lost single-thread DRAM streaming (frequency
  licence). Only ~3 % end to end; `PZ_Q4K_VNNI=0` / `PZ_Q8A_VNNI=0` select AVX2 for A/B.
- Not done (measured/considered): x8 repack of expert tensors (llama.cpp's q4_K_8x8 gemv reached
  the same per-op GB/s as our row kernel in a ggml microbench), dynamic chunking for every GEMV
  (neutral over 6 rounds), copying experts to anon huge pages (+10 % in a microbench, but +9 GB anon
  under a 14 GB memcg; `MADV_COLLAPSE` on the file mapping returns EINVAL here).

### 2026-10-19 — int4 KV is asymmetric (Q4_1-style), opt-in; chat templates overridable per request

- `--kv-type i4` stores groups of 32 with an F32 scale and minimum: a symmetric −7..7 code cost
  +15–19 % perplexity on SmolLM2 (key channels are skewed), the asymmetric one +6–7 %. F32 stays
  the default; i4 is documented as a capacity option (slower than F32 at ~2k context until SIMD
  int8·int4 kernels exist). Layout matches ggml's nibble order so such kernels can follow it.
- Chat templates: `--chat-template-file` (server-wide) and a per-request `"chat_template"` (≤ 64
  KiB, rendered by the existing bounded Jinja interpreter) both exist, because some GGUFs ship a
  broken template and the front-end must be able to fix it without a restart. Operators can
  refuse client templates with `--no-request-template`.

### 2026-10-19 — Follow llama.cpp's conventions where GGUF metadata is silent

- GGUF leaves some semantics to convention: RoPE pair layout (by architecture) and the BPE
  pre-tokenizer (by `tokenizer.ggml.pre`, "default" when absent). The engine now mirrors
  llama.cpp's tables for both, because every GGUF in circulation was produced and validated
  against llama.cpp; both stay overridable (`--rope-layout`). Accuracy is checked with
  `--perplexity`, which reproduces llama-perplexity's chunking so numbers are directly
  comparable (SmolLM2-135M: 63.84 vs llama.cpp 63.57 on the same text).
- I2_S is repacked at load time instead of getting its own kernel: same 2-bit codes, only the
  bit order differs, so the existing tuned ternary kernels (VNNI/AVX2/NEON) apply unchanged.

### 2026-10-18 — Updates are notify-only (Phase 38)

- Surveyed CLI update notifiers (npm update-notifier, gh, Nuxt, ZenStack) and TUF: auto-install
  was dropped by update-notifier as unpopular, and a self-updater without signed metadata
  (threshold keys, rollback/freeze protection) is a supply-chain risk for a public repo whose
  releases are only checksummed. So: background, cached, opt-out-able, silent-on-failure checks
  that link the release and ask for `SHA256SUMS` verification. Transport is the system `curl`
  (the engine has no TLS stack; adding one for a daily GET isn't worth the dependency).
  Revisit a signed self-update once releases are signed.

### 2026-10-18 — Calibration keeps the dispatcher's choice unless clearly beaten

- The auto tier is now benchmarked and wins ties/noise (5 % margin + slowest-rep rule). A tuner
  that can only pick among forced values will eventually pick a worse one on a noisy run.

### 2026-10-18 — Phase 31 uses the OS page cache as the tiering engine

- A MAP_SHARED file-backed KV cache gets LRU eviction, write-back and async read-ahead from the
  kernel for free; a hand-rolled io_uring pager would need the Phase 23 page table first and
  would duplicate the page cache. `posix_fallocate` up front turns "disk full" into a startup
  error instead of a SIGBUS during write-back. Opt-in only (`--kv-offload`), RAM stays default.

### 2026-10-18 — Phase 28 as pipeline (layer) parallelism over a static node list

- Layer-range pipelining needs only one hidden-state vector (dim floats) per token per hop —
  cheap enough for a LAN — and each worker keeps its own KV for its layers, so no KV crosses the
  wire. Tensor parallelism would need several all-reduces per layer. Static `host:port@A-B`
  list instead of UDP broadcast discovery: explicit, no surprise peers, and the protocol has no
  auth (workers bind loopback unless `--rpc-bind-all`). Workers validate geometry via INFO so a
  mismatched model file fails at connect time instead of producing garbage.

### 2026-10-18 — Q6_K gets a fused zero-copy kernel (was dequantised to F32)

- Q4_K_M — the most common GGUF quant — stores attn_v/ffn_down as Q6_K; dequantising them to
  F32 cost ~4.9× the bytes per weight and ~1.5 GB extra RAM on a 1.7B model, and decode on this
  host is limited by those layers. Same design as matmul_q4k.c: Q8K activations,
  `maddubs` on unsigned 6-bit codes with the −32 bias folded in through the activation block
  sums, one integer accumulator per block. Scalar reference kept for non-AVX2 builds and tests.

### 2026-10-18 — Phase 18-B kept despite small gains; 18-C (decode-once GEMM) identified

- Profiling (TN_STEP_TIMING) showed verify-batch cost ≈ 5.4× a single step: the Q4_K path is
  compute-bound on this host, so reading weights once per batch saves little. The batched
  kernels are bit-identical and never slower, so they stay; the honest conclusion is recorded in
  the plan (speculative decoding currently does not pay for Q4_K_M models here).
- Next perf levers, in order: fused Q6_K kernel (affects all Q4_K_M decode), decode-once
  multi-token kernels (18-C).

### 2026-10-18 — Phase 23 stage 1: an opt-in FIFO queue before true continuous batching

- Real continuous batching needs the generation loop split into a per-step state machine plus a
  multi-sequence batched forward — a large refactor of the core loop, left for a dedicated
  stage. The immediate user-facing problem (a second tab gets 429) is solved by FIFO admission
  with position feedback, which keeps the single-generation invariant the rest of the server
  relies on.
- 429 stays the default (documented API behaviour; loopback single-user workflows unchanged);
  `--queue-size` opts in. A linked list of stack-allocated waiters (not a ticket counter) lets a
  timed-out/disconnected waiter leave without stalling the line.

### 2026-10-18 — int8 KV: per-row absmax, opt-in, F32 default

- Per (layer, kv_head, pos) row scale keeps the read path a plain int8·float dot plus one
  multiply, which auto-vectorises on every tier (no new per-ISA kernels to maintain).
- Opt-in because greedy outputs change (numerically expected); memory/bandwidth win makes it
  the right choice for long contexts on RAM-limited machines — exposed as `--kv-type i8` and
  reported in `/v1/config`.
- Snapshot store stays F32-only rather than duplicating its copy paths for int8 now.

### 2026-10-18 — Phase 30 starts with best-of-N, not MCTS

- Best-of-N with the model's own mean log-prob is the useful, verifiable core of test-time
  compute on CPU: no second model, prompt shared via the prefix cache, and a clean pluggable
  score function where a PRM can slot in. Step-level MCTS needs KV snapshots per node and a
  reward model; both remain open (Phase 26's snapshot store is the planned mechanism).
- Completed candidates outrank truncated ones because pure likelihood favours repetitive loops
  (observed live). Default best_of = 1 (off), cap 8, all configurable.

### 2026-10-18 — Phase 22-SSM: Mamba via MoEConfig flag + per-layer router, verified by an independent reference

- Followed the existing per-family pattern (flag on MoEConfig, own weights/state structs, a
  branch in the layer loop) rather than a new "architecture vtable": it keeps the change local
  and every other path untouched. Weights/state hang off single pointers released by the
  existing `weights_free_pointers()`/`run_state_free()`, so no call site changed for cleanup.
- No llama.cpp/torch in the environment, so correctness is anchored by a from-scratch numpy
  Mamba reading the same GGUF (tooling-only Python), compared on real weights.
- Recurrent models share one predicate (`moe_is_recurrent`) for "cannot rewind/batch positions",
  replacing scattered `has_linear_attn` checks in the cache/spec-decode paths.

### 2026-10-18 — Phase 27: ship head-parallel attention by default, keep the tiled kernel opt-in

- Measured before deciding: the online-softmax tiled kernel is at parity with the standard
  three-pass loop on this hardware (head_dim 64: per-row dot/saxpy calls dominate, not memory
  traffic), so it is selectable (`--attn-kernel tiled`) but not the default.
- The serial per-head loop was the real cost at long context (≈34 ms/token at 4096 ctx across 30
  layers). Heads are independent (own score row, own output slice), so dispatching them over the
  existing pool is bit-identical and gave 1.2–2.2× decode. Threshold default 64 from a sweep
  (64: 92.6 tok/s vs 256: 77.8, 5-run means); configurable, 0 disables.
- 27.2 (tiled int8 matmul) skipped: legacy path, already 10× faster via 3.2.

### 2026-10-18 — Phase 26 as an LCP-scanned snapshot store, not a radix tree; default budget 256 MB

- An entry costs `len × n_layers × kv_heads × head_dim × 8` bytes (≈46 KB/token on
  SmolLM2-135M), so a RAM budget holds tens of entries; scanning them for the longest common
  prefix costs microseconds versus milliseconds per forward token. A radix tree would only pay
  off with thousands of entries and needs shared-KV page bookkeeping (Phase 23 territory).
- Snapshots are taken after every generation (copy cost ≈ one memcpy of the sequence's KV) and a
  continuation of the same conversation replaces its older entry, so one conversation uses one
  entry. Clearing takes the generation mutex because it mutates generation state.
- Default 256 MB (`--prompt-cache-mb`), documented and configurable; 0 restores Phase 21.5-only
  behaviour.

### 2026-10-18 — Phase 21.5 prefix cache: single slot in the KV module, resume-not-copy, on by default

- Decision: keep one token record per RunState (`kv_cache/prefix_cache`) and resume the prompt
  loop at the longest common prefix, instead of snapshotting/copying KV blocks. The server runs
  one generation at a time on one RunState, so a single slot captures the dominant win
  (multi-turn chat re-sends the history) with zero KV copying. A multi-entry radix tree + LRU
  (Phase 26) needs per-entry KV storage and stays open.
- On by default (`--prompt-cache on`): verified output-identical, so there is no quality
  trade-off; per-request `cache_prompt: false` and the UI toggle exist for benchmarking/debug.
- Disabled automatically where unsound: recurrent linear-attention state (Qwen3.5/3.6), after a
  vision prefill, and once positions wrap the sliding window.

### 2026-10-18 — Front-end configurability (Phase 22-UI) + Phase 33 watermarking: server-published config, one GenerationParams value, statistical (not HMAC) green list

- Context: goal "complete the missing features of the architecture doc + implementation plan,
  keep branding, no hardcoding, everything customisable at the front end". The web UI exposed
  only temperature/top-p/max-tokens with hardcoded defaults and limits; the engine had several
  knobs (top-k sampler existed but was unreachable, seed ignored) with no API/UI path.
- Decision 1 — **`GET /v1/config` is the single source for the UI.** Defaults (from CLI flags),
  valid ranges (mirroring the C sanitizers), feature flags and the UI title are served by the
  engine; the Svelte app renders every control from it and stores only per-viewer *overrides*
  in localStorage (with a reset action). Rejected: duplicating defaults in JS (drifts from the
  engine) and server-side persistence of UI prefs (multi-user state the engine has no business
  owning).
- Decision 2 — **`GenerationParams` + `generate_ex()` instead of growing positional
  parameters.** `generate()`/`generate_with_callback()` stay as wrappers so the ~20 existing call
  sites (spec-decode, agent loop, RAG, tests) are untouched. Per-request values resolve over the
  server defaults via a `set_mask` on `ChatRequest` (absent field → server default).
- Decision 3 — **Sampler chain order**: penalties → watermark → (greedy) → top-k → min-p →
  temperature → top-p. With neutral settings it is bit-identical to the old cascade (verified by
  unit test against the legacy path and by identical greedy md5 vs the previous commit). In JSON
  mode the grammar mask runs *before* top-k/min-p so truncation can never remove every legal
  token.
- Decision 4 — **Watermark = keyed splitmix64 partition, not HMAC-SHA256** (plan stub). The
  Kirchenbauer scheme needs only a keyed pseudo-random green list; hashing every vocab entry with
  SHA-256 per step would cost more than the forward pass on small models. Detection dedups
  bigrams (independence assumption of the z-test). Default γ=0.25, δ=2.0, z≥4.
- Decision 5 — **Stop sequences hold back possible prefixes** rather than truncating after the
  fact, because streamed bytes cannot be recalled.
- Branding: new UI pieces follow `docs/design/ui-ux-principles.md` (terminal `>_` mark,
  monospace for values/labels, single green accent for state only, borders not blur). The title
  is configurable (`--ui-title`, default `project-zero`) and comes from `/v1/config`.
- Not done this pass (remaining plan phases, still open):
  22-SSM, 23 PagedAttention/continuous batching, 25 audio, 27 cache tiling, 28 distributed,
  29 WASM sandbox, 30 MCTS/PRM, 31 NVMe tiering, 32 TTT, 36 text-to-image, 18-B/19-B follow-ups,
  2.4/2.5 RAM budget.

### 2026-09-24 — Phase 19 (LoRA adapters) scope: generic dense/GQA path only, RunState-carried not parameter-threaded, format-agnostic application, GQA kv_dim fix found via a real adapter

- Context: the user picked Phase 19 (LoRA Adapters — never previously implemented, per
  `docs/architecture/IMPLEMENTATION_PLAN.md`'s own stub) as the next feature immediately after
  Phase 18. The plan-file stub specified a fused-per-format kernel
  (`ternary_matmul_with_lora()`) and a single shared A/B pair per layer; both were revised during
  planning/implementation, and a real correctness bug was found (and fixed, same pass) via
  end-to-end testing against an actually downloaded HuggingFace LoRA adapter.
- Decision 1 — **format-agnostic `lora_apply()`, not a fused per-format kernel**: since A/B are
  always dequantized to F32 at load time, the LoRA delta computation is 100% independent of the
  base weight's quantization format (ternary/Q4_K/F16/Q2_0/F32) — one generic function that adds
  the correction after any base matmul completes covers every format this engine supports, rather
  than a fused kernel that would only work for the ternary path the plan stub specifically named.
- Decision 2 — **per-module `LoRAModule *` arrays, not one shared A/B pair**: the plan stub's
  struct (`float **lora_A; float **lora_B;`) only has room for one A/B pair per layer, but a real
  adapter has independent matrices per target module (`q_proj` and `v_proj` are different
  matrices, not a shared pair). `LoRAWeights` gets one `LoRAModule *` array per of 7 target
  module types instead, `NULL` when that target isn't in the adapter's `target_mask` (mirrors
  `weights.h`'s own NULL-for-inapplicable-module convention).
- Decision 3 — **`RunState.active_lora`, not a new `transformer_forward()` parameter**: recon
  before implementation found `transformer_forward()` has ~20 real production call sites
  (`generate.c`, `spec_decode.c` ×5, `vision_bridge.c`, `vision_pipeline.c`, `agent_loop.c`,
  `output_inject.c`, `reasoning_generate.c`, `rag/embedder.c`) plus ~15 test call sites — a new
  required parameter would force touching essentially every one of them, most of which (RAG
  embedding, vision prefill, hidden reasoning) have no business ever applying a *different* LoRA.
  Added one field (`const LoRAWeights *active_lora;`) to the already-`memset`-zeroed `RunState`
  instead — every existing caller gets `active_lora == NULL` for free, zero call sites touched,
  no signature change to `transformer_forward()`/`attention_forward()`/`ffn_forward()` at all.
  Only `main.c` sets it, once, right after `--lora` loads successfully.
- Decision 4 — **scope: generic dense/GQA attention+FFN path only, single-token, this pass**:
  `attention_forward()`/`ffn_forward()` only, not `_batch()`, not MLA, not Qwen3-MoE, not
  Qwen3.5/3.6 hybrid, not MoE-FFN. Covers the architecture the overwhelming majority of public
  HuggingFace LoRA adapters target (Llama/Mistral-style dense/GQA, including this repo's own demo
  model). Documented as a follow-up ("Phase 19-B") in `IMPLEMENTATION_PLAN.md`, same staged-scope
  precedent Phase 18 used for its own batched-kernel format coverage — not silently dropped.
- Decision 5 — **GQA `kv_dim` bug, found and fixed via real-adapter end-to-end testing**: the
  first implementation hardcoded `dim` as both the input *and* output width for K/V modules in
  `lora_load.c`'s per-target shape table. This is wrong on any GQA model (K/V project
  `dim -> kv_dim`, not `dim -> dim`) — including this project's own demo model
  (SmolLM2, `n_kv_heads=3 < n_heads=9`, `kv_dim=192 != dim=576`). Went undetected by the
  synthetic unit tests (which happened to use non-GQA configs for the Q/K/V case) and was only
  caught by downloading a real PEFT LoRA adapter for SmolLM2 from HuggingFace
  (`CTU-ai-lab/SmolLM2-135M-LoRA-Adapter`, targeting `q_proj`/`v_proj`) and running it through the
  actual converter + loader + engine — `lora_load()` failed with "truncated/OOM reading target 2
  layer 20 A" because the loader expected 3x more bytes for V's B matrix than the file (correctly)
  contained. Fixed in the same pass, per the project's bug-fix policy: added `kv_dim` to the
  `.lora.bin` header (validated against the base model's `config_kv_dim(cfg)`, same as
  `dim`/`hidden_dim`/`n_layers`), corrected the K/V shape-table entries, added `--kv-dim` to
  `convert_lora.py`, and added two dedicated regression tests
  (`test_lora_load_rejects_kv_dim_mismatch`, `test_lora_load_gqa_kv_shape`) to
  `tests/test_lora.c` so this class of bug can't silently regress. Full detail in
  `docs/ai/mistakes.md`'s 2026-09-24 entry.
- Not adopted: a fused per-format kernel (rejected per Decision 1 — would only work for ternary);
  a single shared A/B pair (rejected per Decision 2 — doesn't model real adapters); threading a
  new `transformer_forward()` parameter (rejected per Decision 3 — ~35 call sites, most needing
  manual "pass NULL" review, for zero behavioral benefit over the `RunState` field); covering
  MLA/Qwen3-MoE/hybrid/MoE-FFN/batched this pass (rejected per Decision 4 — real added scope for
  architectures the overwhelming majority of public LoRA adapters don't target).

### 2026-09-24 — Phase 18 (speculative decoding) scope: full batched verification, GGUF-only draft loading, no explicit KV rollback, narrowed matmul-format coverage for this pass

- Context: the user picked Phase 18 (never previously implemented, per
  `docs/architecture/IMPLEMENTATION_PLAN.md`) as the next feature, with two explicit hard
  requirements stated up front: (1) real speedup via batched multi-token verification, not a
  sequential scaffold; (2) `--draft-model <path>` as the *only* way to enable the feature — never
  a default or embedded path. Three rounds of codebase research before implementation began
  established several facts the original plan text (written before any of this research) didn't
  account for.
- Decision 1 — **full batched version, not a scaffold**: confirmed via research that the
  promised "2-3x on CPU" only materializes if the verifier checks all `spec_length` draft tokens
  in one batched forward pass (this engine is memory-bandwidth-bound; the win is streaming each
  weight matrix from RAM once and reusing it across N candidate activations, not N re-reads). The
  user confirmed via `AskUserQuestion` that they wanted the full batched version, accepting the
  larger scope (new batched GEMM kernels, a batched attention/FFN restructuring, a
  `SpecBatchScratch` buffer set — Stages 1-2) over a cheaper sequential-verification scaffold that
  would ship faster but deliver none of the promised speedup.
- Decision 2 — **Qwen3.5/3.6 hybrid models are excluded, refusing cleanly**: research found this
  engine's four attention families differ in batchability — dense/GQA, MLA, and Qwen3-MoE all
  share a "flat KV cache, write-then-causally-read" shape that batches cleanly with a local
  write-phase/read-phase restructuring, but the Qwen3.5/3.6 hybrid's Gated-DeltaNet
  linear-attention layers hold a genuinely recurrent state matrix that position N+1 must read only
  after position N's update has landed — not batchable without a chunked/parallel delta-rule
  algorithm rewrite, out of scope here. Speculative decoding refuses cleanly
  (`TN_ERR_UNSUPPORTED` from the batched-forward path, plus an explicit upfront check in
  `speculative_generate()` so callers never actually hit the per-call error in practice) rather
  than silently degrading or producing wrong output for these models.
- Decision 3 — **MoE-FFN batching deferred**: token→expert routing under batching is materially
  harder than dense-FFN batching (which expert(s) each of the N tokens routes to can differ token
  by token). Deferred; MoE layers fall back to `spec_length` sequential per-token
  `moe_ffn_forward()` calls inside the batch loop — a documented, explicit limitation (MoE models
  get partial speedup: attention batched, FFN not), not a silent gap.
- Decision 4 — **draft models load via the same GGUF loader as the verifier, not a separate
  raw-binary format**: the original plan text (written before Phase 34+'s GGUF-first direction
  existed) specified a raw-binary `DraftModel` struct with its own `mmap`+`config_read` path.
  Superseded during Stage 3/5 implementation: `load_gguf_model()` (factored out of `main()`'s
  existing GGUF-load block specifically to make this reuse possible, `is_primary` parameter gating
  the two primary-model-only side effects) already does everything a draft-model loader needs,
  so `draft_model_load()` is a thin wrapper around it with zero duplicated GGUF-parsing code.
  Native `.bin` models are not supported as draft models (GGUF-only, matching where the rest of
  the model-loading surface already is).
- Decision 5 — **no explicit `kv_cache_rollback()` function**: the original plan specified one
  (`kv_cache_rollback(RunState *s, const Config *p, int rollback_pos)`, resetting
  `s->current_pos`). Research found `s->current_pos` is dead weight for this feature —
  `sw_map_position()`/`sw_valid_count()` never read it — so no special-case rollback code is
  needed on the verifier side: the loop simply never advances its logical `pos` past the last
  accepted token, and any KV slots written for rejected draft positions are naturally overwritten
  the next time that logical position is actually reached — which is exactly what the corrective
  commit call (one real `transformer_forward()` per model, feeding the just-decided token at
  `pos + n_accept`, run at the end of every round) already does. Worked out during Stage 5
  implementation that this same corrective commit is needed on **both** models, not only the
  draft model as the original plan's KV-rollback section implied — the verifier's own KV cache
  also holds possibly-wrong entries whenever a draft token is rejected partway through the batch.
- Decision 6 — **matmul-format coverage for this pass**: only ternary-packed and F16 dense matmul
  get real batched kernels (the project's flagship BitNet path, and its default demo model's
  format). `Q4_K`/`Q4_K_X8`/`Q2_0`/`F32` fall back to sequential single-vector calls inside the
  batch dispatch helper — correct, but without the bandwidth win for those formats. Documented as
  a follow-up (Phase 18-B) rather than blocking this pass on covering every weight format.
- Not adopted: a sequential-verification scaffold (rejected per Decision 1); batching MoE-FFN
  routing in this pass (rejected per Decision 3 — real added complexity for a model family this
  repo's own demo model doesn't use); an explicit rollback function (superseded by Decision 5's
  "commit, don't roll back" design, which needed less new code and no `s->current_pos` semantics
  to maintain).

### 2026-09-18 — Added TSan as a third sanitizer tier (`make test-tsan`), scoped to concurrency-relevant tests only

- Context: executing `docs/reports/TEST_PLAN_2026-09-18.md`'s full test pass (TS-5.3), found TSan was
  entirely absent from this project's sanitizer coverage (only ASan/UBSan ran, via `make test`/`make
  debug`). TSan is incompatible with ASan/UBSan in the same binary, so it needed its own build variant
  rather than folding into the existing `debug:` target.
- Decision: added `CFLAGS_TSAN`/`LDFLAGS_TSAN` and a `make test-tsan` target that rebuilds `$(LIB_OBJS)`
  under `-fsanitize=thread` (reusing the existing per-file ISA-flag rules, keyed off ambient `CFLAGS`,
  via the `build/.variant` staleness guard added the same day) then links a **curated subset** of test
  binaries directly — `audit_threadpool_stress`, `test_threading`, `test_api_server`,
  `test_q4k_x8_matmul`, `test_q2_0_matmul` — rather than the full suite. Rationale: most of this
  project's ~30 test binaries are single-threaded and would add nothing under TSan while costing real
  CI time; the five chosen ones cover every genuinely concurrent surface (thread pool, parallel matmul
  dispatch, the API server's `generation_mutex` trylock semantics).
- Payoff: found a real data race on the first run (`ThreadPool.shutdown`, see `mistakes.md`
  2026-09-18) that ASan/UBSan structurally cannot detect (pure data races with no memory-safety
  violation are silent to both). Confirms the P0 priority the test plan gave this — TSan is the only
  sanitizer in this project's toolchain that can catch this whole bug class.
- Not adopted: running TSan on the full suite (would need per-test triage of single-threaded false
  "coverage" and slow down CI for no signal), or folding TSan into `debug:` (mutually exclusive with
  ASan/UBSan, which `debug:` exists to provide).

### 2026-07-31 — Fixed a real quantization-quality gap in the classifier INT8/INT4 path (GitHub issue #27, jpsoto)

- Context: GitHub user jpsoto commented on issue #27 that the classifier's runtime INT4 quantization was
  "a mere casting" that "completely ignores the whole issue of perplexity" — a legitimate, specific
  critique, not a vague complaint. Investigated and confirmed: `weights_build_classifier_quant()`
  (`src/core/weights.c`) computed ONE scale per ROW (e.g. one scale shared across all 4096 elements of a
  row) via pure max-abs, then rounded every element with that single scale — no block structure, no
  calibration, no error-aware search. This only affects the classifier/LM-head weights when
  `--classifier int8`/`int4` is explicitly requested or hardware-auto-selected (default is BF16); other
  dense weights are either zero-copy F32/F16/BF16 or pre-quantized Q4_K/etc. from the GGUF file (someone
  else's calibration, not ours). Confirmed via `grep -rn perplexity` across docs/README that this was a
  real, previously unacknowledged gap, not a documented tradeoff.
- Fix: switched to block-wise quantization (`TN_CLS_QUANT_BLOCK` = 32 elements/block, matching GGUF's
  own k-quant sub-block granularity) with each block's scale chosen via a small local search (9
  candidates, ±10% around the max-abs baseline) minimizing squared reconstruction error, instead of pure
  max-abs — `find_best_block_scale()` in `weights.c`. Consuming kernels (`parallel_matmul_i4/i8`,
  `src/math/parallel_matmul.c`) were rewritten to apply per-block scales instead of one scale per row;
  this required dropping the VNNI `dpbusds` fast path (its single row-wide bias correction — `true_dot =
  dpbusds_result - N*sum_qx` — is only valid when one scale covers the whole row's raw dot product, which
  no longer holds once every block has its own scale) in favor of the existing portable per-block FMA
  path (AVX512/AVX2/scalar tiers), applied per block instead of per row.
- Verification: `tests/test_classifier_quant.c` (new — there was zero test coverage for this path before,
  confirmed via `grep -rln` across `tests/`) checks reconstructed dot products against an independent
  full-precision reference and confirms per-block scales actually differ when block magnitudes differ
  (the direct, observable signature of the fix — the old scheme structurally couldn't represent this).
  38/38 assertions passing. Full `make release/test/debug` green on gcc and clang. Real end-to-end golden
  output ("The capital of France is Paris.") verified for BF16/INT8/INT4 on SmolLM2-135M, and a full
  Qwen3-8B load+generate with `--classifier int4` completed correctly (coherent output, no crash, no
  unreasonable load-time cost beyond this host's already-documented mmap/page-fault noise for a 5GB file).
- Measured quality improvement (standalone comparison script, realistic non-adversarial synthetic
  weights, RMSE of reconstructed logits vs. full-precision reference): INT8 error reduced **1.48x**
  (0.528% -> 0.358% of RMS reference magnitude), INT4 error reduced **1.36x** (8.947% -> 6.561%). Modest,
  honest, real improvements — not a dramatic fix, correctly represented as such rather than oversold.
  Block-wise granularity is the dominant lever (~1.24-1.46x alone); the error-minimizing search adds a
  smaller additional refinement on top.
- Not addressed (flagged, not silently skipped): full asymmetric (scale+min, k-quant-style) block
  quantization and calibration-data-driven error metrics remain a larger, separate follow-up — this pass
  fixed the specific "no block structure, pure max-abs" defect jpsoto identified, not a complete
  from-scratch GPTQ/AWQ-style calibrated quantizer.

### 2026-07-31 — Qwen3-8B brought up, benchmarked against llama.cpp, found slower, and root-caused instead of shipping a hand-wave

- Decision: user asked to run Qwen3-8B-Q4_K_M on pz and compare with llama.cpp. First attempt hit a real
  OOM (dequanting every Q4_K tensor to F32), then real garbage output (missing Qwen3 QK-norm, then a shared
  weight-type flag misdispatching Q4_K_M's mixed-per-layer quant types) — all three fixed and verified, not
  worked around. Once correct, pz measured 2.5-2.65 tok/s vs. llama.cpp's 4.0-4.8 on the same file/prompt/
  threads/host — user explicitly required a real fix, not documentation of the gap, so a deep RCA was run:
  read llama.cpp's actual AVX2 Q4_K kernel source directly (found it's nearly byte-identical to pz's own),
  measured T=1 vs T=4 scaling (3.5-4.5x, ruling out thread-pool overhead), and traced the real difference to
  llama.cpp's CPU backend transparently repacking Q4_K rows into interleaved 8/16-row super-blocks at load
  time with matching multi-row GEMV kernels — a genuinely different GEMV batching strategy, not an
  instruction-choice difference.
- Four attempts were tried in total, all honestly measured against the same 2.49-2.65 tok/s baseline:
  (1) software prefetch on the single-matrix dispatch — no measurable change; (2) a from-scratch,
  correctness-verified AVX-512 VNNI kernel — measured 33-40% *slower* (`dpbusd`'s raw output needs a
  separate scale-multiply this kernel's AVX2 path already fused for free), reverted; (3) a row-batched
  "grouped8" Q4_K repack mirroring llama.cpp's interleaved memory layout — measured *worse* (2.16 tok/s
  with prefetch, 1.72 without), reverted, because repacking only moved bytes around without adding real
  multi-row register interleaving; (4) a genuine bug fix — `attention.c`/`ffn.c` claimed in their own
  comments to quantize the shared input once and reuse it across Q/K/V (and gate/up), but that had only
  ever been wired up for the ternary path, so the Q4_K dense path (Qwen3-8B's actual path) was silently
  re-quantizing 3x/2x per layer — fixed and kept (verified via full gcc+clang release/test/debug, kept
  despite measuring no throughput change, since the eliminated O(n) work was always 2-3 orders of
  magnitude smaller than the O(d×n) matmul it fed). Real test coverage for Q4_K matmul was added
  regardless (`tests/test_q4k_matmul.c`) since it had none before this pass.
- User explicitly said "Fix it" after being shown the 4-attempt status, so a 5th attempt was made: a
  genuine multi-row interleaved Q4_K kernel (shared Q8K activation loads + independent per-row
  accumulator chains — the exact mechanism identified in the RCA, implemented directly rather than via a
  memory repack). Tried at 4-row granularity first: measured 2.00 tok/s, *worse* than baseline; disassembly
  showed real register spills even on this host's 32-register AVX-512VL file. Scaled back to 2-row (halving
  live-range pressure, confirmed via disassembly to spill much less): still measured *worse*, 2.19 tok/s. A
  clean same-session back-to-back A/B (baseline 2.72 -> 2-row 2.19 -> 4-row 2.00, all three within ~15
  minutes on the same host state) confirmed this was a real, monotonic regression, not noise. Reverted both
  variants (`git stash push` + `git stash drop`); working tree verified clean against the last pushed
  commit before and after.
- User said "Do it" in response to being asked whether to pursue llama.cpp's real combined technique
  (repack + multi-accumulator together — the one thing no attempt had tried). 6th attempt:
  `src/math/matmul_q4k_x8.c` is a byte-exact port of llama.cpp's actual `block_q4_Kx8` repack and
  `ggml_gemv_q4_K_8x8_q8_K` AVX2 kernel, transcribed directly from their cloned source, not
  re-derived — genuinely computes 8 output rows' partial products within a single SIMD register via
  blend/shuffle tricks against one shared activation load (true SIMD-lane parallelism, unlike attempt
  5's independent-but-serial accumulator chains). Given the transcription's complexity (a single wrong
  byte offset would silently produce wrong, not crashing, output), verified rigorously before trusting
  any benchmark: new `tests/test_q4k_x8_matmul.c` passed 56/56 assertions against an independent
  scalar reference on the first real run (both the AVX2 path and, separately, the scalar fallback
  forced via `-U__AVX2__`), with manually-inspected non-trivial output values ruling out a false pass.
  Wired into `gguf_loader.c`'s real dense-model load path (repacks any Q4_K projection with a row
  count divisible by 8, which covers all of Qwen3-8B's projections, once at load time). Full
  `make release/test/debug` green on gcc and clang, plus a clean from-scratch CMake build (the
  project's second, audit-CI build system, also updated). Measured 2.60 and 2.76 tok/s across two
  clean runs — statistically indistinguishable from the 2.51-2.72 tok/s baseline range. Never
  regressed in any run (unlike VNNI and both multi-row variants), so kept rather than reverted — the
  project's revert-on-evidence discipline is about reverting demonstrated *harm*, and there is none
  here, only an unproven win.
- Status: RCA complete and evidence-backed across six attempts (two kept: the redundant-quant bug fix,
  and the byte-exact x8 kernel port; four reverted: VNNI, grouped8, and both multi-row-only variants).
  The 6th attempt is the most informative result of the whole investigation: it directly falsifies the
  RCA's original working hypothesis (that llama.cpp's GEMV kernel design was the explanation) by
  reproducing that exact design, verified correct, without reproducing their speed. The gap is real,
  now investigated from six independent angles, and remains open — evidence now points away from
  GEMV-kernel efficiency and toward something broader (virtualized memory-subsystem behavior, the
  original bandwidth-profiling reading's own reliability given this host's noise, or optimizations
  elsewhere in llama.cpp's pipeline), none of which this session had the tooling (no `perf`/`vtune`) or
  host stability to isolate. Flagged explicitly for whoever picks this up next, not silently parked.
  Full chain in `docs/ai/mistakes.md` (2026-07-30/07-31 entries) and `README.md`'s Qwen3-8B section.
- Also fixed in the same pass: this host's clang-18 install was missing `libclang-rt-18-dev` (stale apt
  index — `apt-get update` resolved it), which had been silently skipping clang's ASan/UBSan test
  coverage. Not caused by this session's changes, but caught and fixed while verifying them, per the
  project's "fix any bug found in this pass" policy.

### 2026-07-24 — Full threads×SIMD×classifier sweep (52 configs); RCA for why INT4 classifier is slower than INT8/BF16
- Decision: after the F16/BF16 kernel fix (below) closed the single-sample pz-vs-llama.cpp gap,
  did the full sweep the user asked for: all 48 project-zero `--threads`(1-4)×`--simd`(4)×
  `--classifier`(3) combinations, plus llama.cpp's 4 thread counts (its only runtime-selectable
  axis) — in-repo report at `docs/design/reports/sweep-2026-07-24.html`, raw CSVs at
  `docs/design/reports/sweep_2026-07-24/`, screenshots at
  `docs/design/screenshots/sweep_2026-07-24/`.
- Methodology bug found and fixed mid-effort (full writeup in `mistakes.md`): the first pass used
  a short prompt + `--max-tokens 30`; the model hit EOS after 7 tokens, so every measurement was
  noise from a sub-200ms window. Reran all 52 configs with a long-form prompt and
  `--max-tokens 250` so every run generates 251 real tokens. This changed the numbers materially
  (peak dropped from a noise-inflated 84.7 to a real 69.0 tok/s) and changed the cross-engine
  conclusion from "one wide divergent gap" to "within ~3% at every thread count." A second bug
  (concurrent screenshot capture starving a running benchmark of CPU) was found and fixed the
  same way — never run two CPU-bound captures at once on this 4-core sandbox.
- RCA: INT4 classifier measured slower than INT8/BF16 at all 16 thread×SIMD combinations, holding
  even after the methodology fix (ruling out short-run noise as the cause) — this contradicts the
  classifier-quantization comment in `src/cli/main.c` estimating INT4 as faster. Root-caused
  against the actual kernel code (`src/math/parallel_matmul.c`'s `matmul_i4_task`, line ~570):
  1. INT4 weights are packed 2-per-byte, so every dot product needs a nibble-unpack step first.
     The fast unpack path (VBMI `vpermb`+`vpmultishiftqb`, 3 instructions/64 weights) needs
     AVX-512 VBMI, which this CPU doesn't have (confirmed via `/proc/cpuinfo`, same gap as the
     calibration SIGILL below) — so it falls back to the ~10-instruction SSE-interleave unpack
     (mask+shift+four `unpacklo`/`unpackhi`/`insert128` ops) on every 64 weights. INT8's kernel
     (`matmul_i8_task`) needs zero unpacking (1 byte = 1 weight already), so this is a real,
     large, INT4-only compute tax.
  2. That tax buys nothing on this model: SmolLM2-135M's classifier is 54.0 MiB at BF16, 27.0 MiB
     at INT8, 13.5 MiB at INT4, against a 33 MiB measured L3. INT8 already shrinks the classifier
     to fit in cache; INT4 shrinking it further saves bandwidth that was never the bottleneck
     (compute-bound, not bandwidth-bound, at this size) — so INT4 pays a real unpack cost to save
     bandwidth nobody needed.
  3. Confirmed the `--simd` flag doesn't affect this kernel at all — `simd_dispatch.c`'s dispatch
     table only covers the ternary-weight ops (rmsnorm/softmax/ternary matmul), not the classifier
     path, which explains why INT4 is uniformly slowest across all four SIMD rows in the heatmap
     rather than four separate coincidences.
  4. Separate, not-fully-confirmed qualitative finding: INT4 runs degenerate into looping
     repetition before the token budget is used up (BF16/INT8 stay coherent for all 251 tokens) —
     hypothesized as INT4's coarser per-row quantization (16 levels vs INT8's 256) pushing greedy
     decoding into a self-reinforcing loop, not yet verified against logit distributions.
- Status: root cause understood and documented; not fixed (a faster non-VBMI unpack path, e.g. a
  `pshufb`-based lookup table, is the natural fix but wasn't attempted this pass — flagged as a
  follow-up, added to `README.md`'s Help Wanted table rather than silently dropped).

### 2026-07-24 — RCA + fix: single-accumulator FMA dependency chain in the F16/BF16 GEMV kernels was latency-bound, not throughput-bound
- Decision: user noticed project-zero (54.95 tok/s) measured behind llama.cpp (58.8 tok/s) in a
  side-by-side SmolLM2-135M-Instruct F16 screenshot comparison and asked for a detailed RCA before
  any fix. Rejected the single-sample reading as a basis for either conclusion or action — repeated
  each engine 3x at T=1 and T=2 first. Result: at T=2 the two engines were statistically
  indistinguishable on this host (pz 56.20/56.81/57.92 vs llama.cpp 56.0/57.1/52.3 — pz's mean
  slightly *ahead*), so the original single-run "pz is behind" reading was itself run-to-run noise
  on a shared/virtualized host, not a reproducible deficit. At **T=1** (0 OS worker threads in
  project-zero's thread pool — see `threading/thread_pool.c`'s "caller-participates" design — so
  this isolates raw serial kernel throughput with zero dispatch/sync overhead from either engine),
  a real, consistent gap *did* reproduce: pz 29.85/28.21/29.98 (mean 29.35) vs llama.cpp
  32.4/34.0/33.0 (mean 33.13), ~13% every time, not noise.
- Root cause, found by reading llama.cpp's actual kernel source (cloned+built locally for this
  comparison) rather than guessing: `ggml_vec_dot_f16` (`ggml/src/ggml-cpu/vec.cpp`) unrolls
  **4 independent FMA accumulators** per SIMD width (`GGML_F16_STEP=32`/`GGML_F16_EPR=8` on AVX2 →
  4 accumulators of 8 each) specifically to keep multiple FMAs in flight and hide the ~4-5 cycle
  FMA latency (far longer than the FMA unit's 1-cycle throughput) — a standard, well-known
  technique. `parallel_matmul_f16` (`src/math/matmul_f16.c`) and `parallel_matmul_bf16`
  (`src/math/parallel_matmul.c`, the LM-head classifier kernel — the single largest matmul per
  token for most dense models, dim × vocab_size) both used a **single** accumulator per output row,
  making every FMA in the loop wait on the previous iteration's result: latency-bound, not
  throughput-bound. Same bug, same shape, in both kernels.
- Fix: rewrote both kernels' AVX2 and AVX-512 paths to use 4 independent accumulators (32-wide
  AVX2 / 64-wide AVX-512 outer loop, matching ggml's exact AVX2 layout), summed together only at
  the end, falling back to the original single-accumulator loop for the remainder and the existing
  scalar/8-wide tails unchanged. This is a pure reassociation of the same sum (same FMA count, same
  terms) — no algorithmic or precision-relevant change beyond normal floating-point reassociation.
- Verified, not assumed: re-ran the same T=1/T=2 x5-rep sweep after the fix.
  T=1: 34.20/34.64/32.75/32.16/34.93 (mean 33.74) — closes essentially all of the ~13% gap
  (llama.cpp's own T=1 mean: 33.13). T=2: 64.90/66.95/60.18/54.42/64.42 (mean 62.17) — now
  consistently *ahead* of llama.cpp's T=2 mean (55.13), not behind. Golden output unchanged
  ("The capital of France is Paris.") on every run before and after. Full `make release/test/debug`
  clean on **both gcc and clang** from a clean tree each time; additionally re-ran the real
  SmolLM2 model under the ASan/UBSan debug build specifically to stress-test the new
  4-accumulator load/FMA sequences for any out-of-bounds access — clean.
- Scope note: only the F16 and BF16 kernels were touched (the two formats this specific model and
  comparison actually exercise, and the two confirmed by evidence). The generic F32 kernel and the
  ternary/INT8/INT4 packed kernels were not inspected for the same single-accumulator pattern in
  this pass — flagged as a follow-up worth checking, not silently assumed fine.
- Status: ACCEPTED.

### 2026-07-24 — Added Qwen3-MoE (e.g. Qwen3-30B-A3B) GGUF loading support, fixing issue #32
- Decision: issue #32 (jpsoto) reported `[gguf_loader] missing tensor 'blk.0.ffn_gate.weight'`
  loading `Qwen3-30B-A3B-Q4_K_M.gguf`. Root cause: `weights_from_gguf()` only special-cased
  `deepseek2` and `qwen35`; `qwen3moe` (Qwen's actual MoE arch) fell through to the generic dense
  loader, which expects `blk.N.ffn_gate.weight` — MoE GGUFs instead have `blk.N.ffn_gate_inp.weight`
  (router) + stacked `blk.N.ffn_gate_exps.weight` (per-expert). This needed real new-architecture
  support, not a one-line patch — planned and implemented with a Plan-agent design pass first.
- Mid-implementation discovery (a real correctness risk, not an assumption to wave away): Qwen3's
  head_dim is independent of `dim/n_heads` (e.g. Qwen3-30B-A3B: dim=2048, n_heads=32 →
  dim/n_heads=64, but the real head_dim is 128), meaning Q/K/V projections are wider than `dim`
  (q_rows = n_heads*head_dim = 4096 ≠ dim). Reusing `attention_forward()`'s generic GQA branch —
  which sizes `s->q`/`s->xb`/`s->xb2` and the KV cache off `config_head_dim(cfg)`==dim/n_heads —
  would have silently overflowed those buffers. This is the *exact* bug class `mla_run_state.c`
  and `qwen35_run_state.c` already document and fix for their own independent-head-dim cases
  (confirmed by reading `qwen35_attention.c`'s `q35_full_attn_forward`, which uses fixed generous
  **static local buffers** and its **own** `q35_key_cache`/`q35_value_cache` for exactly this
  reason). Followed that established precedent rather than inventing something new:
  - New `MoEConfig.has_qk_norm` flag (like `has_mla`/`has_linear_attn`), reuses the existing
    `attn_head_dim` field (already there for qwen35) rather than adding another head-dim field.
  - New dedicated `qwen3moe_attention_forward()` (`src/transformer/qwen3moe_attention.c`) — plain
    GQA + per-head QK-norm before RoPE + full (non-partial) rotary, own static Q/K/V buffers, own
    output projection (input width q_rows, not dim — `attn_output.weight` is `[dim × q_rows]` for
    this arch, confirmed against qwen35's identical `wo` sizing pattern).
  - New `qwen3moe_run_state_alloc()/_free()` (`src/core/qwen3moe_run_state.c`) — own
    `qwen3moe_key_cache`/`qwen3moe_value_cache`/`qwen3moe_rope_freq`, correctly sized with
    `mc->attn_head_dim`; `main.c` passes `skip_kv_cache=mc.has_qk_norm` so the generic (wrongly
    sized) `key_cache`/`value_cache` is never allocated for this arch, mirroring qwen35's approach.
  - New `weights_from_gguf_qwen3moe()` loader: per-layer QK-norm tensors, GQA projections sized by
    `q_rows`/`kv_rows` (not `dim*dim`), and the deepseek2 branch's per-expert stride-slicing scheme
    reused verbatim (no shared experts, no leading dense layers for this arch — all layers routed).
  - Extracted `load_bf16_embedding_and_output()` out of `weights_from_gguf()`'s former
    deepseek2-only inline block so qwen3moe reuses it instead of duplicating ~35 lines.
- Testing (two-tier plan from the design pass, both required): (a) new
  `tests/test_gguf_loader_qwen3moe.c` — hand-builds a tiny synthetic in-memory `GGUFHeader`
  (`GGUFHeader`'s `tensors[]`/`meta[]` are plain fixed-size embedded arrays, confirmed in
  `include/core/gguf_reader.h`, so no real `.gguf` byte-serialization or multi-GB download is
  needed) and exercises `config_from_gguf`/`moe_config_from_gguf`/`weights_from_gguf` directly,
  asserts per-expert stride correctness (`moe_w1[0][0] != moe_w1[0][1]`, exact stride match), and
  runs one real token through `transformer_forward()` end-to-end (attention + MoE FFN + classifier)
  asserting finite logits — this is the first loader-level test in the repo (previously only
  `test_moe.c` existed, and it bypasses `gguf_loader.c` entirely). (b) Real-model verification
  against the actual `Qwen3-30B-A3B-Q4_K_M.gguf` (~18-19GB) from jpsoto's report, cross-checked
  against llama.cpp — **not run in this environment** (disk/network constraints for an 18GB+
  download were flagged up front); left as an explicit follow-up, tracked here rather than silently
  treated as done.
- Verification performed: `make release && make test && make debug`, **gcc and clang**, from a
  clean tree each time (`make clean` first — a prior pass in this same session briefly ran `make
  debug` before `make release`/`test` and hit a real but unrelated pre-existing Makefile fragility:
  `test_q2k_matvec`/`test_api_server` force `CFLAGS_RELEASE` for their own C++ link step regardless
  of global flags, so linking them against debug-instrumented `chat_template.o` — left over from
  the earlier `make debug` run — produced `undefined reference to __ubsan_handle_*` errors; the
  documented `release → test → debug` order avoids this). Zero new warnings, ASan/UBSan clean on
  both compilers, `test_gguf_loader_qwen3moe` passes on both including the real forward-pass token.
  This session's own test infrastructure bug caught along the way: the test initially crashed with
  a null-function-pointer SEGV (`pc=0x0`) because it never called `tn_simd_init()` —
  `tn_rmsnorm`/`tn_vec_dot`/etc. are function pointers that stay `NULL` until that runs (every real
  entrypoint calls it in `main.c`); fixed in the test, not a bug in the new loader/attention code.
- Risks/unknowns flagged honestly, not glossed over: the exact GGUF metadata key names
  (`qwen3moe.expert_count`, `.expert_used_count`, `.expert_feed_forward_length`,
  `.attention.key_length`) are inferred from the `deepseek2`/`qwen35` naming convention, not
  confirmed against a real file or llama.cpp's `qwen3moe` key table — this is exactly what the
  deferred real-model verification (b) above needs to confirm before fully trusting this fix
  against the actual reported file. Router top-k renormalization (`norm_topk_prob`) and QK-norm
  weight shape (assumed one `[head_dim]` vector shared across heads per layer) are likewise
  unconfirmed against a real file.
- Status: ACCEPTED for the synthetic-fixture-verified code path; real-model closure of issue #32
  is a tracked follow-up, not yet done.

### 2026-07-24 — Startup banner now always prints; piped/redirected output finally gets the plain text it was supposed to
- Decision: the 2026-07-16 entry below states the banner's intended invariant as "piped/redirected
  output (not a TTY) still gets plain text, so scripted/automated usage is unaffected" — but the
  actual code (`src/cli/banner.c:102`, `if (!is_tty) return;`) made `tn_banner_print()` a complete
  no-op for non-TTY output, printing nothing at all rather than plain text. This is why benchmark
  screenshots built from `tools/make_screenshot.py` (which renders a pre-captured *redirected*
  stdout `.txt` file, never a real TTY) never showed the "PROJECT ZERO" branding — the banner was
  never in the captured text to begin with. User explicitly asked that branding never depend on the
  CLI's invocation path (TTY or not, one-shot or REPL or `--server`).
- Fix: split `tn_banner_print()` following this codebase's own established idiom for TTY-dependent
  CLI rendering (`src/cli/progress.c`'s `tn_progress_format()` — a pure formatter taking `is_tty`,
  branching internally, no I/O of its own). Added `tn_banner_format_plain()` (`banner.c`/`banner.h`)
  — reuses the already-zero-I/O `compose_banner()` to render the same glyph content as a single
  plain block (`'#'`/`' '` characters, no ANSI, one trailing `\n` per row), with no cursor-movement
  escapes and no `nanosleep` pacing. `tn_banner_print()` now calls this plain path when `!is_tty`
  instead of returning early; the animated reveal+shimmer path (cursor-up `\x1b[%dA`, clear-line
  `\x1b[K`) is unchanged and still only reachable when `is_tty` is true, so no escape bytes can leak
  into non-terminal output. `src/cli/main.c`'s call site had its `if (stdout_is_tty) { ... }` wrapper
  removed — `tn_banner_print()` is now called unconditionally and branches internally.
- Verified, not just read: built with gcc, ran `./adaptive_ai_engine --model <bogus path> --prompt
  hi > out.txt 2>&1` (redirected, matching how benchmark captures are actually made) and confirmed
  the plain glyph block appears at the top of `out.txt` with zero `\x1b` bytes (`grep -c $'\x1b'` =
  0). Separately captured the same invocation through a real pty (`script -qec ...`) and confirmed
  56 ANSI escape sequences still present — the animated path is provably unchanged. New
  `tests/test_banner.c` (mirrors `tests/test_progress.c`'s pure-formatter-only convention) passes
  clean under gcc + ASan/UBSan: no ESC bytes, exactly 5 newlines, at least one glyph pixel, NULL/
  tiny-buffer safety.
- Status: ACCEPTED. Supersedes the "piped/redirected output ... still gets plain text" claim in the
  2026-07-16 entry below, which was aspirational rather than actually true until now — see
  `mistakes.md`'s existing writeup of the same gap (2026-07-16 entry there) for the full narrative
  of how the invariant was first stated.

### 2026-07-17 — Commit-bisected the 2.74 tok/s question instead of resting on a diff-based argument
- Decision: user asked for direct proof rather than accepting the earlier `git diff`-based
  reasoning — checked out the exact commit behind the 2.74 tok/s screenshot (`ce8e90d`) plus its
  parent (`34d3ac9`, pre-VNNI-kernel) in isolated git worktrees, rebuilt each, and reran the
  identical benchmark command, capturing real screenshots (not just log text) via the fixed
  capture tool. `ce8e90d` measured 1.40 tok/s today (not 2.74); `34d3ac9` measured 0.12 tok/s,
  matching the historical pre-VNNI baseline almost exactly — a built-in control proving the
  methodology does detect real code-driven gaps when they exist, which makes the *absence* of a
  gap between `ce8e90d` and current HEAD meaningful rather than a failure to look hard enough.
  Full evidence and screenshot paths in `mistakes.md`.
- Status: ACCEPTED — this closes the "is it code or host" question definitively for this benchmark.

### 2026-07-17 — Investigated why `auto` measured 1.19-1.24 tok/s vs the README's earlier 2.74 tok/s, instead of assuming noise
- Decision: user asked directly why the post-fix `auto` number was so much lower than the earlier
  benchmark's 2.74 tok/s for the identical default configuration. Ruled out the classifier fix as
  the cause via a real `git diff` (the default path is functionally unchanged), then got a live
  data point by re-running the exact original command rather than reusing old numbers or asserting
  "hardware noise" again. Found the re-run stalling for 5-10+ minutes at file-open and runtime-prep
  steps that historically take seconds, root-caused to first-touch-of-fresh-memory stalls (mmap
  populate, calloc zeroing) consistent with the underlying host being memory-pressured by other
  tenants — invisible to this guest's own memory/vmstat readings. Full evidence chain in
  `mistakes.md`. Confirmed final number: 1.24 tok/s, consistent with the classifier sweep's
  `auto` = 1.19 tok/s from the same session.
- Consequence: absolute tok/s numbers from this host are not comparable across separate sessions,
  only within a single, back-to-back sweep. Added this caveat to the README's benchmark section.
- Status: ACCEPTED.

### 2026-07-17 — Actually fixed the classifier no-op (materialization), not just warned about it
- Decision: the prior entry below (2026-07-16) fixed the classifier no-op bug with an explicit
  runtime warning, judging full per-format materialization too large a change to take on
  unprompted. User rejected that as insufficient ("Fix the no-op... No shortcuts, no honest
  explanations, no fooling around") and asked for the real fix. Implemented it: Q2_0-native models
  now materialize a BF16/INT8/INT4 classifier copy (dequantize Q2_0 → F32 → round to BF16 → reuse
  the existing `weights_build_classifier_quant()` for INT8/INT4), but **only when the user
  explicitly passes `--classifier`** (new `classifier_explicit` flag on `TnHardwareProfile`) — the
  default zero-copy path is untouched, so the multi-GB memory cost stays fully opt-in. Full detail
  in `mistakes.md`.
- Verified with real, differentiated numbers (strictly sequential, freshly recalibrated, idle host,
  4 threads): auto (zero-copy default) = 1.19 tok/s, bf16 = 1.13, int8 = 2.60, int4 = 2.62 tok/s.
  The fix is confirmed working — three formats now take three different code paths and produce
  three different results. Unexpected result: INT8/INT4 are ~2.2x faster than the zero-copy
  default despite reading more bytes, because the general VNNI int8/int4 kernel is more
  compute-efficient per element here than the specialized Q2_0 kernel — recorded in mistakes.md
  since it contradicts the naive "smaller format = faster" assumption.
- Verification: full gcc + clang release/test/debug, plus a from-scratch ASan/UBSan run with
  `$(LIB_OBJS)` genuinely instrumented (re-confirmed for this round too — the first attempt at this
  re-verification silently reused stale non-instrumented release objects via `make test` alone,
  caught by grepping the build log for the sanitizer flags on the changed files before trusting the
  green result) — all green, zero warnings, zero failures.
- Status: ACCEPTED.

### 2026-07-16 — Diagnosed the classifier BF16≈INT4 anomaly properly instead of accepting "noise" as the answer
- Decision: user rejected an initial "hardware measurement noise" explanation for why
  BF16/INT8/INT4 classifier runs measured identical tok/s, correctly pointing out that noise alone
  doesn't explain an exact match this precise. Traced it to a real bug: Q2_0-native models
  (Ternary-Bonsai-27B included) never actually read `--classifier` in `forward.c`'s dispatch — the
  flag is accepted, echoed, and even fed into a fake performance-ceiling calculation, but the
  actual LM-head matmul always uses the same zero-copy raw Q2_0 path regardless. Fixed (at the
  time) by adding an explicit runtime warning rather than implementing full per-format
  materialization — superseded by the real fix above, this warning-only version was not the final
  state. Separately confirmed the underlying virtualized host was *also* recycled mid-session
  (hardware genuinely changed between the thread-sweep and classifier-sweep measurements) — both
  facts are true, but the no-op dispatch bug is the actual reason the three classifier configs were
  indistinguishable, not the noise.
- Also changed the startup banner to match llama.cpp's actual (unconditional-in-a-TTY) behavior,
  after being asked why llama.cpp shows its banner in one-shot mode and pz didn't — read
  llama.cpp's source to confirm it has no interactive-vs-scripted distinction at all, then verified
  both the old and new pz behavior empirically via real pty captures rather than trusting the
  source read alone.
- Fixed a batch of pre-existing compiler warnings across `src/` and `tests/` on explicit reminder
  of the bug-fix policy (see mistakes.md for the full list) — all were genuinely pre-existing and
  unrelated to this session's main work, but "pre-existing" was correctly rejected as an excuse to
  leave them.
- Verification: full gcc + clang release/test/debug, plus a from-scratch ASan/UBSan run with
  `$(LIB_OBJS)` genuinely instrumented — all green, zero warnings, zero failures.
- Status: SUPERSEDED by the 2026-07-17 entry above.

### 2026-07-17 — Engineering highlights worth crediting explicitly (fact-checked before writing)
- Decision: user asked to record credit for specific technical work in this project's own docs.
  Declined to spawn research into social-media/psychological-persuasion framing for this (out of
  scope, and in direct conflict with this repo's own docs rule to stay factual and concise —
  `.claude/rules/docs.md`); instead verified each claim against the actual code/history before
  writing anything, and only recorded what checked out:
  1. **Q2_0/VNNI kernel connection (~29x speedup)**: Ternary-Bonsai-27B's GGUF tensors were tagged
     with a type ID mainline tooling reads as one format; computing real bytes-per-tensor against
     the file revealed PrismML's actual (non-canonical) packing, which turned out to be bit-for-bit
     compatible with this project's own AVX-512 VNNI ternary "w_enc bias trick" kernel. Connecting
     the two took Q2_0 matmul from ~1% of this host's DRAM bandwidth ceiling to ~29x faster. Fully
     documented in `mistakes.md` (2026-07-16, "Q2_0 matmul was 1% of this host's own bandwidth
     ceiling").
  2. **Activations quantized once per matmul call, not once per thread**: `parallel_matmul.c`'s
     dispatcher pre-quantizes the activation row a single time and passes the result to all worker
     threads (`parallel_matmul.c:145`), instead of each of T threads redundantly re-quantizing the
     same row — a real, verified efficiency choice, not new this session but genuine and worth
     citing when describing the kernel design.
  3. **Runtime ISA dispatch avoids cliff-edge failures on hardware lacking an extension**: the real
     fallback ladder is AVX-512VNNI → AVX-512 → AVX2 → scalar (ARM: dotprod → NEON), verified in
     `simd_dispatch.c` — not "SSE" as first described to me; corrected before writing it anywhere.
     The AVX-512VBMI CPUID-lying fix (`mistakes.md`, 2026-07-16) is part of this same dispatch
     discipline: verify a feature actually executes before trusting CPUID's claim of it.
  4. **Single binary, dual weight-format support** (native packed-ternary + dense/quantized GGUF,
     no per-model rebuild) is a real, inspectable property of this codebase's architecture — worth
     stating as a differentiator in the benchmark writeup, scoped as an existing engine capability
     rather than something delivered in this session.
  - **Correction (2026-07-17), on user pushback:** originally declined to credit "our VNNI ternary
    kernel is tighter than bitnet.cpp's own reference implementation," reasoning no benchmark
    against bitnet.cpp existed *in this specific session*. User correctly pushed back — the bar for
    "is this true and ours" isn't "did I personally re-run it this chat," it's "does real, verified
    evidence exist." It does: the 2026-06-21 decision-log entry above documents a controlled,
    same-SIMD/same-thread/same-precision measurement (methodology in `BENCHMARK_REPORT.md`
    Addendum AP) showing Project Zero beats Microsoft's own `bitnet.cpp` on BitNet b1.58 by
    +19-37% at every thread count, BF16 head-to-head — a real, apples-to-apples result, not the
    broader uncontrolled "up to 5.4x" headline number (which mixes each engine's own best SIMD
    pick and is a different, less rigorous claim). That controlled +19-37% number is the accurate,
    defensible form of claim #1 and is now credited on that basis.
- Status: ACCEPTED — see README.md's benchmark section for where this is surfaced publicly.

### 2026-07-16 — Fixed a real SIGILL crash found while benchmarking classifier precision (bf16/int8/int4)
- Decision: while collecting a `--classifier` throughput sweep for benchmark documentation, every
  run crashed with `SIGILL` on this host. Root-caused (via `gdb`) to AVX-512VBMI code executing
  despite this specific virtualized (Firecracker) host's CPUID advertising VBMI support it cannot
  actually retire. Fixed rather than working around it (e.g. by just disabling calibration or the
  classifier sweep), per the "any bug found gets fixed in the same pass" policy — this crash would
  hit any user on similarly-virtualized hardware on their very first run, not just this benchmark.
  Full technical detail in `docs/ai/mistakes.md`.
- Fix shape: added a one-time, execution-verified runtime check for AVX-512VBMI
  (`sigaction`+`sigsetjmp` self-test in `cpu_features.c`) instead of trusting CPUID alone, and
  converted the two consumer call sites (`bitunpack2_vnni.h`'s Q2_0/ternary unpack,
  `parallel_matmul.c`'s INT4 classifier unpack) from compile-time-only `#if TN_HAS_AVX512VBMI`
  branching to compiling both the VBMI and non-VBMI paths always, dispatching via the verified
  runtime flag.
- Status: ACCEPTED. Verified end to end: cleared the calibration cache and re-ran
  `--classifier int4` (the exact crashing scenario) — calibration now completes both phases and
  generation proceeds normally.

### 2026-07-16 — Reversed the "flag, don't fix" call on both remaining items after user pushback
- Decision: the prior entry below deferred 2 items (Q2_0 batch/MoE VNNI path, byte-level BPE
  detokenizer) as "flagged instead of fixed." User directly challenged that ("Why did u not fix
  the remaining 2?"). Re-examined both from scratch rather than re-justifying the original
  deferral, and implemented both — see `docs/ai/mistakes.md`'s top entry for full technical
  detail. Both original blockers turned out to be weaker than assessed: the batch path had *no
  real caller at all* (not just "off the hot path"), and the detokenizer's assumed need for
  cross-call state didn't actually exist (byte-level concatenation is inherently stateless).
- While re-verifying under genuinely sanitizer-instrumented library objects (a gap in this
  session's own prior verification — `make test` alone does not actually instrument
  `$(LIB_OBJS)`, only the test files; see mistakes.md), found and fixed 2 more independent,
  pre-existing memory-safety bugs: a heap-buffer-overflow in the AVX-512BW LUT ternary kernel
  (`ternary_matmul_lut_avx512bw.c`, an unnecessary 64-byte SIMD load where only 32 bytes were ever
  used) and a 4x buffer under-allocation in `test_moe.c`'s test harness (`moe_gate_w` sized for
  `tn_i8` when the router reads it as `float`). Both fixed per the "any bug found gets fixed in
  the same pass" policy.
- Verification: `make release`, `make test` (release-mode), a full ASan+UBSan test run with
  `$(LIB_OBJS)` and all test binaries freshly compiled under sanitizer flags in one invocation
  (not the ordering-dependent `make debug` step, which is a no-op here — see mistakes.md), and
  `make debug` (main engine binary) from a clean tree — all green, for both gcc and clang.
- Status: ACCEPTED. Both items closed; no known open shortcomings remain from the Qwen 3.6
  benchmark work as of this entry.

### 2026-07-16 — Closed the Q2_0 perf gap and the remaining chat-template gaps on explicit request
- Decision: given a direct follow-up request to "fix all shortcomings" from the earlier Qwen 3.6
  benchmark (this same day), implemented the deferred Q2_0 VNNI kernel and the contained
  chat-template gaps (`|items` filter, tuple-unpacking for-loops, `loop.previtem`/`nextitem`,
  method calls on literals) rather than leaving them as documented-but-unaddressed. Left two
  items deliberately out of scope, each re-flagged explicitly rather than silently fixed or
  silently dropped:
  1. The Q2_0 *batch* matmul path (`parallel_matmul_q2_0_batch`, used for MoE per-expert
     routing) still uses the portable decode+FMA kernel. Ternary-Bonsai-27B is dense (MoE
     disabled), so this was never on the measured hot path this session, and extending the same
     VNNI trick to it wasn't verified against a real MoE+Q2_0 model.
  2. The byte-level-BPE detokenizer's incomplete GPT-2 byte-unicode reverse table (mojibake on
     non-ASCII output) — a real, pre-existing, unrelated-to-Qwen-3.6 bug found via a screenshot
     review, but a stateful rewrite of a function on every model's hot decode path, with zero
     existing non-ASCII test coverage to verify against; see mistakes.md for the full reasoning.
- Benchmark results (before -> after the VNNI kernel), same prompt, same host, 4 threads,
  greedy decoding: project-zero generation throughput went from ~0.11 tok/s to **~3.24 tok/s**
  (~29x) on the real model. Verified as a genuine speedup and not a correctness regression by
  comparing the exact sampled-token-ID sequence at matching generation steps before and after —
  identical for every step checked (both engines' greedy argmax agreed token-for-token), and a
  full 256-token completion was re-captured end-to-end producing the same coherent
  reasoning-then-answer response as before the optimization.
- Correctness verification method for the new VNNI kernel specifically: a dedicated unit test
  (`tests/test_q2_0_matmul.c`) comparing it against an independent reference decode path
  (`gguf_dequant_q2_0`, unrelated to either matmul kernel) across single-block/multi-block/
  real-model-dimension/non-block-aligned/all-zero-activation cases, run under full ASan+UBSan
  instrumentation of every object involved (not just the test file — see mistakes.md's note on
  why the first version of this test had false failures and how that was root-caused with a
  one-hot activation probe before concluding the kernel itself was correct).
- Status: ACCEPTED. gcc+clang release/test/debug all green (including the 2 new test binaries);
  real-model output re-verified coherent and consistent with the pre-optimization baseline.

### 2026-07-16 — Qwen 3.5/3.6 hybrid-attention support: architecture, benchmark engine, and scope
- Decision: implement full Qwen 3.5/3.6 (Gated DeltaNet + Gated-Attention hybrid) support,
  targeting `prism-ml/Ternary-Bonsai-27B-gguf` specifically, following the existing `has_mla`
  precedent (extend shared `MoEConfig`/`TransformerWeights`/`RunState` structs with
  `q35_*`/`has_linear_attn`-gated fields rather than new per-arch types).
- New tensor format: added `GGML_TYPE_Q2_0`/`gguf_dequant_q2_0`/`parallel_matmul_q2_0` for
  PrismML's ternary Q2_0 packing. Confirmed empirically (bytes-per-tensor computed from the real
  downloaded file, cross-checked against llama.cpp discussion #22019) that this specific file uses
  the **group-128** variant (34B/128 elems, 2.125 bpw), not mainline ggml's canonical **group-64**
  `block_q2_0` (18B/64 elems) — both share GGUF type ID 42, so the group size had to be derived
  from the file, not the type. Zero-copy: token embedding and LM head stay Q2_0-raw (dequantizing
  either fully to F32 would need ~5GB), dequanted per-row/per-token on demand.
- Benchmark engine choice: built **PrismML-Eng/llama.cpp** (the `prism` branch), not mainline
  ggml-org/llama.cpp, specifically because mainline's CPU/Metal Q2_0 kernel only covers the
  group-64 packing and cannot load this project's actual downloaded group-128 file without a
  second multi-GB download of a different GGUF variant. The fork's `QK2_0` constant (128) was
  checked in `ggml-common.h` before building to confirm compatibility with the exact file already
  on disk, letting both engines benchmark the identical `.gguf`.
- Full-model verification method: rather than trusting code review alone against the reference
  source (`src/models/qwen35.cpp`/`delta-net-base.cpp` in the same clone), correctness was proven
  by running the identical prompt through both engines and requiring matching, coherent output —
  this is what actually surfaced the final remaining bug (a transposed conv1d kernel read; see
  `mistakes.md` 2026-07-16 item 6) that line-by-line math comparison against the reference source
  had missed. Tokenization/chat-template rendering were separately confirmed byte-identical via
  `llama-tokenize -f <rendered_prompt.txt> --ids` against project-zero's own `--verbose` dump.
- Scope boundary: Q2_0 matmul performance (currently scalar-decode-to-stack-buffer +
  AVX2 FMA per 128-element block) was explicitly left unoptimized — the task was correctness +
  running the model + benchmarking existing behavior, not a performance pass. This shows up
  directly in the benchmark: project-zero's Q2_0 kernel is markedly slower than the reference
  engine's (see the benchmark artifact for numbers on this specific 4-core host). Flagged as a
  known, deliberately out-of-scope follow-up rather than silently accepted.
- Status: ACCEPTED. Full architecture verified end-to-end against the real 27B model: gcc+clang
  release/test/debug all green (incl. new `tests/test_chat_template.c`, 18 cases), coherent
  reasoning output produced and cross-checked token-for-token against the reference engine's
  continuation of the same prompt.

### 2026-07-16 — Process decision: bugs get fixed on discovery, not just logged
- Decision: any bug found during a task — including pre-existing ones unrelated to what's being
  worked on, surfaced incidentally via ASan/UBSan/ThreadSanitizer, manual/screenshot review, test
  failures, or code reading — gets fixed in the same pass. "Pre-existing" or "unrelated to this
  change" is no longer an acceptable reason to leave a confirmed real defect in place.
- Trigger: a ~1.2MB ASan leak (49k+ allocations) surfaced while verifying the Phase 22.5 CLI
  banner/spinner work was initially treated as a pre-existing, out-of-scope finding and merely
  documented. On follow-up, traced to two real, small, fixable bugs — (1) `tokenizer_free()` in
  `src/cli/main.c` was gated on `args.tokenizer_path`, which is unset for the common GGUF-auto-
  load tokenizer path, so cleanup silently never ran; (2) `GGUFHeader`'s heap-allocated
  string-metadata copies (`parse_meta_entry` in `src/core/gguf_reader.c`) had no corresponding
  free function at all. Both fixed same-session; see `docs/ai/mistakes.md` (2026-07-16) for the
  full writeup.
- Canonical rule added: `docs/ai/engineering-rules.md` § "Bug-fix policy" — only exception is a
  fix requiring a large architectural change, which must be flagged to the user explicitly
  rather than silently fixed or silently left. Synced to all adapters (`.claude/rules/core.md`,
  `.github/instructions/core.instructions.md`, `.agents/rules/core.md`).

### 2026-07-15 — Phase 22: Web UI & API/DX hardening — tech + scope decisions
- Decision: project-zero has no UI/UX beyond a raw JSON API and a plain-text CLI (confirmed:
  no `ui/`/`web/`/`static/`/`.html`/`package.json` anywhere pre-Phase-22; `src/api/http_server.c`
  exposed only `GET /v1/models`, `POST /v1/chat/completions`, `GET /health`). Closing the gap vs.
  leading engines (llama.cpp server, Ollama, LM Studio) requires a web chat UI, HTTP API
  hardening (CORS/auth/metrics/OpenAPI), and CLI/REPL polish (color/progress/markdown).
- Web UI tech: **Vite + Svelte** SPA (a lighter analogue of llama.cpp's SvelteKit server UI — no
  SSR needed since the C server only serves static files), built via an npm step used only by
  *contributors* touching `webui/src`. The built `webui/dist/` bundle is embedded into the C
  binary as a generated, **git-committed** byte-array TU (`src/api/webui_bundle_generated.c`),
  so ordinary `make release`/`cmake --build` and CI stay 100% Node-free by default — mirrors
  llama.cpp's own build-then-embed pattern. `make webui-bundle` (opt-in, never in `all`/`test`)
  regenerates it; a `webui.yml` CI job scoped to `webui/**` fails on drift.
- Scope decision (concurrency): the HTTP server's single-threaded/serial `handle_connection()`
  model is **rearchitected** to per-connection threads + a `generation_mutex` (only one
  `generate_with_callback` in flight at a time; second concurrent chat request gets `429`), so
  the web UI's static assets and Stop/Cancel button aren't blocked behind an in-flight
  generation. This is a real concurrency change to `http_server.c`, not pure presentation —
  verified with ThreadSanitizer in addition to the usual ASan/UBSan pass.
- Scope decision (image upload): included now. Requires extracting `main.c`'s inline
  vision-loading block into a reusable `multimodal/vision_pipeline.c` function callable from
  both the CLI and `--server` mode, plus raising `HTTP_MAX_BODY_BYTES`/`CHAT_MAX_CONTENT` to fit
  base64 images.
- Mandatory verification additions (user-specified, apply project-wide going forward for this
  kind of change): (1) any refactor of existing non-UI code done in service of a UI change (the
  two items above) must be verified with a before/after run of every currently-tested model,
  timestamped raw-output screenshots, and a text+tok/s diff against baseline — extends the
  existing golden-output/A/B practice, does not replace it; (2) every UI/UX screenshot (web +
  CLI) is graded against a written design-principles reference (`docs/design/ui-ux-principles.md`)
  via independent image review before being accepted, looping fix→recapture on failure.
- Capture tooling: investigated `docs/tty_bitnet.png`/`demo_bitnet.gif` — confirmed **manually
  captured**, no script/tool/CI step produces them (repo-wide search for vhs/asciinema/ttyrec/
  `.tape` files found zero hits). Phase 22 introduces the first real capture tooling: Playwright
  (headless Chromium, pre-installed in this environment) for the web UI, and a scripted terminal
  capture for the CLI/REPL (see `docs/design/ui-ux-principles.md`/Phase 22.4 notes for the exact
  tool, since `vhs` requires `ttyd`+`ffmpeg` which are not present in this environment).
- Full design: see the Phase 22 plan; sub-phases 22.0 (docs) → 22.1 (API hardening) → 22.2 (web
  UI) → 22.3 (CLI polish) → 22.4 (design QA/regression/README).

### 2026-06-21 — Claim corrected to same-SIMD/same-thread/same-precision; hero = beats bitnet.cpp
- Decision: The README headline claims only what holds apples-to-apples. Fresh three-engine
  measurement on one Xeon (same SIMD, per-thread, matched precision) shows: Project Zero
  beats Microsoft `bitnet.cpp` on BitNet at every thread (+19…+37%, BF16 head; 1.80× / 95%
  DRAM ceiling tuned), and on dense SmolLM2 beats `llama.cpp` at 1–3 threads but trails at the
  4-thread peak (−12%). So **drop any blanket "beats llama.cpp"**; hero = beats bitnet.cpp +
  only single no-dep binary running ternary AND dense. DeepSeek MoE 7× gap stays visible.
- Wording: marketing copy/PNGs must **not** use the word "honest" (reads as justifying);
  state facts confidently instead. (Internal docs may still discuss honesty.)
- Methodology: TG steady-state; PZ via `[gen]` over 128 tok; competitors via `llama-bench
  -n 128 -r 5`; warm cache; one test at a time; full results in BENCHMARK_REPORT.md Addendum AP.
- Gotcha (recorded): the container's host CPU migrated mid-session (Xeon 2.10→2.80 GHz; the
  2.80 lacks `avx_vnni`), which SIGILLs native-built competitor binaries and cripples
  bitnet.cpp's i2_s kernel (0.58 tok/s). PZ is unaffected (runtime SIMD dispatch). Comparison
  numbers are from the 2.10 GHz host where both engines had their VNNI kernels; live tty/video
  demos are PZ-only on the current host and labelled as such.
- Assets added: `docs/benchmark_bitnet.png`, `docs/benchmark_smollm2.png` (bar charts),
  `docs/tty_bitnet.png`, `docs/tty_smollm2.png` (live terminal captures), `docs/demo.webm`.

### 2026-06-20 — README repositioned as a "claim + proof" star-conversion page
- Decision: Lead the README with an honest performance claim ("beats `llama.cpp`/`bitnet.cpp`
  in some configs"), an above-the-fold benchmark table, visual proof, a one-command `make demo`,
  and exposed audit/QA links. Detailed technical content (CLI, architecture, DeepSeek, limits)
  is kept below, nothing removed.
- Honesty rule (binding): every headline win states its config; the losses stay visible —
  DeepSeek-V2 MoE ~7× behind llama.cpp (expert scatter) and SmolLM dense losing at T=1–2.
  Audience is systems devs who will scrutinize; an overclaim that doesn't survive `make demo`
  costs more credibility than it gains.
- Added: `make demo` target (downloads SmolLM2-135M GGUF, runs golden prompt; tokenizer is
  embedded so no `--tokenizer`), `docs/GROWTH_STRATEGY.md` (distribution playbook), and three
  committed proof images under `docs/` (fresh-Xeon terminal card + two OpenBenchmarking result
  screenshots, rendered via headless Chromium / Playwright).
- Reproduction note: the cloud host is itself an Intel Xeon 2.10 GHz / AVX-512 VNNI, so the
  fresh run (BitNet 40.42 tok/s, SmolLM2 142.39 tok/s, INT4) is legitimately comparable to the
  documented Xeon numbers. Project Zero reads BitNet only from native `.bin` (no ternary-GGUF
  support), so the BitNet model was converted from HF safetensors; bf16 tensors were re-encoded
  to f32 first because `convert_hf_bitnet.py` uses numpy (no bf16 slicing) — a one-off
  workaround, the committed tool was not modified.

### 2026-06-19 — Prebuilt x86-64 binary via a tagged GitHub Release
- Decision: Ship a portable prebuilt `adaptive_ai_engine` as a GitHub Release asset, built by a
  new `make dist` target and published by `.github/workflows/release.yml` on `v*` tag push.
  First release tagged `v0.1.0` (pre-1.0 → `prerelease`).
- Portability decision (key): `make release`'s `-march=native` is NOT distributable (the
  AVX-512-VNNI CI runner would bake in AVX-512 → SIGILL on older CPUs). Use **per-TU
  multiversioning**: bulk at `-march=x86-64-v2`, each SIMD kernel TU carries its own ISA flag,
  and `simd_dispatch.c` is compiled at the baseline with `-DTN_FORCE_DISPATCH_ALL` so AVX2/
  AVX-512/VNNI are selected at RUNTIME (the design `simd_dispatch` already implements). Static
  `-static-libstdc++ -static-libgcc` → only libc/libm at runtime.
- Min-CPU envelope: starts + runs BitNet ternary at x86-64-v2; quant/dense GGUF (Q4_K/F16) need
  AVX2 (those kernels are compile-time AVX2-or-scalar, called directly). Documented in
  `docs/RELEASING.md`.
- Supply chain: avoid third-party Actions (cut the release with the `gh` CLI), least-privilege
  `permissions` (only the publish job gets `contents: write`); SHA-pinning noted as a follow-up.
- Status: ACCEPTED; verified gcc release/test(46)/debug/dist + clang release/debug/dist green,
  golden output (France→Paris, Germany→Berlin) correct across scalar/avx2/avx512f/vnni and
  T=1/2/8. (clang `make test` is blocked only by a missing ASan runtime in the local container.)

### 2026-06-07 — Adopt a cross-tool AI development system with one source of truth
- Decision: `docs/ai/**` is canonical; Claude Code, GitHub Copilot, and Google Antigravity
  files are thin adapters that summarize and link here. All such files are dynamic and updated
  proactively every session.
- Rationale: prevent three drifting instruction systems; preserve context across tools.
- Sync rule: on a durable change, update `docs/ai/**` first, then adapters, then record in
  `change-trace.md`. See `tool-sync-policy.md`.

### 2026-06-07 — `master` is the canonical branch; `docs/...` branch archived, not merged
- Decision: Do not merge the unrelated-history `docs/readme-footer-openbenchmarking` branch.
  Verified `master` is a strict superset of its code; archived the branch as a git bundle and
  (pending) remove it from the public remote.
- Rationale: unrelated histories add no code; the branch holds stale tests and messy history.

### 2026-06-07 — Production OOM guard in `run_state_alloc`
- Decision: Add a deterministic size guard (reject buffers >32× available RAM) instead of
  relying on `calloc` returning NULL.
- Rationale: cross-platform determinism (macOS over-commits). 32× headroom never rejects a
  runnable config; all three models re-verified unchanged.
- Status: ACCEPTED, merged via PR #6.

### 2026-06-07 — CI fixes are test/build-only except the one guard above
- Decision: Keep production engine behavior unchanged; fix CI by fixing test harness + Makefile.
- Rationale: "no new development / no regression" constraint; the failures were test-side.

### 2026-06-07 — Regression measured by A/B on the same hardware
- Decision: Because the cloud CPU differs from documented i5-11300H/Xeon baselines, prove "no
  regression" by building HEAD vs a known-good commit on the same host and comparing tok/s +
  golden outputs, rather than comparing to the documented absolute numbers.
- Rationale: absolute tok/s isn't portable across CPUs; relative A/B is.

### 2026-10-07 — `safe_alloc`: checked allocating as the front door for required buffers
- Decision: Add `memory/safe_alloc.{h,c}` — `tn_safe_malloc/calloc/realloc/aligned_alloc`
  trap deterministically (one-line diagnostic + `abort`) on absurd size or allocation
  failure instead of returning NULL. Generalize the private `run_state_alloc` OOM guard
  into a shared `tn_alloc_too_large()`. Add the pow2/align bit helpers (`tn_is_pow2`,
  `tn_next_pow2`, `tn_align_up`).
- Rationale: `engineering-rules.md` already mandates trapping absurd allocations (macOS
  over-commits; relying on NULL is not portable). The guard lived privately in
  `run_state.c`; required buffers should never hand back NULL. No new allocator — a checked
  front door onto the existing `tn_aligned_*` / `tn_size_mul*` helpers.
- Adopt where the buffer is *required* (`generate` prompt tokens); keep NULL+fallback where
  the caller can still degrade (the Q2_0 VNNI batch matmul).
- Also: the Q2_0 VNNI batch matmul's five per-call `malloc`s collapse to one checked,
  overflow-guarded carve — fewer allocator round-trips on the hot path.
- Status: OPEN (PR to `master`).

### 2026-11-20 — Scoped bare blocks (`{ ... }` inside a function) are allowed style in C
- Decision: A bare `{ ... }` block that limits the scope of a few locals (or of a `const` alias) is
  idiomatic ISO C and stays allowed. Function definitions keep the project's K&R brace placement
  (`clang-format` enforces it); a bare block is formatted as any other block, with its opening
  brace on the line of its own and its content indented.
- Rationale: C99 and later give blocks their own scope, so a block is the plain way to end the
  lifetime of temporaries (for example the `base`/`pb` pointers in `configure_server`) without a
  helper function whose only purpose is a name. Banning it would push code toward more small
  helpers with one caller, which the single-responsibility rule does not ask for.
- Status: decided by the maintainer (2026-11-20); no code change.

### 2026-11-20 — Closed-enumeration switches stay switches; quant and architecture dispatch use tables
- Decision: A `switch` over a closed enumeration of one grammar (the chat-template lexer and
  AST, the pre-tokenizer, the JSON and GGUF value types, the KV cache type, the JSON grammar
  states) stays a `switch`: the compiler checks that every case is handled and nothing outside
  the file needs to know the cases. Dispatch that grows when a model family or a quantisation
  format is added is a table instead: the architecture loaders are `k_arch_loaders` in
  `src/runtime/gguf_loader.c` (name, loader, BF16-head flag), and per-format knowledge (block
  size, bytes per block, dequantiser) belongs in one place per format. A new architecture or
  quantisation is one table row plus its function, not an edit to a chain of `strcmp`s.
- Rationale: a table is better where the set of cases is open and owned by data (models,
  formats); a `switch` is better where the set is closed and owned by a grammar. Converting the
  second kind would trade compiler exhaustiveness checks for indirection.
- Status: decided by the maintainer (2026-11-20). The architecture table exists; moving the
  per-format quantisation switches into one table is tracked under 8.a.

### 2026-11-20 — Third-party Claude Code plugins: pin the marketplace to a commit, until then a documented exception
- Decision: `.claude/settings.json` should name the `claude-plugins-official` marketplace with a
  commit (`ref`) so the two enabled plugins (`superpowers`, `mattpocock-skills`) cannot change
  under a session without a reviewed commit here. The commit of that marketplace repository has
  to be chosen and verified by someone who can read it; until then the marketplace stays
  unpinned. This is a recorded, time-limited exception: the repository rules in `docs/ai/**`
  and the adapters override any plugin skill (`tool-sync-policy.md`), the plugins are read-only
  skill text, and the `SessionStart` hook runs the repository's own `tools/git_sync_check.sh`.
- Status: exception open; the pin is listed in the maintainer's open decisions.

### 2026-12-11 — LoRA on Qwen 3.5 full-attention layers: a Q output width in the adapter header
- Decision: Qwen 3.5 q_proj emits [query|gate] per head (2·n_head·head_dim) while O reads
  n_head·head_dim, so the `.lora.bin` header gains `q_out_dim` at bytes 40..43 (previously
  reserved zero; 0 means "equals q_dim", so every existing file keeps its meaning and hash).
  The hook lives in `transformer/qwen35_lora.c` and the attention file only calls it; on Prism
  models the adapter sees the un-folded input (`prism_site_unapply`). Linear-attention (GDN)
  layers carry no adapter; `convert_lora.py --zero-missing-layers` fills them with zeros.
- Status: verified on the 2B Prism model (zero adapter = base output, non-zero changes it);
  no external numeric oracle exists for LoRA on folded weights, only the identity unit test.

### 2026-12-11 — MTP speculative decoding: greedy, one-shot, no speed-up on 4 cores
- Decision: `--mtp` drafts one token with the model's `nextn` block and verifies it with a batched
  2-row pass; a rejected draft restores the GDN state copied after row 0 (`Q35Ckpt`), so output is
  identical to plain greedy. Scope: `--prompt`, temperature 0, Qwen 3.5 Q2_0, no LoRA/draft model.
- Evidence: Ternary-Bonsai-2.5-27B-mtp, 4 threads: 30/33 drafts accepted, output equal to plain;
  single pass 0.54 s, 2-row pass 0.75 s, MTP step 0.045 s (0.026 s without the head), so about
  2 tok/s either way. The host is compute-bound (13 GB/s of 46 GB/s), so batching saves little.
- Revisit when the rows kernel or per-row stages get cheaper, or on hosts with spare bandwidth.

### 2026-12-25 — Start with no model; load one picked from the catalogue (issue #153)
- Decision: `pz --server` and a terminal `pz` start without `--model` and load one later in the same
  process. The model slot goes one way (none → loading → ready) and is never swapped, so requests
  read model fields without a lock once it is ready; only the publish step and the routes that
  report on the model share a mutex. Catalogue ids only on `POST /v1/models/load`.
- Alternatives: restart the process with `--model` (drops the port, downloads and the browser's
  connection); switching between models (needs reference counts on everything a request reads:
  a later, separate change).
- Areas: `src/api/model_endpoint.c`, `http_connection.c`, `src/cli/session_runtime.c`,
  `session_repl_empty.c`, `webui/`.
