# Changelog

All notable changes to Project Zero are documented in this file.

The format is based on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the major
version is 0, a minor bump (0.x.0) may carry breaking changes; they are always listed under
**Changed**, **Deprecated** or **Removed**.

Every user-facing change adds a line under **[Unreleased]** in the same commit; at release time the
section becomes the version's entry and is published as its GitHub release notes. Writing rules:
[`docs/ai/changelog-guidance.md`](docs/ai/changelog-guidance.md); release steps:
[`docs/RELEASING.md`](docs/RELEASING.md).

## [Unreleased]

### Changed
- **Server:** a second chat request that arrives while one is generating now waits its turn
  instead of failing with 429: `--queue-size` defaults to 8 (was 0; `--queue-size 0` brings the old
  behaviour back). A refused request (queue full or timed out) now carries `Retry-After: 1` and a
  stable error `code` (`generation_in_flight`, `queue_full`, `queue_timeout`), also in the
  streamed error event. Fixes chat front ends that fire a background title request beside the
  next message (#149).

- Log a connecting client as its network with the last octet masked (`192.168.1.x`) in `--verbose` mode, instead of its full address.
- Speed up the quantised LM heads: `--classifier int8` decodes BitNet 2B-4T 44% faster (18.0 to 25.9 tok/s) and `--classifier int4` 30% faster (20.4 to 26.5 tok/s), 4 threads, 2.10 GHz Xeon, the default head unchanged at about 21.5; both now beat the default, and the portable release binary uses the same AVX-512 kernels as a native build.
- Redo the first-run hardware calibration: SIMD tiers are compared in interleaved rounds and one replaces the default only when it wins a sign test and clears a 5% margin, and the thread count stays at the physical-core count unless another count is clearly faster. Existing calibration caches are discarded and rebuilt once on the next run (about a minute).
- Label the web UI's per-reply usage line in tokens ("7 reply tokens · 37 prompt tokens" instead of "7 tokens · 37 prompt"); hovering it explains that the prompt count includes the chat template and any system message.

### Removed

- Remove the unused AVX-512 LUT ternary kernel (`src/math/ternary_matmul_lut_avx512bw.c`, LGPL-3.0-or-later) and its test: nothing in the engine called it, the binary and its speed are unchanged. `LICENSE-LGPL-3.0.txt` is no longer shipped in release archives or installed, and the README, `NOTICE` and the SBOM say MIT only.

### Added
- Add `pz catalog` (alias `pz models`): the models pz knows grouped by family (SmolLM2, Qwen, BitNet and ternary models, DeepSeek-V2-Lite), each with the file recommended for your RAM, its size, whether it `fits`, is `tight` or `too large` (with the numbers), whether it is already downloaded, its licence and how well it is tested. `--all` also lists models too large for the machine, `--plain` and `--json` give stable output for scripts, `--offline` is accepted.
- Make `pz pull` accept a catalogue id: `pz pull smollm2-1.7b` downloads the file recommended for this machine and `pz pull smollm2-1.7b:Q8_0` a chosen one. `pz pull owner/repo[:quant]` works as before.
- Add `/models`, `/catalog [family]` and `/pull <number|id>` to the chat REPL: list what is downloaded and what can be, and download a model while chatting (the running model is not swapped; `/pull` prints the `pz --model` command to use the new one).
- Image input now works with the model's chat template, from the command line (`--image x.png --prompt "..."`, no `--raw-prompt` needed) and from the HTTP API (`image_url` content parts on `/v1/chat/completions`, streaming or not): the prompt is cut where the template puts its image marker (`<image>` for SmolVLM; a template without one gets the image at the start of the message) and the 64 image embeddings are inserted there, so the model reads `[text before][image][text after]` and answers about it. A 64x64 red square on white is now called red through all three paths. Only the newest image of a conversation is used; images of earlier messages are replaced by a short text note. An image that cannot be decoded is answered with `400`, and image input cannot be combined with tools, `best_of` or `mcts`. A text-only request after an image request is unchanged.
- Load standard multimodal projector GGUF files (`mmproj-*.gguf` from llama.cpp, SigLIP/CLIP tower with the Idefics3 pixel-shuffle projector, e.g. SmolVLM) directly: `--vision mmproj.gguf --proj mmproj.gguf` replaces the `tools/extract_multimodal.py` step, detected from the file; F32, F16, BF16 and Q8_0 tensors load, widths come from the file's `clip.*` metadata, and another projector type or an image normalisation other than 0.5/0.5 is refused with the reason. The output matches an independent numpy reference to 1.2e-4 on SmolVLM-256M. `vision.bin` / `projector.bin` keep working. Use `--raw-prompt` with a SmolVLM-style prompt for now (the chat template re-opens the user turn after the image).
- Accept `tool_choice: "required"` with several tools on `/v1/chat/completions`, streaming or not: the reply is exactly one call to one of the offered tools, and the tool name the model writes picks which `parameters` its arguments must validate against (it answered `400` "exactly one tool" before). A `parameters` schema the server cannot compile answers `400` naming the function.

- Add `pz pull <owner>/<repo>[:<quant>]`, `pz list` and `pz run <model>`: download a GGUF from Hugging Face into the models folder with a SHA-256 check (an interrupted download resumes, a mismatching file is deleted), list the models with size and architecture, and run a pulled model by name. `HF_TOKEN` unlocks private repositories and is never printed.
- Load standard GGUF LoRA adapters directly: `--lora adapter.gguf` accepts the files llama.cpp's `convert_lora_to_gguf.py` writes (F32, F16 or BF16 attention and FFN projection adapters), detected from the file, with no conversion step; `.lora.bin` adapters keep working, and `tools/lora_bin_to_gguf.py` rewrites a `.lora.bin` as a GGUF adapter. An adapter that targets embeddings or the output head, or a layer the model lacks, is refused with the tensor named instead of being partly applied.

- Add OpenAI `tools` and `tool_choice` to `/v1/chat/completions`, streaming or not: a model's chat template that mentions `tools` renders the definitions and the tool turns itself, any other template (and models without one) gets a documented Hermes-style `<tools>` block; a reply with `<tool_call>` blocks or a single `{"name","arguments"}` object becomes `message.tool_calls` with `finish_reason` `"tool_calls"`, and assistant `tool_calls` plus `role: tool` messages are accepted in the history. A named `tool_choice` (or `"required"` with one tool) forces the call through the JSON Schema grammar, so its arguments always validate. Tools next to `response_format`, `best_of` or `mcts`, `"required"` with several tools and tools on `/v1/completions` answer 400; `functions` and `function_call` stay 400.
- Add `response_format: {"type":"json_schema","json_schema":{"schema":{...}}}` to `/v1/chat/completions` and `/v1/completions`: the token mask follows a documented JSON Schema subset (`type` as a name or list, `properties`, `required`, `enum`, `const`, `items`, `additionalProperties` true or false, nesting), so every finished reply validates against the schema, streaming or not. Properties are written in schema order and none the schema lacks; a keyword outside the subset (`pattern`, `anyOf`, `$ref`, `minimum`, ...) answers 400 naming it, where `json_schema` used to answer 400 for everything.
- Add `POST /v1/completions` (OpenAI text completions): the `prompt` (a string, or an array holding one string) is fed to the model as given, with no chat template, and answered as a `text_completion` object or, with `"stream": true`, `text_completion` chunks ending in `[DONE]`. It takes the sampling, `stop`, `seed`, `cache_prompt` and `best_of` fields of `/v1/chat/completions`, shares its API key, CORS, request-ID and error handling, and answers 400 for `echo`, `suffix`, `logprobs` above 0, `n` above 1 and several prompts in one request instead of ignoring them.
- Add `POST /v1/embeddings` (OpenAI embeddings): `input` is a string or an array of up to 64 strings of at most 512 tokens each, the reply carries one unit-length vector per input (the model's mean-pooled final hidden state, the same one `--memory-db` uses), as floats or, with `"encoding_format": "base64"` (the openai-python default), as little-endian float32. `dimensions` and token-id inputs answer 400; MoE, MLA, state-space and Q2_0 models answer 501 because they have no embedder. The embedder is created on the first request, so a server that is never asked for embeddings uses no extra memory.
- Run group-64 Q2_0 matmuls (Ternary-Bonsai 2.x) on the AVX-512 VNNI kernel as well: Ternary-Bonsai-2-2B decodes at about 35 to 39 tok/s on a 4-core host, up from 2.1 on the portable kernel, and Ternary-Bonsai-2.5-27B at 2.65 tok/s, up from about 1. Perplexity is unchanged (65.93 against 65.98 for the 2B on the same text).
- Add `--mtp` (and `pz config set mtp true`): greedy `--prompt` runs of Qwen 3.5 Q2_0 files that carry a multi-token-prediction block (Ternary-Bonsai-2.5-27B-mtp) draft one token with that block and verify it in a batched pass, rolling the recurrent state back on a miss. Output is identical to plain decoding (30 of 33 drafts accepted on a 64-token run); on a 4-core host the speed is unchanged (about 2 tok/s) because the 27B is compute-bound there, so the gain needs spare memory bandwidth.
- Apply `--lora` adapters to the full-attention layers of Qwen 3.5/3.6 models (including Prism ones), where q_proj also emits the attention gate; `tools/convert_lora.py` gains `--q-out-dim` and `--zero-missing-layers` for the hybrid layout.

- Run PrismML's Ternary-Bonsai 2.x models (Qwen 3.5 hybrid with Prism Hadamard-latent weights, verified on Ternary-Bonsai-2-2B and Ternary-Bonsai-2.5-27B): the engine reads `prism.hadamard.*` from the GGUF and applies the signed block Walsh-Hadamard transform to the folded projections' inputs, the inverse to embedding rows and the head input, and the grouped value-head order for `ssm_out`. It also accepts these files' group-64 Q2_0 weights (detected per file from the tensor layout; group-128 files are unchanged), F32 `ssm_alpha`/`ssm_beta`, a tied output head, and a trailing MTP block (not loaded; speculative decoding with it is not supported). `The capital of France is` completes with `Paris` and greedy output matches the reference engine.
- Add `--log-format text|json` and `--log-level debug|info|warn|error` (also `pz config set log-format` / `log-level` and `PZ_LOG_FORMAT` / `PZ_LOG_LEVEL`): every diagnostic the program writes to stderr, and the status lines it prints at startup (model summary, calibration, hardware choices, server messages), now go through one logger. With `--log-format json` stderr carries exactly one JSON object per line (`{"ts","level","component","msg"}`), startup status lines move from stdout to stderr as JSON, an `Authorization:` header, `Bearer` token or `api_key=` value is redacted, and control characters are escaped so a value cannot forge a log line; stdout then holds only program output (generated text, the banner and hardware table, `--help`, results). `--verbose` still turns on the debug lines (it now means `--log-level debug`). The default text format prints the same bytes as before.
- Echo an `X-Request-ID` header on every API response (the client's own when it is 1 to 64 characters from `A-Z a-z 0-9 . _ : -`, a generated one otherwise) and log it with the status of each request in `--verbose` mode, so a request can be matched to its log line.
- Publish a CycloneDX software bill of materials (`sbom.cdx.json`) with each release and attach a signed build-provenance attestation to the archive, `install.sh` and the SBOM; check one with `gh attestation verify <file> --repo shifulegend/project-zero`.
- Add `--rate-limit <n>` (default 20 requests per second, 0 = off; also `pz config set rate-limit`): the API's cheap non-generation routes (`/v1/models`, `/v1/config`, `/v1/update*`, `/v1/prompt_cache*`, `/v1/selfcheck`, `/v1/watermark/detect`) answer `429` with a `Retry-After` header once the limit is exceeded. Chat generation, `/health`, `/metrics` and the web UI files are not limited.
- Add `--max-prompt-bytes <N>` (default 1048576; 0 = no cap; also `pz config set max-prompt-bytes` and reported as `features.max_prompt_bytes` by `GET /v1/config`): a chat request whose message text is longer than the cap is answered with `400` and a message naming the flag, instead of being cut or consuming memory without a bound. The 8 KiB cut that used to drop the end of a long message that carried an image is gone (the buffer follows the message), so this cap is the one limit on prompt size.
- Add `--client-timeout <s>` (default 30; 0 = never) and `--max-connections <N>` (default 64; 0 = unlimited), also available as `pz config set client-timeout` / `max-connections` and reported by `GET /v1/config`-style server info: the server drops a client that sends or reads nothing for the timeout, and answers `503` with `Retry-After` when more connections than the cap are open. Before, one stalled client held a server thread forever and a flood could create unbounded threads.
- Add `--act-quant auto|int8|float` (also `PZ_ACT_QUANT` and `pz config set act-quant`): choose the activation numerics of ternary (BitNet) matmuls independently of `--simd` (`auto` takes the numerics of the calibrated tier, prints them at startup with the measured int8 and float tier speeds and, on a ternary model, checks int8 against the accuracy bar once per model and setting, caching the verdict in `~/.project-zero/selfcheck.txt`, falling back to float activations if it fails); `float` skips the int8 tiers (VNNI, AVX-VNNI, dotprod) and runs float32 activations.
- Add an accuracy probe: `pz --self-check` scores a built-in passage with the configured numerics and LM head against float activations and a BF16 head and exits 1 when perplexity rises by more than `--quality-tolerance` percent (default 1.0, `pz config set quality-tolerance`); `--self-check-tokens` sets its length. An explicit `--classifier int8`, `int4` or `auto-fast` that fails it falls back to a BF16 head at startup with a message (`--quality-tolerance 0` keeps the request as given; BitNet 2B-4T with `--classifier int4` reads about +9% on the probe, so it needs `--quality-tolerance 10`): Mamba-130M with `--classifier int4` answers correctly again instead of producing gibberish.
- Add `POST /v1/selfcheck` and a Settings → Server defaults panel in the web UI that shows the active numerics, runs the probe and saves `act_quant` and `quality_tolerance` for the next start; `GET /v1/config` reports them under `runtime`.
- Add `--no-calibrate` (also `PZ_NO_CALIBRATE=true` or `pz config set no-calibrate true`): never load, run or save the hardware calibration, so a run uses the highest SIMD tier and the detected thread count.
- Warn on stderr when a chat template renders a prompt that ends with the end-of-sequence token, and when a chat generation ends with 0 tokens; the second warning names the first token the model chose and the last prompt token.

### Fixed
- Render chat templates that use Jinja's `capitalize` and `title` filters (they were passed through unchanged, so SmolVLM's template wrote `user:` instead of `User:`), and give chat templates that read typed content parts (SmolVLM, Idefics3 family) their messages in that form: a text-only chat with such a model used to render every turn empty.
- Run the two-layer MLP vision projector's activation as GELU: the code applied SiLU under a comment that said GELU, so LLaVA-style projectors produced wrong image embeddings.
- Answer a chat request nested deeper than 256 levels with a `400` that says so (it said only "Invalid JSON"), and refuse a `response_format` schema whose property name or `enum` / `const` value contains `\u0000` (it was matched cut short at the NUL).
- MoE models (DeepSeek-V2, Qwen3-MoE): the read-ahead hint for the selected experts' weights never took effect, because the kernel refuses a hint that does not start on a page boundary and expert tensors rarely do; it now starts at the enclosing page. Output is unchanged; on DeepSeek-V2-Lite Q2_K the speed was the same within noise (2.01 vs 1.98 tokens/s).
- Refuse a vision projector file whose header sizes overflow instead of accepting it (its tensor pointers could then run past the end of the mapped file), and stop a nonsense CPU cache report (CPUID leaf 4) from overflowing the cache size.
- With `--parallel`, a request no longer hangs the scheduler when an idle slot's KV memory cannot be released (it waited forever instead of queueing behind active requests), and stopping the server right after starting it no longer races the listener thread.
- Align the docs with the program: `--kv-type` accepts `int8`/`int4` as the README says (as well as `i8`/`i4`), `--help` prints the `--json` note under `--json` instead of under `--raw-prompt`, the web UI guide shows the `.bin` vision and projector files that `tools/extract_multimodal.py` writes, and the dead CI badge and two dead README anchors are gone.
- Make the chat-template `tojson` filter write real JSON (it passed its operand through unchanged, so a template that prints its `tools` list saw the value's text instead of JSON).
- REPL: a line starting with `/` is a command, so an unknown one (`/unknowncmd`) prints `Unknown command: ... Type /help for commands` instead of being sent to the model; start a prompt with `//` to send a leading slash. The `[gen] N tok/s` line now comes after the end of the reply instead of in the middle of its last word.
- REPL `/agent` answers instead of printing only `<|im_end|>`: the question goes through the model's chat template, `--max-tokens` counts reply tokens rather than prompt positions, and end-of-turn tokens are not shown. `/context` reports the tokens the last reply used (each REPL line is its own conversation) instead of a counter stuck at 0.
- Improve web UI keyboard, screen-reader and phone use: `Escape` closes Settings and Watermark and returns focus to the button that opened them (focus moves into the panel on open and Tab stays inside it); the message box has a label and a visible focus ring; the conversation is a polite live region; the page has an `h1`; buttons are at least 44 px tall on phones and touch screens (they were 30-35 px); hover highlights no longer stick after a tap; below 640 px the top bar shows the name as text instead of the 5 px block wordmark, which blurred and wrapped to two rows; and the model line no longer leaves a dangling `·` at the end of a wrapped row.
- Fix web UI contrast and scrolling: links (such as Settings > Updates > Changelog) use the theme colour instead of the browser's default blue, which read 1.94:1 on the dark theme; the light theme's green is darkened from `#1f8a5f` to `#176b49` (white text on it goes from 4.32:1 to 6.49:1); every disabled button is dimmed with a not-allowed cursor; and a streaming reply no longer pulls the chat back to the bottom while you have scrolled up to read earlier messages (it follows only while you are within 48 px of the bottom, with no smooth-scroll animation restarted per token).
- Open the web UI's Settings and Watermark panels as a side drawer (a full-height sheet on phones) over a dimmed page instead of inline above the chat: opening Settings used to push the chat down by 528 px on a 1440x900 screen and, on a 390x844 phone, drew its fields over the message box and Send button. The drawer scrolls on its own and shows a shadow at the edge where more settings remain.
- Leave `act-quant` out of `--self-check` (and `POST /v1/selfcheck` reports `"act_quant":"n/a"`) for a model without ternary layers, where `--act-quant` does nothing; a dense model on a BF16 head now reports `already the reference` instead of comparing a run with itself.
- Drop the repeated thread count from the startup `Active: N threads | ... | NT | ...` line.
- Start the `--best-of` and `--mcts` summary lines on their own line, as the `[gen]` line already does, so they no longer run into the last word of the reply (`Tokyo.[best-of] 2 candidates ...`).
- Refuse an empty or unrecognised model file with `Invalid or empty model file` (or `Invalid model file (not GGUF or native ternary)`) before anything else is printed, instead of announcing `Model format: native ternary` and then failing to map it.
- Print `Data/token`, `Model in L3` and the tok/s ceiling once, after the model is loaded and from its real size (a 138 MB SmolLM2 Q8_0 file used to start with "1149 MB, Model in L3: no, ceiling 47 tok/s" from BitNet-2B constants and then correct itself), and drop the ceiling from the `Active:` line.
- Run `--plan-layers` and `--watermark-detect` from the model file's header and tokenizer alone: no hardware tuning, thread pool, weights or KV cache are set up, and the file is read on demand instead of pre-faulted. On SmolLM2-135M Q8_0 `--plan-layers` takes 4 ms and 13 MB (was 261 ms and 689 MB) and `--watermark-detect` 49 ms and 13 MB (was 226 ms and 689 MB), with the same output, so a split can be planned on a machine with less RAM than the model. `--plan-layers` also refuses a node size that is not a positive number (`4,x` used to plan `4,0`) and more than 8 nodes.
- Check the command line before anything is loaded: `--image` without `--vision` and `--proj`, `--cors-origin` without `--cors` (with `--server`), `--layers` without `--rpc-worker` (and the reverse, or a malformed `A-B`), `--rpc-bind-all` without `--rpc-worker`, `--draft-model` with `--remote-layers`, and any file a flag names that is missing or unreadable (`--model`, `--tokenizer`, `--image`, `--vision`, `--proj`, `--lora`, `--draft-model`, `--chat-template-file`, `--perplexity`, `--prm`, `--static-dir`) now print the flag and the reason and exit `1` within milliseconds. Before, `pz --image x.png` loaded the whole model, printed a notice, ignored the image, answered as text and exited `0`; an unreadable `--chat-template-file` was only a warning and is now an error.
- Refuse out-of-range numbers and unknown choices the same way everywhere: a value `pz config set` rejects (`--temperature -1`, `--top-p 2`, `--max-tokens 0`, `--threads -1`, `--spec-length 100`) now makes the flag exit `1` with `Error: --temperature: -1 is outside 0..10`, and a chat request with `"temperature": -1` (or `top_p`, `top_k`, `min_p`, the penalties, `max_tokens`, `seed`, ...) is answered `400` naming the field and its range, instead of running or being clamped silently. All three read one table of bounds (the `pz config` schema). A request's `max_tokens` of `0` or below is now a `400`; leave the field out for the server default.
- Accept `1`/`0`, `yes`/`no` and `on`/`off` (any case) for every boolean setting, so `PZ_NO_UPDATE_CHECK=1`, as `--help` documents, no longer prints `ignored: expected true or false`. They are stored as `true`/`false`.
- Send `Vary: Origin` on every answer while a CORS allowlist is active, including refused and Origin-less requests, so a shared cache cannot serve one origin's answer to another.
- End the terminal progress line (`[2/4] Loading weights...`) before the next status or log line, so on a terminal it no longer runs into `Model format: ...` on the same row.
- Make Stop and New chat work in the web UI while a reply is generating. Stop used to do nothing until the first token arrived (during queue wait or prompt prefill), and New chat during a stream looked clickable but did nothing. Stop now aborts the request at once and also cancels the generation on the server as soon as its id is known; New chat cancels the running reply, then clears the conversation.
- Describe `/docs` as what it is: a read-only route reference built from `/openapi.json`, not an interactive explorer (the page header and `docs/WEBUI_GUIDE.md` said "interactive"). On a server started with `--api-key` the page now sends the key the web UI stored, or asks for it once, so the route list loads instead of failing with a 401.
- Stop cutting the context to a fixed window: the automatic context is now the model's own length, limited only by what the KV budget (`--kv-ram-fraction` of free RAM, or of free disk with `--kv-offload`) holds at the chosen `--kv-type`. A model with an 8192-token context on a host with 7 GB free used to be cut to 1024 tokens by a RAM tier table, with a startup line that said `F32` and `Sliding Window I8` together. The line now reads `KV cache: F32, max context: N tokens (<what bounded it>; RAM budget 60% holds M tokens)`, and a `--ctx-size` the budget cannot hold prints a warning with the size that is used instead.
- Keep stdout clean when it is a pipe or a file: a one-shot `pz --prompt ...` (plain or `--json`) now prints only the reply on stdout. The banner, hardware box, model summary, KV-cache line and other status lines go to stderr, and the blank lines around the reply are dropped, so `2>/dev/null` output parses and two runs with one `--seed` compare equal. On a terminal and under `--server` the output is unchanged.
- Answer a chat request that turns on an OpenAI feature this server does not implement (`tools`, `functions`, a forcing `tool_choice`, `n` above 1, `logprobs`, `top_logprobs`, `audio`, a non-text `modalities`) with a 400 `invalid_request_error` naming the parameter, instead of an ordinary reply that silently ignored it. Empty or switched-off values (`tools: []`, `n: 1`, `logprobs: false`, `tool_choice: "none"`) still work.
- Add the OpenAI fields clients require to chat completions: `created` (Unix time) and `model` on the response and on every streamed chunk, and a first streamed chunk with `delta: {"role":"assistant"}`. Strictly typed SDKs rejected the responses without them.
- Answer a request whose own `chat_template` does not render (bad Jinja renders nothing) with a 400 `invalid_request_error`, streaming or not; it used to return 200 with `prompt_tokens: 0` and text generated from an empty prompt.
- Let the web UI and `/docs` load on a server started with `--api-key`: only `/v1/*`, `/metrics` and `/openapi.json` need the bearer token, and the web UI asks for the key once (kept for the tab) when a call answers 401.
- Report the right `error.type` on every error body: 401 `authentication_error` (with `WWW-Authenticate: Bearer`), 403 `permission_error`, 404 `not_found_error`, 429 `rate_limit_error`, other 4xx `invalid_request_error`; they were all `server_error`, which retrying clients treat as transient.
- Answer an unknown `/v1/...` GET with a JSON 404 instead of the web UI page and a 200.
- Refuse `POST /v1/config/defaults` unless the request comes from the server's own origin (or a listed CORS origin) or presents the `--api-key`: a request with no `Origin` header used to write the `pz config` file on a server without a key, and with `--cors-origin "*"` any web page could. Each accepted or refused write is logged at warn level.
- Tokenise Ternary-Bonsai 2.x and other Qwen 3.5 models the way llama.cpp does: their `tokenizer.ggml.pre` value `qwen35` was unknown and fell back to the default splitter, which cut text such as `hello\n\nworld` or `a.b_c-d` into more tokens than the model was trained on (209 against 176 tokens on a 600-byte README excerpt). Perplexity on Ternary-Bonsai-2-2B now matches llama.cpp to 0.3% (22.93 against 22.99 over 4 chunks of 256 tokens; it read 66 before).
- Start every Qwen 3.5 / 3.6 sequence from clean linear-attention state: the convolution history and recurrent state were never cleared at position 0, so a second sequence in the same process (a later `--perplexity` chunk, a reused REPL or server state) inherited the previous one's state.
- Apply a LoRA adapter's feed-forward deltas to the original input on Prism Hadamard-latent models; they read the transformed input before and produced wrong corrections.
- List the `.gguf` models found by `pz config` in name order instead of the filesystem's directory order, so the numbered choices are the same on every machine and after every restart.
- Stop agent-mode commands leaving a defunct process behind when their output filled the capture buffer: the command is now stopped and collected once its output no longer fits, so a long session no longer accumulates entries in the process table.
- Reject a malformed vision encoder file instead of loading it: a zero or negative feed-forward width in the `vision.bin` header was accepted, and sizes large enough to overflow the bounds check could point tensors past the end of the mapped file.
- Fix `+` in chat templates joining two integers as text (`1 + 2` rendered `12`, now `3`, as in Jinja), so templates that add to a loop index or count pick the right message; integer `+ - *` now wrap instead of overflowing, and `LLONG_MIN / -1` is undefined instead of trapping. Strings still join with `+`.
- Fix a streamed reply being cut off when a signal interrupted a socket write: the server-sent-events writer treated an interrupted write as a disconnected client; every response byte now goes through the one write loop that retries on interruption and short writes.

- Stop cutting a chat message that carries an image at 8 KiB: the text part of such a message is now kept whole (a 15,000-character message reached the model as about 8,000 characters before, silently).
- Make `--seed` work with `--draft-model`: speculative decoding seeded its sampler from the clock, so two runs with the same `--seed` gave different text (plain generation already honoured it).
- Refuse a truncated model file with an error (`tensor 'token_embd.weight' is missing from the file (truncated download?)`, exit status 1) instead of crashing with a segmentation fault while loading weights.
- Print one `--verbose` router line per MoE layer: it used to start with a stray unfinished `experts=[` fragment before the real line.
- Exit with status 1 when a run prints an error and does nothing: `--plan-layers` with no node sizes, `--rpc-worker` without a valid `--layers`, `--remote-layers` that cannot be set up (or is combined with `--draft-model`), `--perplexity` on an unreadable file or too few tokens, `--watermark-detect` text that cannot be tokenised, and `--server` when the port cannot be bound. Before, scripts and service managers saw success.
- Stop Qwen3.5/3.6 attention from sharing scratch buffers between concurrent callers: both the full-attention and the Gated-DeltaNet layers kept their buffers in function-local statics, so two requests running a forward pass at the same time could overwrite each other's values. The buffers now belong to each request's run state and are sized by the model, so the fixed width caps are gone too.
- Make `install.sh` work from an offline `file://` mirror when only `wget` is installed (it passed the `file://` URL to wget, which cannot read it).
- Refuse a non-numeric value for a numeric flag (`--rate-limit abc`, `--threads four`, `--temperature hot`, ...) with an error naming the flag; before, `atoi` turned it into 0, which silently switched off the rate limiter, the client timeout or the connection cap. Trailing junk (`64x`) and numbers outside the integer range are refused too.
- Answer `501` to a request body sent with any `Transfer-Encoding` (gzip, deflate, ...), not only `chunked`; before, the server ignored the header and read the body as plain bytes.
- Free the reply body when a client disconnects while the server is sending an error status for a settings, watermark or self-check request (it leaked before), and never send a cut-off header block: extra headers that would not fit are dropped, and error messages are JSON-escaped.
- List `GET /openapi.json` in the OpenAPI document it serves; the route existed but was missing from its own description.
- Stop the Mixture-of-Experts layers (expert kernels, the batched expert path and the router's top-k selection) from sharing scratch memory between threads: two requests running an MoE layer at once could corrupt each other's expert selection and outputs. Each calling thread now has its own scratch.
- Stop the Q4_K, Q5_0, Q5_1 and Q8_0 matrix kernels from sharing one activation buffer between threads: two requests multiplying at the same time could free the buffer under each other. Each thread now has its own, released when the thread exits (before, the shared buffer was also never freed).
- Stop Qwen3-MoE attention from sharing scratch buffers between concurrent callers: two requests running a forward pass at the same time could overwrite each other's Q/K/V values. The buffers now belong to each request's run state and are sized by the model, so the old 16384-wide Q and 8192-wide K/V caps are gone too.
- Answer `400` to a chat request whose `response_format.type` is `json_schema` or anything other than `text` or `json_object`; before, the server returned `200` with free text, so a client relying on schema-conformant output was never told it was not getting it.

- Make nucleus (`top_p`) sampling safe when several requests sample at the same time, and apply it to vocabularies larger than 200,000 tokens (those silently fell back to greedy decoding before).
- Show fenced code blocks in the web UI exactly as written: `**text**` and `` `text` `` inside a ``` block were turned into bold and inline code. Long replies also render faster, because line breaks are now handled in one pass instead of rescanning the whole text for every newline.
- Decode half-precision (fp16) values the same way everywhere: the Q8_0, Q5_0, Q5_1, Q5_K, Q2_0, F16 and LoRA paths and the model loader turned a very small (subnormal) fp16 value into roughly zero, while the Q4_K, Q2_K, Q6_K paths decoded it correctly. All paths now share one exact converter; values that are not subnormal decode exactly as before.
- Make the `--memory-db` vector memory crash-safe and tamper-evident: records and the header now carry CRC-32 checksums (a corrupted file is refused instead of silently returning wrong memories), each store is synced to disk in an order that survives a crash (a half-written record is ignored and overwritten, never misaligns later entries), a second `pz` process opening the same file is refused instead of interleaving writes, an entry count beyond the limit is rejected, and failed opens no longer leak memory or file handles. **Format change:** new files use format v2, which older `pz` versions cannot read. An existing v1 file is still read; the first save into it copies it to `<file>.v1.bak` (never overwriting an earlier backup) and rewrites it as v2. The file is now created with owner-only permissions.
- Make the HTTP server read request sizes strictly: a malformed, negative, overflowing or conflicting `Content-Length` is now answered with `400` (too large with `413`), and a chunked request body is answered with `501` instead of being read as empty. Before, `Content-Length: abc` or a huge number was silently misread.
- Fix HTTP responses (including web UI files and error replies) being cut short when the connection could not take all the bytes in one write; the server now keeps writing until everything is sent or the client has gone.
- Ship `NOTICE` and `LICENSE-LGPL-3.0.txt` in release archives and install them next to `LICENSE` (`share/doc/project-zero`), because the binary statically links an LGPL-3.0-or-later AVX-512 kernel; the README license section now names that exception.
- Fix DeepSeek-V2 (`tokenizer.ggml.pre = deepseek-llm`) and DeepSeek-Coder models being tokenised with the generic splitter, which cut a space off the punctuation after it and fed the model unfamiliar token sequences: DeepSeek-V2-Lite perplexity on a 7.5 KB test text drops from 11.51 to 6.67 (llama.cpp: 6.61), and token IDs now match llama.cpp's.
- Fix the int8 activation quantiser rounding toward zero instead of to nearest: ternary (BitNet) and Q2_0 models on the VNNI, VNNI-256 and ARM dotprod paths lost about 10% perplexity (BitNet 2B-4T on a 7.5 KB test text: 34.39 before, 31.37 after, against 31.32 for float activations; decode speed unchanged at 20.6 vs 19.7 tok/s, 4 threads, within noise). Output stayed fluent, so the loss was easy to miss.
- Fix the official BitNet b1.58 2B-4T GGUF answering nothing (exit 0, empty `content` over the API): its chat template ended the prompt with the end-of-sequence token. `pz` now recognises that template from the model's metadata and uses a built-in corrected one (`/v1/config` `chat_template.source` is `builtin`); `--chat-template-file` still overrides it, so BitNet no longer needs the flag.
- Fix the portable binary (the release download and `install.sh`) decoding BitNet b1.58 2B-4T about 35% slower than a native build on AVX-512 VNNI CPUs: its AVX-512 activation quantiser was a scalar fallback, the pre-quantised VNNI path was missing, and the VNNI kernel never used its faster VBMI bit-unpack. On a 4-vCPU Xeon (AVX-512 VNNI + VBMI) it now decodes at 23.5 tok/s against 25.6 for a native build (16.3 before). Other quantised and F16 paths of the portable binary are still slower than native (SmolLM2-135M F16 about 15%) and are being moved one family at a time.
- Fix `--simd scalar|avx2|avx512f` and the calibration sweep not changing the ternary matmul on builds with AVX-512 VNNI (`make release`, source builds): the matmul always ran the VNNI kernel, so calibration picked a tier from noise and the web UI could report AVX2 while VNNI ran. A forced tier now runs the kernel it names (BitNet 2B decodes at about 7.5 tok/s with `--simd avx2` against about 24.6 by default on a 4-vCPU Xeon).
- Preserve all text parts in chat messages that send content as an array.
- Release the earlier text when a chat message repeats its `content` key (the last key wins); each such request used to leak that text on the server.
- Stop answering `429 "Another generation is already in flight"` to a client that sends its next `/v1/chat/completions` request as soon as it has read the previous answer (most often a streaming client that stops at `data: [DONE]`); the server now frees the generation slot before it writes the end of the response.
- Align the right border of the startup "Hardware Profile" box; rows were padded to different widths.

### Security

- Only show the web UI's release-notes and changelog links when the server gives an `https://` URL; a `javascript:`, `data:` or `http:` value is no longer put into a link.
- Refuse requests whose `Host` header is not `localhost`, `127.0.0.1` or `[::1]` with `403` (except `/health`), which stops DNS-rebinding attacks where a web page's hostname is re-pointed at your local server. Behind a reverse proxy, add the proxy's address with `--cors --cors-origin`.
- Run the agent's shell commands with a minimal environment: only a fixed `PATH`, `TZ`, `LANG` and `LC_*` are passed on, so API keys, tokens and other `PZ_*` / cloud credentials in the server's environment can no longer be read by the commands the model runs.
- Make the agent's file-reading commands (`cat`, `ls`) refuse a path argument when the working directory can no longer be determined (for example because it was deleted), instead of allowing it unchecked.
- Save the settings file (`pz config`, the web UI's save-defaults) safely: it is created private (mode 0600) from the first byte, a pre-planted file or symlink at the temporary name is not followed, and the data is synced to disk before the rename so a crash or power loss leaves the old or the new file, never an empty one. `.env*`, `*.key`, `*.pem` and `config.toml` are now git-ignored, and `config.toml.example` shows the available settings.
- Make `install.sh` download over HTTPS only (curl `--proto =https`, wget `--https-only`, including redirects) with a connection timeout and a 10-minute cap, so a plain-http mirror or a stalled server can no longer feed or hang the installer. A local `file://` mirror still works.
- Reject chat requests whose JSON nests objects or arrays more than 256 levels deep with `400`, instead of scanning an arbitrarily deep body.
- Refuse cross-site POSTs on every API route, not only `/v1/config/defaults`: a POST carrying a browser `Origin` that is neither this server nor an allowed `--cors-origin` now gets `403`. Requests without an `Origin` (curl, SDKs) and the web UI are unaffected; behind a proxy that rewrites `Host`, add the public origin with `--cors --cors-origin`. Before, any web page you visited could trigger chat generations, `/v1/update/check`, cache clears or cancel another request on `127.0.0.1`.

## [0.2.0] - 2026-10-22

### Changed

- Log a connecting client as its network with the last octet masked (`192.168.1.x`) in `--verbose` mode, instead of its full address.
- **Breaking:** Rename the binary to `pz` (was `adaptive_ai_engine`); `pz --version` prints `Project Zero <version>`.
- **Breaking:** Rename release downloads to `project-zero-<version>-x86_64-unknown-linux-gnu.tar.gz`, unpacking into a directory of the same name (was `adaptive_ai_engine-<version>-x86_64-linux.tar.gz`).
- Publish each GitHub release's notes from this changelog instead of an auto-generated commit list.
- Cut startup from 20–70 s to under 1–8 s by caching the DRAM bandwidth probe per host (`--calibrate` or `PZ_BW_REPROBE=1` re-measures), zeroing large buffers lazily and indexing tokenizer lookups.
- Reduce resident memory by releasing the file pages of converted tensors and committing KV cache rows only as far as a generation can reach.
- Quantize the INT8/INT4 classifier (LM head) block-wise instead of with one scale per row.
- Speed up long-context decode with `--kv-type i4` by about 27% with AVX2/AVX-512 int4 KV kernels: SmolLM2-1.7B Q4_K_M, about 2,200-token context, 4 threads: 8.32 → 10.58 tok/s on a 4-vCPU AVX-512 Xeon.
- Speed up mixture-of-experts decode about 1.7–1.8× with a fused expert FFN, 8-bit-activation integer kernels and dynamic expert scheduling: DeepSeek-V2-Lite-Chat Q4_K_S at 4 threads goes from 6.3–7.3 to 11.7–12.6 tok/s (llama.cpp: 9.4–10.5) on a 4-vCPU AVX-512 VNNI Xeon.
- Keep Q4_K/Q6_K output layers and Q5_0/Q5_1/Q8_0 projections in their quantized format instead of widening them, reducing DeepSeek-V2-Lite resident memory from 12.0 to 10.6 GB.

### Deprecated

- Deprecate the `adaptive_ai_engine` name: `make` and the release archive still provide it as a symlink to `pz` that prints a notice; replaced by `pz` and removed in v0.3.0.

### Added

- Echo an `X-Request-ID` header on every API response (the client's own when it is 1 to 64 characters from `A-Z a-z 0-9 . _ : -`, a generated one otherwise) and log it with the status of each request in `--verbose` mode, so a request can be matched to its log line.
- Add Qwen 3.5/3.6 hybrid-attention models (e.g. Ternary-Bonsai-27B) and the Q2_0 quant.
- Add Qwen3-MoE GGUF models.
- Add Mamba-1 state-space models.
- Add every remaining mainline GGUF quant type: Q4_1, Q8_1, Q8_K, BF16 and the IQ1–IQ4 families.
- Add `--perplexity <file>` (with `--ppl-ctx`, `--ppl-chunks`) and `--raw-prompt` for accuracy checks against llama.cpp.
- Add speculative decoding with `--draft-model` and `--spec-length`.
- Add hot-swappable LoRA adapters (`--lora`).
- Add grammar-constrained JSON mode.
- Add a configurable sampler chain (`--top-k`, `--min-p`, `--repeat-penalty`, `--presence-penalty`, `--frequency-penalty`, `--repeat-last-n`) and stop sequences (`--stop`).
- Add toggleable cryptographic watermarking (`--watermark*`, `POST /v1/watermark/detect`).
- Add best-of-N selection and step-level tree search with an optional process reward model (`--mcts*`, `--prm*`, request field `mcts`).
- Add chat-template overrides from a file (`--chat-template-file`) or per request (`chat_template`; disable with `--no-request-template`).
- Add context sizing flags `--ctx-size` and `--kv-ram-fraction`.
- Add int8 and int4 KV cache storage (`--kv-type f32|i8|i4`).
- Add disk-backed KV cache (`--kv-offload <dir>`).
- Add KV prefix reuse across API requests and a multi-entry prompt snapshot cache (`--prompt-cache`, request field `cache_prompt`).
- Add opt-in CORS (`--cors`, `--cors-origin`) and API-key auth (`--api-key`), `/metrics`, OpenAPI docs at `/docs` and request cancellation.
- Add `GET /v1/config`, publishing server defaults, valid ranges and feature flags.
- Add a FIFO generation queue (`--queue-size`, `--queue-timeout`).
- Add parallel serving (`--parallel N`, `--parallel-batch N`): up to N chat requests generate at once, batched into one forward pass per token for dense attention models, with per-slot KV memory taken from a shared budget; `/v1/config`, `/metrics` and Settings → Server defaults show and save it. With 4 concurrent clients aggregate throughput rises from 45 to 101 tok/s (SmolLM2-135M Q8_0) and from 12.7 to 29.8 tok/s (SmolLM2-1.7B Q4_K_M) on a 4-vCPU Xeon at 4 threads.
- Add graceful shutdown on Ctrl+C/SIGTERM in `--server` mode.
- Add distributed pipeline inference over TCP (`--remote-layers`, `--rpc-worker`).
- Add notify-only update checks (`--check-update`, `GET /v1/update`, `--no-update-check`, `--update-*`).
- Add `CHANGELOG.md` to the release archive.
- Add release-notes and changelog links for the running build to `GET /v1/update` (`release_notes_url`, `changelog_url`) and to the web UI under Settings → Updates.
- Add the web chat UI with image upload, settings rendered from `/v1/config` (including the chat-template editor and tree search), a watermark panel, a usage footer and an update banner.
- Add colour, progress, live token statistics, markdown rendering and a startup banner to the CLI.
- Add persistent settings: `pz config` (interactive setup), `pz config list|get|set|add|unset|path`, a config file at `~/.config/project-zero/config.toml` (`PZ_CONFIG` overrides the location) and `PZ_<KEY>` environment variables. Precedence is command-line flag > environment > file > default; `--no-config` ignores the file and environment.
- Add Settings → Server defaults to the web UI: see whether each server value comes from the config file, an environment variable or a command-line flag, and save changed settings (and the web UI title) as server defaults for the next start (`GET /v1/config` `config`, `POST /v1/config/defaults`; disable with `--no-config-write`).
- Add `install.sh`: a one-line, checksum-verified installer for Linux x86-64 that puts `pz` in `~/.local/bin` without root, finds the newest release, offers `pz config`, and uninstalls with `--uninstall`; it ships with each release and is listed in `SHA256SUMS`.
- Add a guided `pz config` setup for non-technical users: each step explains in plain words what it means, shows example choices and their effect, and says how to change it later; it can download a checksum-verified starter model sized to the computer's free memory (list replaceable with `PZ_MODEL_CATALOG`) and open the chat page when done. The installer hands over to it.
- Add faster kernels: K-6 5-trit LUT ternary (AVX-512BW), plain NEON ternary, AVX-512 VNNI Q2_0, llama.cpp-compatible Q4_K x8 repack, fused zero-copy Q6_K and batched speculative-verify kernels.

### Fixed

- Stop Qwen3.5/3.6 attention from sharing scratch buffers between concurrent callers: both the full-attention and the Gated-DeltaNet layers kept their buffers in function-local statics, so two requests running a forward pass at the same time could overwrite each other's values. The buffers now belong to each request's run state and are sized by the model, so the fixed width caps are gone too.
- Make `install.sh` work from an offline `file://` mirror when only `wget` is installed (it passed the `file://` URL to wget, which cannot read it).
- Refuse a non-numeric value for a numeric flag (`--rate-limit abc`, `--threads four`, `--temperature hot`, ...) with an error naming the flag; before, `atoi` turned it into 0, which silently switched off the rate limiter, the client timeout or the connection cap. Trailing junk (`64x`) and numbers outside the integer range are refused too.
- Answer `501` to a request body sent with any `Transfer-Encoding` (gzip, deflate, ...), not only `chunked`; before, the server ignored the header and read the body as plain bytes.
- Free the reply body when a client disconnects while the server is sending an error status for a settings, watermark or self-check request (it leaked before), and never send a cut-off header block: extra headers that would not fit are dropped, and error messages are JSON-escaped.
- List `GET /openapi.json` in the OpenAPI document it serves; the route existed but was missing from its own description.
- Stop the Mixture-of-Experts layers (expert kernels, the batched expert path and the router's top-k selection) from sharing scratch memory between threads: two requests running an MoE layer at once could corrupt each other's expert selection and outputs. Each calling thread now has its own scratch.
- Stop the Q4_K, Q5_0, Q5_1 and Q8_0 matrix kernels from sharing one activation buffer between threads: two requests multiplying at the same time could free the buffer under each other. Each thread now has its own, released when the thread exits (before, the shared buffer was also never freed).
- Stop Qwen3-MoE attention from sharing scratch buffers between concurrent callers: two requests running a forward pass at the same time could overwrite each other's Q/K/V values. The buffers now belong to each request's run state and are sized by the model, so the old 16384-wide Q and 8192-wide K/V caps are gone too.
- Fix chat replies running past the end of the answer when a model ends its turn with a control token its metadata does not declare (e.g. Falcon3-1.58bit's `>>UNUSED_1<<`): in chat mode any control token the chat template never writes now ends the turn, so no `--stop` workaround is needed.
- Fix BitNet I2_S GGUF files (the official BitNet b1.58 2B-4T GGUF, Falcon3-1.58bit) producing incoherent text: weights are now read in bitnet.cpp's interleaved 128-weight layout with the per-tensor scale stored after the packed data.
- Fix `pz config set repeat-last-n -1` being rejected although `--repeat-last-n -1` is valid.
- Fix JSON mode (`--json`, `response_format: json_object`) sometimes starting with a bare string or padding with whitespace at high temperature: output now always starts with `{` or `[` and ends at the matching bracket.
- Fix a nonexistent or unreadable `--model` path being reported only after the first-run hardware calibration, which can take minutes.
- Fix a `SIGILL` crash on CPUs that advertise AVX-512 VBMI in CPUID but cannot execute it.
- Fix the macOS build, broken by a Linux-only call in the disk-backed KV cache (`--kv-offload`).
- Fix oversized buffer requests on macOS and Windows getting the process killed instead of failing with an out-of-memory error.
- Fix AVX-512 VNNI kernels being disabled on every CPU by a startup self-test that expected the wrong result.
- Fix mixture-of-experts routing ignoring the GGUF gating function, weight normalization and weight scale (affected Qwen3-MoE and DeepSeek-V2).
- Fix generation not stopping at a GGUF model's end-of-turn tokens.
- Fix the CLI silently generating nothing when a prompt cannot be tokenized; it now prints an error (the API already returned 400).
- Fix `--lora` being ignored when combined with `--draft-model`.
- Fix the INT8/INT4/BF16 classifier option having no effect on Q2_0-native models.
- Fix wrong output from IQ4_NL weights and mojibake from byte-level BPE detokenizing.
- Fix JSON mode accepting numbers with leading zeros.
- Fix a data race in thread pool shutdown.
- Fix a saved calibration overriding the automatically chosen SIMD tier.
- Fix the DRAM bandwidth probe under-reporting about 3× and hardware ceilings using fixed BitNet-2B sizes for every model.
- Fix release builds silently linking objects compiled for a different build variant.
- Fix a streaming API reply continuing to generate after its client disconnected, holding the generation slot until `max_tokens`.
- Fix stopping the server (Ctrl+C/SIGTERM) while a request was generating: the generation now stops before the model is unloaded instead of running on freed memory.
- Fix `pz config set best-of-max` accepting values up to 1024 that `--best-of-max` then rejects at startup (the limit is 64 in both).

### Security

- Fix prompt injection through chat messages: control tokens such as `<|im_start|>` or `<|eot_id|>` typed or pasted into a message (or returned by a tool) are now read as plain text, so they can no longer end a turn or start a forged system turn; prompts containing unknown `<|...|>` text are no longer rejected.
- Fix path traversal out of `--static-dir` when serving web assets.
- Harden the agent tool sandbox with an argument-level command policy and fix an exit-code race, a symlink escape and `PATH` hijacking.

## [0.1.0] - 2026-06-20

_First release with a prebuilt, portable x86-64 Linux binary (`adaptive_ai_engine-0.1.0-x86_64-linux.tar.gz`)._

### Added

- Echo an `X-Request-ID` header on every API response (the client's own when it is 1 to 64 characters from `A-Z a-z 0-9 . _ : -`, a generated one otherwise) and log it with the status of each request in `--verbose` mode, so a request can be matched to its log line.
- Add BitNet b1.58 ternary inference with packed 2-bit weights and int8 activation quantization.
- Add runtime SIMD dispatch across scalar, AVX2, AVX-512F, AVX-512 VNNI, AVX-VNNI, ARM NEON and dotprod.
- Add GGUF loading (Q8_0, Q4_K, I2_S, embedded tokenizer) with an architecture router.
- Add DeepSeek-V2 mixture-of-experts routing and multi-head latent attention.
- Add KV cache strategies (int8, sliding window) chosen from available RAM.
- Add hidden reasoning, agentic tool execution, local RAG memory and a vision encoder bridge.
- Add an OpenAI-compatible HTTP API, the CLI and the REPL.
- Add conversion tools for HuggingFace BitNet and dense models, tokenizers and one-click model import.

### Fixed

- Stop Qwen3.5/3.6 attention from sharing scratch buffers between concurrent callers: both the full-attention and the Gated-DeltaNet layers kept their buffers in function-local statics, so two requests running a forward pass at the same time could overwrite each other's values. The buffers now belong to each request's run state and are sized by the model, so the fixed width caps are gone too.
- Make `install.sh` work from an offline `file://` mirror when only `wget` is installed (it passed the `file://` URL to wget, which cannot read it).
- Refuse a non-numeric value for a numeric flag (`--rate-limit abc`, `--threads four`, `--temperature hot`, ...) with an error naming the flag; before, `atoi` turned it into 0, which silently switched off the rate limiter, the client timeout or the connection cap. Trailing junk (`64x`) and numbers outside the integer range are refused too.
- Answer `501` to a request body sent with any `Transfer-Encoding` (gzip, deflate, ...), not only `chunked`; before, the server ignored the header and read the body as plain bytes.
- Free the reply body when a client disconnects while the server is sending an error status for a settings, watermark or self-check request (it leaked before), and never send a cut-off header block: extra headers that would not fit are dropped, and error messages are JSON-escaped.
- List `GET /openapi.json` in the OpenAPI document it serves; the route existed but was missing from its own description.
- Stop the Mixture-of-Experts layers (expert kernels, the batched expert path and the router's top-k selection) from sharing scratch memory between threads: two requests running an MoE layer at once could corrupt each other's expert selection and outputs. Each calling thread now has its own scratch.
- Stop the Q4_K, Q5_0, Q5_1 and Q8_0 matrix kernels from sharing one activation buffer between threads: two requests multiplying at the same time could free the buffer under each other. Each thread now has its own, released when the thread exits (before, the shared buffer was also never freed).
- Stop Qwen3-MoE attention from sharing scratch buffers between concurrent callers: two requests running a forward pass at the same time could overwrite each other's Q/K/V values. The buffers now belong to each request's run state and are sized by the model, so the old 16384-wide Q and 8192-wide K/V caps are gone too.
- Fix a stack overflow in top-k sampling and a buffer overflow in the thought filter.
- Fix file-handle and descriptor leaks in model and tokenizer loading.
- Fix a NULL dereference in token decoding.
- Fix wrong value-cache indexing in attention.
- Fix the sampling RNG being re-seeded on every call.

[Unreleased]: https://github.com/shifulegend/project-zero/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/shifulegend/project-zero/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/shifulegend/project-zero/releases/tag/v0.1.0
