---
applyTo: "src/api/**,include/api/**,webui/**,tests/test_api_server.c,tests/test_cors.c,tests/test_auth.c,tests/test_metrics.c,tests/test_cancel.c,tests/test_openapi.c"
---
# Copilot scoped rules: api (HTTP server, src/api/)

<!-- Generated from .claude/rules/api.md by tools/sync_ai_adapters.py; edit that file and re-run the script (CI checks this copy). -->

Adapter for the API-layer decisions in `docs/ai/decision-log.md` (Phase 22) and
`docs/ai/mistakes.md` (2026-07-15 socket-layer bugs; 2026-07-16 shutdown-path bugs).

- Hand-rolled HTTP/1.1 over raw sockets — no external HTTP library. Loopback-only by default.
- CORS (`--cors`/`--cors-origin`) and API-key auth (`--api-key`) are both **off by default** —
  don't change this default; it exists so loopback experimentation stays open.
- Generation admission goes through `ctx->gen_queue`, a FIFO of units (capacity = `--parallel`
  slots, default 1). A plain chat request takes 1 unit and runs in `api/batch_scheduler` (Phase 23
  stage 2b: one thread, per-slot RunState/prefix cache, one batched forward per step); image input,
  best-of, tree search and cache reset take **all** units plus `ApiContext.generation_mutex`, so the
  scheduler is idle while they use `ctx->run_state` (slot 0). No free unit → `429`, or FIFO wait
  with `--queue-size N` (streaming waiters get `: queued N` comments). All other routes (static
  assets, `/metrics`, `/docs`, `/health`, cancel) stay off units and that mutex: they would
  otherwise block behind a long generation and `/health` would stop answering. The scheduler may
  read slot state only while one of its own requests holds a unit.
- A server may start without a model (issue #153, `api/model_slot.h`): phase
  none → loading → ready, one way. Every route in `k_routes`
  (`http_connection.c`) says what it needs: `ROUTE_NEEDS_MODEL` (503 until
  ready), `ROUTE_READS_MODEL` (runs under the slot's lock until ready) or
  `ROUTE_ANY`. A new route that touches `cfg`/`weights`/`tok`/`run_state` or a
  global the loader writes must not be `ROUTE_ANY`. The host loads on the API's
  load thread and writes the context only between
  `api_model_publish_begin`/`_end`.
- The web UI bundle (`src/api/webui_bundle_generated.c`) is **generated and committed** —
  `make webui-bundle` overwrites it, so edit `webui/src` and regenerate instead of hand-editing.
- Image uploads (`image_url` content parts) decode via `src/api/data_url.c` and run through
  `src/multimodal/vision_pipeline.c` (shared with the CLI's `--image`) — requires the server to
  be started with `--vision`/`--proj`; otherwise images are logged and ignored (text-only).
  The prompt is rendered first, cut at the image (`gen_prompt_split_image`:
  the template's own marker, else the start of the message), `[head][image]`
  is prefilled by `vision_pipeline_run_after`, and the tail is generated as a
  `continue_prompt` continuation; only the newest image counts
  (`chat_image_prepare`), older ones become a text note. Image requests take
  the whole engine, reset the prefix cache and are a 400 with tools, best-of
  or mcts.
- A component documented as "untested" is not verified — real socket/HTTP code needs a live
  `curl`/`curl --raw` smoke test, not just the pipe-based logic tests in `tests/test_api_server.c`
  (see the 2026-07-15 mistakes.md entry: four real bugs hid behind that label).
- `signal(SIGPIPE, SIG_IGN)` stays in `api_server_start()`: without it any client disconnect
  mid-write kills the whole process.
- `api_server_stop()` cancels every generation (`cancel_registry_shutdown`), waits for the queue
  to drain and stops the scheduler before returning — `main()` frees the model right after.
- `api_server_stop()` calls `shutdown(ctx->server_fd, SHUT_RDWR)` **before** `close()` — a
  bare `close()` from another thread does not reliably wake a concurrent blocking `accept()` on
  Linux (confirmed by an actual hang, see the 2026-07-16 mistakes.md entry). `--server` mode's
  Ctrl+C/SIGTERM handling in `main.c` (a `sigaction`-installed handler + a `while
  (!g_shutdown_requested) pause();` loop, not a bare `pause()`) is what makes this path reachable
  at all — don't revert to a bare `pause()`, it silently makes all of `api_server_stop()` and
  `main()`'s later cleanup dead code again.
- Chat template: `--chat-template-file` sets the server's; requests may override it with
  `"chat_template"` (≤ 64 KiB, `CHAT_SET_CHAT_TEMPLATE`) unless `--no-request-template`;
  `/v1/config chat_template {source,text,request_override,max_bytes}` feeds the web UI editor.
- Tree search (Phase 30): server `--mcts* --mcts-max --prm*`; request `"mcts"`
  (`CHAT_SET_MCTS`, `request_mcts_resolve`); `ApiContext.prm` is the judge. Runs under
  `generation_mutex` like any generation.
- Generation knobs: `GET /v1/config` publishes server defaults (CLI flags), valid ranges and
  feature flags; the web UI renders every control from it and hardcodes nothing. Requests
  override any subset (`set_mask` → `request_params_resolve()`); absent fields use the server
  default. Chat-template models receive the **full** message history (not just the last user
  turn: the template needs the whole conversation to render correctly). Each chat request resets
  `run_state->current_pos` to 0.
- `POST /v1/completions` is the chat pipeline with `completion=1` (`gen_route`
  in `http_chat.c`): raw `prompt` (`ChatRequest.prompt`,
  `GenerationParams.raw_prompt`, no template/system prompt/prefix), `cmpl-` ids
  and `text_completion` chunks via `SseIdent.completion`; it keeps the chat
  queue admission (`http_admit_units`). `POST /v1/embeddings` runs
  `rag/embedder.h` under all units + `generation_mutex` (own RunState, chat KV
  untouched, `ApiContext.embed` created on first use, freed in
  `api_server_stop`); `embedder_supported()` false -> 501. Both routes are
  exempt from `--rate-limit` like chat (`route_uses_engine_queue`). A new
  engine-running route takes units via `http_admit_units` and joins that
  exemption.
- `POST /v1/watermark/detect` and the discovery routes do without `generation_mutex`
  (tokenizer encode is read-only, so they stay responsive during generation).
- Phase 21.5 prefix cache (`ApiContext.prefix_cache`, `--prompt-cache`, `cache_prompt`): any new
  code path that writes the RunState's KV outside `generate_ex()` resets the cache first
  (`prefix_cache_reset()`); otherwise the next request reuses stale K/V.
- Phase 38 update notices: `GET /v1/update` / `POST /v1/update/check` read the update service
  (`update/update_check.h`) without `generation_mutex` (they only read cached state). Notify-only —
  never add code that downloads or replaces the binary without signed release metadata
  (decision-log 2026-10-18).
- Brand wordmark: `/v1/config ui.logo_ascii` is rendered server-side from `--ui-title` by
  `brand/block_font.c` (same font as the CLI banner), so the web UI takes the logo from
  `/v1/config` rather than a copy in `webui/src` (one source; `--ui-title` changes both).
- Phase 40.3 settings provenance: `/v1/config config.sources` (default/file/env/cli, recorded by
  `pz_config_prepare_argv`) and `POST /v1/config/defaults` (`api/config_endpoint.c`) writing the
  `pz config` file for the next start. State-changing routes on a key-less server must pass
  `api_config_write_allowed()` (JSON content type + same-origin/CORS-allowed Origin); a new
  saveable default needs a row in `g_map` there **and** a `g_schema` key (DoD #6).
- Tools (`api/chat_tools*.c`): a request that offers tools (`chat_tools_active`)
  is buffered: the token callback accumulates, `chat_tools_send_result` answers
  (calls or text). A named `tool_choice` compiles a `{"name","arguments"}`
  schema into `output.schema`; `json_schema_compile` ignores text after the
  schema, so a generated schema must be tested for what it refuses. Any client
  text that reaches a prompt (message content, call arguments, tool results) is
  neutralised: the template path neutralises the whole messages/tools JSON, the
  text layout goes through the usual per-message neutralisation
  (`chat_neutralize_messages`, `http_chat.c`). A new combination that cannot
  work with tools is a 400 in `chat_tools_finalize`, not a silent drop.
- Model catalogue routes (2026-12-25, `api/catalog_endpoint.c`,
  `catalog_jobs.c`): `GET /v1/catalog`, `POST|GET|DELETE /v1/catalog/pull`. A
  download is a child `pz pull <ref>` (`tn_proc`, own process group so Cancel
  also ends curl); jobs advance only when a request reads them (no worker
  thread); every download runs at once, and one for a file already downloading
  joins it. The host (cli) fills `ApiContext.catalog` (models
  dir, exe path, installed check) because `api` cannot include `cli`; the JSON
  helpers live in `json/` below `api`/`catalog`. Writes need
  `api_config_write_allowed` and `allow_config_write` (`--no-config-write`).
  Identifiers go through `catalog_names` checks before they become an argument
  or a path; never a shell. Sockets are close-on-exec (`tn_socket`), or a child
  keeps the listener and connections open.
