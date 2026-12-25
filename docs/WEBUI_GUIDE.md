# Web UI & CLI Usage Guide

A practical how-to for the UI/UX surfaces added in Phase 22 (web chat UI, HTTP API hardening,
CLI/REPL polish). For the design rationale and screenshots, see the
[README](../README.md); for the design-QA writeup, see
[`docs/design/review-2026-07-15.md`](design/review-2026-07-15.md).

## Web chat UI

### Starting it

```bash
./pz --model models/smollm2.gguf --server --port 8080
# open http://127.0.0.1:8080/ in a browser
./pz --server --port 8080     # without a model: pick one on the page
```

Without `--model` the page says **No model loaded** and Send stays off. Open
**Models**, download a file (or take one you already have) and press **Use**;
the page follows the load and the chat is ready. A server keeps the model it
loaded: restart pz to use another one.

`--web-ui <auto|on|off>` controls whether `GET /` serves the chat UI (default `auto`: on
whenever `--server` is set). `--static-dir <path>` serves the UI straight off disk instead of
the binary-embedded bundle — useful while editing `webui/src` (pair with `npm run dev` inside
`webui/` for hot reload, or `make webui-bundle` to regenerate the committed embedded bundle
after a change).

### Using it

- **Composer** — type a message, press **Send** (or Enter) to stream a response.
- **Stop** — replaces Send while a response is generating; click it to cancel
  at any point, including while the request is queued or the prompt is still
  being processed. The request is aborted at once and
  `POST /v1/chat/completions/cancel` frees the server's compute.
- **Models** — the button at the end of the model line (shown when the server
  has the catalogue; it adds the percentage while a download runs) opens a
  panel for finding and downloading models. The first line says how much memory
  is free and whether the processor has AVX2. Search asks the server, so it
  finds what `pz catalog TERM` finds (a family, a model id, or words such as
  `ternary` or `Q4_K_M`); **Downloaded** shows only what you have. Each model is
  one row of two lines: its name, which opens **Details**, and one button whose
  words follow the download: **Download** with the size, **Stop** while it
  runs (the partial file stays), **Resume**, **Retry**, then **Copy run
  command**; on a server started without `--model` the last one is **Use**, then
  **In use**. The second line says the
  size, whether it fits the free memory and any processor note, or how the
  download stands (a progress bar, "Checking the file…").
  Details lists parameters, memory and processor fit, type, licence, test
  status and source, a choice of file when the model has several (picking one
  relabels the button) and the equivalent command to copy. Models that cannot
  be used here (too large for the free memory, or needing AVX2 the processor
  lacks) wait in a **Hidden** group at the end, where **Download anyway** still
  works. Downloads run on the server as a child `pz pull` at the catalogue's
  pinned revision and are checked against its SHA-256; several run at once
  and share the connection. A server that has a model cannot
  switch: run the copied command to use a new file. A model that is not in the
  catalogue downloads on the command line with `pz pull owner/repo`. The button
  keeps its place in every state, so keyboard focus never jumps; screen readers
  hear when a download starts, is checked, finishes, fails or is
  stopped. Downloads are off with `--no-config-write` (you can still browse
  and copy commands).
- **Settings** — toggles a panel with every generation knob, applied to the next message you
  send. Defaults, ranges and which sections appear all come from the server (`GET /v1/config`),
  so starting the server with e.g. `--temperature 0.2 --top-k 40 --system-prompt "…"` changes
  what the UI starts from:
  - *Sampling*: temperature, top-p, top-k, min-p, max tokens (capped by the model context or
    `--max-tokens-limit`), best of N (generate N replies and keep the one the model finds most
    likely — N× slower, the reply appears once chosen).
  - *Repetition*: repetition / presence / frequency penalty and the penalty window.
  - *Output*: random or fixed seed (reproducible replies), JSON mode, reuse prompt cache
    (skips re-reading the history already in the KV cache — same output, faster turns; the line
    below it shows how many conversations the server keeps snapshots of, with **Clear**), stop
    sequences.
  - *Watermark*: watermark replies, key (blank = the server's `--watermark-key`), γ and δ.
  - *System prompt*: applied to every conversation (chat-template models).
  - *Tree search*: step-level MCTS (Phase 30). *Simulations* 0 = off; branching, max steps,
    tokens per step, exploration *c* and step temperature. Steps are scored by the server's `--prm`
    judge when one is loaded (named under the sliders), else by the model's own token probability.
    The reply arrives once the search has chosen a path.
  - *Chat template*: the model's Jinja template as the server uses it (source: `gguf`, `file` or `builtin`).
    Edit it and every request carries your copy as `chat_template`; *Restore model template*
    undoes it. The official BitNet b1.58 2B-4T GGUF ships a template that makes the model answer
    nothing; `pz` replaces it with a built-in one (source `builtin`), and you can start from
    `docs/templates/bitnet-b1.58.jinja` or launch with `--chat-template-file` for any other
    template. Read-only when the server runs `--no-request-template`.
  Your changes are remembered in this browser; the badge on **Settings** counts how many differ
  from the server defaults, and **Reset to server defaults** discards them.
  - *Server defaults* (Phase 40.3): which server values are not at their built-in default and
    where each comes from — the `pz config` file, a `PZ_*` environment variable or a command-line
    flag. **Save N as server defaults** writes the settings you changed here to the server's config
    file (the same file `pz config set` writes), and **Save title** sets the web UI title and
    wordmark. Saved values apply when the server restarts; a flag or environment variable given at
    startup still wins, and the message says so. The server can turn this off with
    `--no-config-write` (or `pz config set no-config-write true`).
- **New chat** — clears the conversation (the full history is otherwise sent with every turn,
  so the model remembers earlier messages). Clicked while a reply is streaming,
  it cancels that reply first.
- **Watermark** — paste text to check whether it carries this server's watermark (z-score
  against the threshold; uses `POST /v1/watermark/detect`).
- **Reply footer** — reply and prompt token counts, e.g. "7 reply tokens · 37 prompt tokens"
  (with how many prompt tokens came from the prompt cache) and why the reply ended (complete, hit
  max tokens, stopped). The prompt count covers everything the model read before replying: the
  whole conversation rendered through the chat template, which can add a system message and turn
  markers, so a short question still counts dozens of tokens.
- **Theme toggle** (top bar) — cycles dark → light → auto (follows OS preference).
- **Image upload** (paperclip icon, composer) — only rendered when the server reports vision
  is configured; attach an image, then send a message referencing it. Requires starting the
  server with both `--vision <path>` and `--proj <path>`.
- **Model info panel** — shows the loaded model file, layer count, width and context size, plus
  vision/MoE tags (from `GET /v1/config`'s `model` object, same data as `GET /v1/models`).
- **Branding** — the top-bar name comes from `--ui-title` (default `project-zero`). It is shown
  as the block wordmark from the terminal banner (`PROJECT ZERO` in `#` glyphs, accent green on a
  transparent background, no `>_` prefix) in the top bar and, large, on the empty chat screen. The
  server renders it from the title with the same font as the CLI (`GET /v1/config` →
  `ui.logo_ascii`); `--ui-logo text`, or a title with letters the font doesn't have, shows the
  plain name instead. Assets: `docs/design/brand/`.

### Enabling image upload

```bash
./pz --model models/<vision-model>.gguf \
    --vision models/vision.bin --proj models/projector.bin \
    --server --port 8080
```

`vision.bin` and `projector.bin` are the vision encoder and projector weights
extracted from a multimodal Hugging Face model with
`python3 tools/extract_multimodal.py --repo <repo> --out models/`.

A standard `mmproj-*.gguf` (SigLIP/CLIP tower with the Idefics3 projector,
e.g. SmolVLM from `ggml-org/SmolVLM-256M-Instruct-GGUF`) needs no
extraction: pass it to both flags, `--vision models/mmproj.gguf --proj
models/mmproj.gguf`.

The image goes where the model's chat template puts it: the prompt is cut at the
template's own image marker (SmolVLM: `<image>`; a template without one gets the
image at the start of the message), the 64 image embeddings are inserted there
and the text after it follows, so the model reads `[text before][image][text
after]`. The same holds for `--image x.png --prompt "What is this?"` on the
command line (no `--raw-prompt` needed) and for `image_url` parts sent to
`/v1/chat/completions`, streaming or not. Only the newest image of a
conversation is used: an earlier message's image is replaced by a short note
("An earlier image in this conversation is no longer available."), so a later
text question neither re-encodes it nor sees stale embeddings. An image that
cannot be decoded is a `400`; image input cannot be combined with tools,
`best_of` or `mcts`. The image encoder takes about 40 s per image on 4 threads.

Without `--vision`/`--proj`, the attach control is hidden entirely (not just disabled) —
the web UI only ever offers controls the running server can actually serve.

## CLI / REPL

### Starting it

```bash
./pz --model models/smollm2.gguf
./pz                            # without a model: /catalog, then /use <number>
```

With no `--prompt`, this drops into the interactive REPL. In a terminal you'll see,
in order: the animated "PROJECT ZERO" ASCII banner (bottom-up reveal + a brief shimmer), the
hardware profile table, then the `> ` prompt.

### What's on screen while generating

- **Markdown/code rendering** — `**bold**`, `` `inline code` ``, and fenced code blocks are
  rendered with ANSI styling as tokens stream in (falls back to plain text if a construct never
  closes, e.g. `max-tokens` cuts a code fence short).
- **Live status line** — a bold-cyan spinner (10-frame braille cycle, advances once per token)
  followed by `[N tok, X.X tok/s]`, pinned to the terminal's last row so it never overwrites the
  response text above it.

### REPL commands

| Command | Effect |
|---|---|
| `/quit`, `/exit` | Exit the REPL |
| `/context` | Tokens the last reply used / the limit (every line is a new conversation) |
| `/think` | Toggle reasoning mode |
| `/agent <prompt>` | Run the agentic tool-use loop |
| `/memory list` | List stored RAG memories (needs `--memory-db`) |
| `/memory search <query>` | Search stored memories |
| `/memory save <text>` | Manually save a memory |
| `/models` | Downloaded models, then the model families you can download |
| `/catalog [term] [--all]` | Downloadable models, numbered: a family, or words that every listed model matches (`ternary`, `moe`); a number from the listing or a model id shows that model's card (`--all` also lists the ones too large or not runnable on this machine) |
| `/pull <number\|id>` | Download a model from the last `/catalog` (or by id, `id:QUANT`, `owner/repo:quant`); the chat keeps its model and prints the `pz --model ...` command to use the new one |
| `/use <number\|id>` | Only before a model is loaded: load one (downloading it first if needed); also takes `owner/repo[:quant]` or a `.gguf` path |
| `/help` | Print this list |

A line starting with `/` is always a command: an unknown one prints an error
and is not sent to the model. Start a prompt with `//` to send a leading slash
(`//usr/bin ...` sends `/usr/bin ...`).

### Color and non-interactive use

`--color <auto|always|never>` controls ANSI output (default `auto`: on when stdout is a TTY and
`NO_COLOR` is unset). The banner and spinner are TTY-gated independently of color — piping
output (`... | less`, `... > out.txt`) or passing `--prompt` (one-shot/scripted mode) suppresses
the banner entirely and keeps the live-stats line off stderr's normal buffering path; only the
final `generate_with_callback` summary line remains, matching plain scripted output elsewhere in
the CLI.

When stdout is not a terminal (a pipe or a file) and the run is not
`--server`, stdout carries only the program's own output: the reply, `--json`,
a `--perplexity` or `--self-check` result. The banner, hardware box, model
summary, KV-cache line and other status lines go to stderr, and the blank lines
around a one-shot reply are left out, so `pz --prompt "..." --json 2>/dev/null`
parses as JSON. On a terminal nothing changes.

## HTTP API reference (for scripting / integration)

| Route | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible chat completion (streaming via SSE, or full JSON) |
| `POST /v1/chat/completions/cancel` | Cancel the in-flight generation |
| `POST /v1/completions` | OpenAI text completion of a raw `prompt` (no chat template; streaming via SSE, or full JSON); same sampling fields, API key, CORS and error handling as chat. `echo`, `suffix`, `logprobs` > 0, `n` > 1 and several prompts answer 400 |
| `POST /v1/embeddings` | `{input: string \| string[≤64], encoding_format?: "float" \| "base64"}` → one unit-length vector per input (≤ 512 tokens each; the embedder behind `--memory-db`). `dimensions` and token-id inputs answer 400; MoE, MLA, state-space and Q2_0 models answer 501 |
| `GET /v1/models` | Model metadata (file name, context length, layers, dims, vision/MoE flags) |
| `GET /v1/config` | Server generation defaults, valid ranges, feature flags, UI title; `config` = where each default comes from (`sources`: default/file/env/cli), the config file `path` and whether the UI may save (`writable`) |
| `POST /v1/config/defaults` | `{key, value}` or `{key, unset: true}` → save one default (a `/v1/config` defaults name, or `ui_title`) to the `pz config` file for the next start. Needs `Content-Type: application/json` and either an `Origin` equal to the server's own (or a listed CORS origin) or the `--api-key` bearer token; refused while `--cors-origin "*"` is set without a key; off with `--no-config-write` |
| `GET /v1/catalog[?family=<id>]` | The model catalogue: `source` (`snapshot`, `cache` or `override`), `generated_at`, `machine` (free RAM and disk), and `families[].models[].variants[]` with `quant`, `file`, `ref` (`owner/repo:QUANT`), `bytes`, `fit` (`state` fits / tight / too large / unknown, `need_bytes`, `free_bytes`, `disk_ok`), `installed` and `recommended` |
| `POST /v1/catalog/pull` | `{"model": "<id>[:QUANT]" or "<owner>/<repo>[:quant]"}` → `202 {"job": "<id>"}`; runs `pz pull` as a child process. A file that is already downloading answers `200` with its job; `507` when the disk cannot hold it; `400` for a name that is not valid, `404` for an unknown id. Same guard as `POST /v1/config/defaults` (JSON content type and own origin, or the API key); off with `--no-config-write` |
| `GET /v1/catalog/pull?job=<id>` | `{phase, bytes_done, bytes_total, elapsed_ms, path, error, error_code}`; `phase` is `resolving`, `downloading`, `verifying`, `ready`, `failed` or `cancelled`; `bytes_total` is 0 when the size is not known. A finished job is kept for 10 minutes |
| `DELETE /v1/catalog/pull?job=<id>` | Stops the download (and what it started); the partial file stays, so the next pull of that file resumes. Same guard as the POST |
| `POST /v1/models/load` | `{"model": "<id>[:QUANT]"}` on a server started without `--model`: loads a downloaded catalogue model and answers `202 {"state": "loading"}`; `200 {"state": "ready"}` when it is already the loaded one. `409` with `code` `model_already_loaded`, `model_loading` or `not_downloaded`. Until a model is loaded `/v1/config` has `"model": null` and `model_state` (`phase` none / loading / ready, `name`, `error`), `/v1/models` is empty, and the generating routes answer `503` `no_model_loaded` or `model_loading` with `Retry-After`. Same guard as `POST /v1/config/defaults`: a script sends `Origin: http://127.0.0.1:<port>` or the API key |
| `GET /v1/prompt_cache`, `POST /v1/prompt_cache/clear` | Prompt-cache snapshot stats / drop all snapshots |
| `POST /v1/watermark/detect` | `{text, key?, gamma?, z_threshold?}` → watermark z-score |
| `GET /health` | Liveness check (JSON) |
| `GET /metrics` | Prometheus text exposition (needs `--metrics`) |
| `GET /docs`, `GET /openapi.json` | Read-only route reference page / OpenAPI 3.0 spec |
| `GET /`, `GET /assets/*` | The web UI (see `--web-ui` above) |

Every response carries an `X-Request-ID` header: the one the client sent (1 to
64 characters from `A-Z a-z 0-9 . _ : -`), or a generated one. `--verbose` logs
it with the status of each request.

Chat completion requests accept, besides `messages`/`stream`/`max_tokens`/`temperature`/`top_p`:
`top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`,
`penalty_last_n`, `seed`, `stop` (string or array), `response_format`
(`{"type":"text"}`, `{"type":"json_object"}`: the reply is one JSON object or
array, starting with `{` or `[` and ending at the matching bracket; or
`{"type":"json_schema","json_schema": {"name":..., "schema":{...}}}`: the reply
always validates against the schema, see below; any other type gets a `400`),
`watermark: {"enabled", "key", "gamma", "delta"}`,
`cache_prompt` (default from
`--prompt-cache`, on) and `best_of` (default `--best-of`, capped by `--best-of-max`; the response
then includes a `best_of` object with each candidate's score). Omitted fields use the server defaults
(the CLI flags). Responses carry `usage` token counts and `finish_reason`
(`stop` | `length` | `cancelled`); the final streaming chunk includes `usage` too.

**JSON Schema output.** With `response_format.type` `json_schema` the token mask
follows the schema, so every finished reply validates (a reply cut off by
`max_tokens` is a valid prefix). `/v1/completions` takes the same field. The
supported subset: `type` (one name or a list of `string`, `number`, `integer`,
`boolean`, `null`, `object`, `array`), `properties`, `required`, `enum` and
`const` (strings, numbers, booleans, `null`), `items` (one schema),
`additionalProperties` (`true` or `false`) and nesting of these up to 16 levels,
128 sub-schemas, 64 properties per object and 64 enum values. `description`,
`title`, `$schema`, `$id`, `$comment`, `default` and `examples` are read and
ignored, as are `name` and `strict` of the wrapper (the schema is always
enforced). Any other keyword (`pattern`, `minLength`, `minimum`, `anyOf`,
`$ref`, ...) answers `400` with a message naming it, as does an object schema
without `properties` (unless `additionalProperties` is `false`), an array schema
without `items`, a `required` name that is not a property, an enum value or
property name containing `\u0000`, or a request nested deeper than 256
levels. Properties are written in the order the schema lists them (optional ones
may be left out), no property the schema does not list is ever written, and one
space or newline may
stand between tokens; a model that needs more room to write will be cut off by
`max_tokens`.

**Tool calling.** `/v1/chat/completions` takes OpenAI's `tools` (up to 32
`{"type":"function","function":{"name","description","parameters"}}` objects;
a name is 1 to 64 characters of `A-Z a-z 0-9 _ . -`) and `tool_choice`
(`"auto"` by default, `"none"`, `"required"`, or
`{"type":"function","function":{"name":...}}`), streaming or not. A reply
that calls tools has `finish_reason` `"tool_calls"` and
`message.tool_calls`: `[{"id","type":"function","function":{"name",
"arguments"}}]`, where `arguments` is a JSON text and `content` is `null`
unless the model wrote text first. A request may carry the whole history:
assistant turns with `tool_calls` (`arguments` as a JSON text or an object) and
`{"role":"tool","tool_call_id":...,"content":...}` results.

How the model sees the tools: a chat template that mentions `tools` (Qwen 2.5
and 3, Llama 3.1, Mistral, Hermes and others) renders the definitions and the
tool turns itself, from the request's messages and tools as JSON. For any other
template, and for models without one, the server adds a Hermes-style block to
the system message (a `# Tools` section with the definitions inside
`<tools></tools>`, asking for `<tool_call>{"name":..., "arguments":...}
</tool_call>`), writes earlier calls the same way and sends a tool result as a
user turn inside `<tool_response></tool_response>`. `"none"` leaves the tools
out of the prompt.

What counts as a call in the reply: one or more `<tool_call>` blocks (the
closing tag may be missing), or a reply that is a single JSON object with
`name` and `arguments` (or `parameters`). The name must be one of the offered
tools and the arguments a JSON object; anything else stays ordinary text, as
does a reply cut off by `max_tokens`. With `"auto"` nothing is enforced: a
model that does not write a call in one of these forms answers with text.

`"required"` and a named `tool_choice` force the call: the token mask admits
only `{"name": "<function>", "arguments": ...}` with the arguments valid for the
function's `parameters`, using the JSON Schema subset above, so the reply always
parses. A named choice allows that one function; `"required"` allows exactly one
call to any one of the offered tools, and the name the model writes picks which
`parameters` the arguments must match. Arguments the schema does not list
are never written, and a `parameters` object without `properties` takes no
arguments. A keyword outside the subset in `parameters` answers `400` naming it.

While tools are offered the reply is buffered: a streaming request gets its
events when generation has finished (the text as one chunk, or each call as an
`id`/`name` delta followed by an `arguments` delta, then the final chunk with
`usage`). Answered `400`: a `tool_choice` that names a tool that was not
offered or is given without `tools`, tools together with `response_format`,
`best_of` or `mcts` (while `tool_choice` is not `"none"`), and tools on
`/v1/completions`. The legacy `functions` and `function_call` stay unsupported
(`400`).

CORS (`--cors`, `--cors-origin <origin>`, repeatable or `*`) and API-key auth (`--api-key
<key>`, checked via `Authorization: Bearer <key>`) are both **off by default** — enable them
explicitly for anything beyond loopback experimentation. By default one chat completion runs at
a time; `--parallel N` lets up to N run together, batched into one forward pass per token
(`--parallel-batch` sets how many tokens that pass may carry, default 128). Settings → Server
defaults shows how many requests the server answers at once (and why fewer, for models that cannot
batch) and saves both values for the next start. Requests that need the whole engine (an image,
`best_of`, tree search) wait for the others and run alone.
When every slot is busy, waiting requests queue: by default up to 8 wait
their turn (`--queue-size N` changes that, `--queue-timeout S` sets how long
they wait; the web UI shows the queue position). A full queue, or
`--queue-size 0`, answers `429 Too Many Requests` with `Retry-After: 1` and a
stable error `code` (`generation_in_flight`, `queue_full` or `queue_timeout`).
Chat front ends that fire a background request (a chat title, a summary) beside
your next message therefore work without extra flags.
`/metrics` reports `project_zero_generation_slots`, `_slots_busy`,
`queue_waiting` and
`parallel_kv_tokens`. A server started with `--remote-layers` (Phase 28) shows a
`dist N nodes` tag in the header; hover it for each node's layer range. `--kv-offload <dir>` (Phase 31)
shows a `KV on disk` tag.

With a key, the web UI page and `/docs` still load without one. `/v1/*`,
`/metrics` and `/openapi.json` answer 401 (`WWW-Authenticate: Bearer`) until the
key is sent, and the web UI asks for it once per tab. `/docs` is a read-only
route reference, not an API explorer; it reads the key the web UI stored, or
asks for it once, to fetch `/openapi.json`.

Settings → Server defaults also shows the activation numerics of ternary models (`--act-quant`) and
the LM-head format, saves `act_quant` and `quality_tolerance` for the next start, and has a "Run
accuracy self-check" button (`POST /v1/selfcheck`, optional body `{"tolerance", "tokens"}`): it scores
a short built-in passage under the configured settings and under float activations with a BF16 head
and reports the perplexity change. It waits for any running reply and answers `429` while one is in
flight.

**Update notices (Phase 38).** The server checks this project's GitHub Releases in the background
at most once a day and the UI shows `>_ update available vX → vY · release notes · dismiss` when a
newer release exists (dismissed per version). Settings → Updates shows the status, the server's
interval/channel/repo, a **Check now** button and a banner toggle. Nothing is ever downloaded or
installed — verify the release's `SHA256SUMS`. Operators control it with `--no-update-check`,
`--update-interval <h>`, `--update-channel auto|stable|prerelease`, `--update-repo owner/name`,
`--update-api <url>` or `PZ_NO_UPDATE_CHECK=1`; it is always off when `CI` is set.
`pz --check-update` checks once from the shell (exit 3 = update available).
Either way, other routes (static assets, `/metrics`, `/docs`, `/health` are
never blocked by an in-flight
generation).
