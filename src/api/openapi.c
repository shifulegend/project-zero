/*
 * Phase 22 — src/api/openapi.c
 * See include/api/openapi.h for responsibility.
 */

#include "api/openapi.h"

#include <stdlib.h>
#include <string.h>

/* One string literal may not exceed 4095 characters (C99 5.2.4.1, -Wpedantic): the document is
 * four literals joined once, on first use. */
static const char OPENAPI_JSON_A[] =
    "{"
    "\"openapi\":\"3.0.0\","
    "\"info\":{\"title\":\"project-zero API\",\"version\":\"1.0.0\","
    "\"description\":\"OpenAI-compatible local inference API.\"},"
    "\"paths\":{"
    "\"/v1/models\":{\"get\":{\"summary\":\"List available models (with context length, layer/dim "
    "metadata and a vision flag)\","
    "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
    "\"/v1/config\":{\"get\":{\"summary\":\"Server generation defaults, valid ranges and feature "
    "flags (drives the web UI)\","
    "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
    "\"/v1/chat/completions\":{\"post\":{\"summary\":\"Create a chat completion\","
    "\"description\":\"Supports streaming (SSE) and non-streaming modes. Optional fields (server "
    "defaults apply when omitted): "
    "temperature, top_p, top_k, min_p, max_tokens, repetition_penalty, presence_penalty, "
    "frequency_penalty, "
    "penalty_last_n, seed, stop (string or array), response_format {type: text, json_object "
    "or json_schema; json_schema.schema (type, properties, required, enum, const, items, "
    "additionalProperties true or false, nested) makes every reply validate against it, any "
    "other keyword is answered 400 naming it; properties are written in schema order}, "
    "watermark {enabled, key, gamma, delta}, cache_prompt (reuse the KV prefix shared with the "
    "previous request; default on), best_of (N candidates, the most likely is returned; scores in "
    "the best_of response object), ignore_eos, mcts (N simulations or {simulations, expand, "
    "max_depth, step_tokens, c, temperature}: step-level tree search, capped by --mcts-max; stats "
    "in the mcts response object), chat_template (Jinja template replacing the model's for this "
    "request, max 64 KiB; GET /v1/config chat_template shows the active one; ignored with "
    "--no-request-template). Responses report usage (incl. prompt_tokens_details.cached_tokens) "
    "and finish_reason (stop|length|cancelled|tool_calls). tools [{type function, function "
    "{name, description, parameters}}] and tool_choice (auto, none, required (a call to one "
    "of the tools), or {type function, function {name}}): a reply that calls a tool has "
    "message.tool_calls and finish_reason tool_calls; assistant tool_calls and role tool messages "
    "are accepted in the "
    "history; required or a named tool_choice forces a call whose arguments validate "
    "against the function's parameters; the reply is buffered while tools are offered; not "
    "combinable with response_format, best_of or mcts. Not implemented, answered 400 when "
    "turned on: "
    "functions, function_call, n above 1, logprobs, top_logprobs, "
    "audio, modalities other than text.\","
    "\"responses\":{\"200\":{\"description\":\"OK\"},\"400\":{\"description\":\"Invalid request\"},"
    "\"401\":{\"description\":\"Unauthorized\"},\"429\":{\"description\":\"Another generation is "
    "in flight\"}}}},"
    "\"/v1/chat/completions/cancel\":{\"post\":{\"summary\":\"Cancel an in-flight generation\","
    "\"responses\":{\"200\":{\"description\":\"OK\"},\"404\":{\"description\":\"No matching "
    "in-flight request\"}}}},"
    "\"/v1/watermark/detect\":{\"post\":{\"summary\":\"Score text for the output watermark\","
    "\"description\":\"Body: {text, key?, gamma?, z_threshold?}. Returns tokens_scored, "
    "green_tokens, z_score, watermarked.\","
    "\"responses\":{\"200\":{\"description\":\"OK\"},\"400\":{\"description\":\"Missing text\"}}}},"
    "\"/v1/selfcheck\":{\"post\":{\"summary\":\"Accuracy probe: perplexity of a built-in passage "
    "under the configured activation numerics and LM head against float activations and a BF16 "
    "head\","
    "\"description\":\"Body (optional): {tolerance?, tokens?}, defaults --quality-tolerance and "
    "--self-check-tokens. Returns verdict (PASS/FAIL/SKIPPED), act_quant, classifier, perplexity "
    "{reference, configured}, delta_pct, tolerance_pct. Takes the engine like a cache reset.\","
    "\"responses\":{\"200\":{\"description\":\"OK\"},\"400\":{\"description\":\"Invalid tolerance "
    "or tokens\"},\"429\":{\"description\":\"A generation is in flight\"}}}},";

static const char OPENAPI_JSON_C[] =
    "\"/v1/completions\":{\"post\":{\"summary\":\"Create a text completion of a raw prompt\","
    "\"description\":\"Body: {prompt, max_tokens?, stream?, ...}. The prompt is fed to the model "
    "as given (BOS + text, no chat template). prompt is a string or an array holding one string. "
    "Takes the sampling and search fields of /v1/chat/completions (temperature, top_p, top_k, "
    "min_p, max_tokens, penalties, seed, stop, cache_prompt, best_of, ignore_eos) and answers "
    "with the text_completion object, or with text_completion chunks and [DONE] when stream is "
    "true. Not implemented, answered 400 when turned on: echo, suffix, logprobs above 0, n above "
    "1, several prompts in one request.\","
    "\"responses\":{\"200\":{\"description\":\"OK\"},\"400\":{\"description\":\"Invalid request\"},"
    "\"401\":{\"description\":\"Unauthorized\"},\"429\":{\"description\":\"Another generation is "
    "in flight\"}}}},"
    "\"/v1/embeddings\":{\"post\":{\"summary\":\"Create embedding vectors\","
    "\"description\":\"Body: {input, model?, encoding_format?}. input is a string or an array "
    "of up to 64 strings, each at most 512 tokens. encoding_format is float (default) or base64 "
    "(little-endian float32). Returns one L2-normalised vector per input (the model's mean-pooled "
    "final hidden state, as --memory-db uses), its length is the model dimension. Not "
    "implemented, answered 400 when set: dimensions, token-id inputs. Answered 501 when the "
    "loaded model has no embedder (MoE, MLA, state-space and Q2_0 models).\","
    "\"responses\":{\"200\":{\"description\":\"OK\"},\"400\":{\"description\":\"Invalid request\"},"
    "\"401\":{\"description\":\"Unauthorized\"},\"429\":{\"description\":\"Another generation is "
    "in flight\"},\"501\":{\"description\":\"The model cannot embed\"}}}},";

/* The model catalogue (catalogue phase 3). */
static const char OPENAPI_JSON_D[] =
    "\"/v1/catalog\":{\"get\":{\"summary\":\"The model catalogue: families, models and files, "
    "each file with its fit against this machine's free RAM and disk\","
    "\"description\":\"Query: family (optional). Returns source (snapshot, cache or override), "
    "catalog_version, generated_at, expires_at, machine {free_ram_bytes, free_disk_bytes} and "
    "families[].models[].variants[], each variant with quant, file, ref, bytes, fit {state "
    "(fits, tight, too large, unknown), need_bytes, free_bytes, disk_ok}, installed and "
    "recommended; a model names its recommended quant.\","
    "\"responses\":{\"200\":{\"description\":\"OK\"},\"404\":{\"description\":\"No such "
    "family\"}}}},"
    "\"/v1/catalog/pull\":{\"post\":{\"summary\":\"Start downloading a model (runs pz pull as a "
    "child process)\","
    "\"description\":\"Body: {model}, a catalogue id with an optional :QUANT or owner/repo with an "
    "optional :quant. Answers 202 {job}; poll GET /v1/catalog/pull?job=. One download runs at a "
    "time (409 names the running job). Needs Content-Type application/json from the server's own "
    "origin or an API key; disabled by --no-config-write. The running model is not swapped: "
    "restart pz with --model to use the file.\","
    "\"responses\":{\"202\":{\"description\":\"Started\"},\"400\":{\"description\":\"Invalid "
    "model name\"},\"403\":{\"description\":\"Refused (cross-site, or downloads turned "
    "off)\"},\"404\":{\"description\":\"No such catalogue model\"},\"409\":{\"description\":\"A "
    "download is already running\"},\"503\":{\"description\":\"Downloads not available\"}}},"
    "\"get\":{\"summary\":\"State of a download\","
    "\"description\":\"Query: job. Returns phase (resolving, downloading, verifying, ready, "
    "failed, cancelled), bytes_done, bytes_total (0 when not known), elapsed_ms, path (when "
    "ready), error and error_code (when failed).\","
    "\"responses\":{\"200\":{\"description\":\"OK\"},\"400\":{\"description\":\"Missing job\"},"
    "\"404\":{\"description\":\"No such download\"}}},"
    "\"delete\":{\"summary\":\"Stop a download; the partial file stays so the next pull "
    "resumes\","
    "\"description\":\"Query: job. Returns the job's state.\","
    "\"responses\":{\"200\":{\"description\":\"OK\"},\"403\":{\"description\":\"Refused\"},"
    "\"404\":{\"description\":\"No such download\"}}}},";

static const char OPENAPI_JSON_B[] =
    "\"/v1/prompt_cache\":{\"get\":{\"summary\":\"Prompt-cache snapshot stats (entries, bytes, "
    "hits, misses, evictions)\","
    "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
    "\"/v1/prompt_cache/clear\":{\"post\":{\"summary\":\"Drop all cached prompt snapshots\","
    "\"responses\":{\"200\":{\"description\":\"OK\"},\"429\":{\"description\":\"A generation is in "
    "flight\"}}}},"
    "\"/v1/config/defaults\":{\"post\":{\"summary\":\"Save one server default to the pz config "
    "file, applied at the next start. Body {key, value} or {key, unset:true}; key is a /v1/config "
    "defaults name (or ui_title). Needs Content-Type application/json; disabled by "
    "--no-config-write\","
    "\"responses\":{\"200\":{\"description\":\"Saved (applies, "
    "overridden_by)\"},\"400\":{\"description\":\"Unknown key or invalid "
    "value\"},\"403\":{\"description\":\"Saving disabled, no config location, or cross-site "
    "request\"}}}},"
    "\"/v1/update\":{\"get\":{\"summary\":\"Update-check state (status, current, latest, url, "
    "release_notes_url, changelog_url, settings); notify only\","
    "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
    "\"/v1/update/check\":{\"post\":{\"summary\":\"Re-check for a newer release now (rate-limited; "
    "disabled by --no-update-check)\","
    "\"responses\":{\"200\":{\"description\":\"Current state; checking=true when a check started "
    "— "
    "poll GET /v1/update\"}}}},"
    "\"/health\":{\"get\":{\"summary\":\"Liveness check\","
    "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
    "\"/metrics\":{\"get\":{\"summary\":\"Prometheus text-exposition metrics\","
    "\"responses\":{\"200\":{\"description\":\"OK\"},\"404\":{\"description\":\"Disabled (no "
    "--metrics)\"}}}},"
    "\"/docs\":{\"get\":{\"summary\":\"This documentation page\","
    "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
    "\"/openapi.json\":{\"get\":{\"summary\":\"This OpenAPI description\","
    "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
    "\"/\":{\"get\":{\"summary\":\"Web chat UI\","
    "\"responses\":{\"200\":{\"description\":\"OK\"}}}}"
    "}"
    "}";

static const char OPENAPI_DOCS_HTML[] =
    "<!doctype html><html><head><meta charset=\"utf-8\">"
    "<title>project-zero API docs</title>"
    "<style>"
    "body{font-family:ui-monospace,Menlo,Consolas,monospace;max-width:760px;margin:2rem "
    "auto;padding:0 1rem;"
    "background:#0b0d12;color:#e6e8ee}"
    "h1{font-size:1.3rem}"
    "code{color:#8fd0ff}"
    ".route{border:1px solid #2a2f3a;border-radius:8px;padding:.75rem 1rem;margin:.6rem 0}"
    ".method{display:inline-block;font-weight:bold;padding:.1rem "
    ".5rem;border-radius:4px;margin-right:.5rem}"
    ".get{background:#173a2e;color:#7ee2a8}.post{background:#2e2417;color:#f0b869}.delete{"
    "background:#3a1717;color:#f08c8c}"
    "</style></head><body>"
    "<h1>project-zero API route reference</h1>"
    "<p>A read-only list of the server's routes, built from "
    "<a href=\"/openapi.json\" style=\"color:#8fd0ff\">/openapi.json</a>. "
    "It cannot send requests: call them with curl or any OpenAI client.</p>"
    "<div id=\"routes\"></div>"
    "<script>"
    /* /openapi.json needs the API key on a server started with --api-key. The web UI keeps the key
     * in sessionStorage (same origin); ask for it once here when it is not there yet. */
    "const K='pz_api_key',el=document.getElementById('routes');"
    "function load(key){"
    "return fetch('/openapi.json',key?{headers:{Authorization:'Bearer '+key}}:undefined);}"
    "(async()=>{"
    "let key=sessionStorage.getItem(K)||'',r=await load(key);"
    "if(r.status===401){"
    "key=(prompt('This server needs an API key (the --api-key value):')||'').trim();"
    "if(key){sessionStorage.setItem(K,key);r=await load(key);}}"
    "if(!r.ok)throw new Error('HTTP '+r.status);"
    "const spec=await r.json();"
    "for(const path in spec.paths){"
    "for(const method in spec.paths[path]){"
    "const op=spec.paths[path][method];"
    "const div=document.createElement('div');div.className='route';"
    "const m=document.createElement('span');m.className='method '+method;"
    "m.textContent=method.toUpperCase();"
    "const c=document.createElement('code');c.textContent=path;"
    "const d=document.createElement('div');d.textContent=op.summary||'';"
    "div.append(m,c,d);el.appendChild(div);"
    "}}"
    "})().catch(e=>{el.textContent='Failed to load /openapi.json ('+e.message+')';});"
    "</script>"
    "</body></html>";

char *openapi_json(void) {
    const char *const parts[] = {OPENAPI_JSON_A, OPENAPI_JSON_C, OPENAPI_JSON_D, OPENAPI_JSON_B};
    char *json                = (char *)malloc(sizeof(OPENAPI_JSON_A) + sizeof(OPENAPI_JSON_C) +
                                               sizeof(OPENAPI_JSON_D) + sizeof(OPENAPI_JSON_B));
    if (!json) return NULL;
    size_t at = 0;
    for (size_t i = 0; i < sizeof(parts) / sizeof(parts[0]); i++) {
        size_t n = strlen(parts[i]);
        memcpy(json + at, parts[i], n);
        at += n;
    }
    json[at] = '\0';
    return json;
}
const char *openapi_docs_html(void) {
    return OPENAPI_DOCS_HTML;
}
