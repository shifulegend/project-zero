# Mistake Log — project-zero

> Canonical, append-at-top (newest first). Read this at the start of every session.
> Add an entry **immediately** when a mistake, false assumption, regression, or avoidable
> rework is found. Propagate durable lessons into `engineering-rules.md` and the tool adapters.
> Last updated: 2026-12-25.

### 2026-12-26 — Two test files compiled with warnings that nobody read
- Summary: `tests/test_pretok_ds_letter_golden.c` built a `Cpts` without its last field
  (`-Wmissing-field-initializers`), and `tests/test_model_pull.c` formatted 299-400 byte paths
  into a 256 byte buffer (`-Wformat-truncation`). Neither broke a test; both showed in every
  `make test` log.
- Root cause: the `Cpts` struct gained `marks_as_letters` and the test was not updated; the
  buffer was sized for short temporary paths.
- Affected files/modules: the two test files above.
- Detection: counting `warning:` lines in the `make test` logs after a refactor.
- Correction: explicit `0` initializer; `text[512]`. Both logs are warning-free for these files.
- Prevention rule: after adding a field to a shared struct, grep the tests for brace
  initializers of it; read the warning count of a `make test` log, not only its exit status.

### 2026-12-25 — `setup_engines.py --dry-run` crashed for a patched engine variant
- Summary: `_apply_patches` ran `patch --dry-run` inside the variant's source directory before
  checking `dry`; a dry run of `bitnetcpp-fix` into an empty engine directory raised
  `FileNotFoundError` because the directory is only created by a real run.
- Root cause: the `not dry` test was the last operand of the condition, so the probe ran first.
- Affected files/modules: `tools/bench/setup_engines.py`.
- Detection: exercising every engine with a dry run while splitting `ensure_engine`.
- Correction: `not dry` is checked first, so no probe runs in a dry run (its result was ignored then
  anyway). All four engines now dry-run cleanly.
- Prevention rule: order guards so the cheap "is this a dry run" test precedes any command.

### 2026-12-25 — A status report missed an open PR; sanitizer tests and goldens need care here
- Summary: a read-only check said no catalogue PR existed while PR #151 (all four phases) was open;
  the PR list had been read by ref name only. ASan test binaries abort on this build machine
  because `/etc/ld.so.preload` loads a library first (`ASAN_OPTIONS=verify_asan_link_order=0`);
  clang has no ASan runtime here at all. Three config goldens changed with one new key.
- Correction/prevention: read each open PR's title and branch before saying a feature has none;
  note environment-only failures as such; when a golden moves, prove the old hash still holds with
  the new key removed and say so in its comment.
### 2026-12-25 — Stale test ids; a formatter run on a glob reformatted unrelated files
- Summary: `tests/test_catalog_store.c` still expected the family ids of an older snapshot (`qwen`,
  `ternary`, `deepseek-v2-lite`) and failed on the base branch once the snapshot was regenerated;
  fixed (ids now read `smollm2, qwen3, ternary-bonsai, deepseek-v2, bitnet`). Separately,
  `clang-format -i` on a glob rewrote five unrelated files; reverted with `git checkout`.
- Root cause: the test hard-coded generated data; the formatter command named a glob.
- Correction/prevention: name every file passed to `clang-format -i`; a test of generated data
  should check ids it can derive or that `check_catalog.py` pins. A `make test | tail` pipeline hid a red wizard golden and the tests after it never ran; read the
  exit status of `make test` itself. A fixture dated in the future
  (`expired.json`) is not expired yet: tests that use the real clock generate dated manifests
  (`gen_catalog_sign_fixtures.py --relative`).

### 2026-12-25 — Child processes inherited the server's sockets; a catalogue test and the include layering were red
- Summary: `tn_tcp_socket`/`tn_socket_accept` returned sockets without close-on-exec, so any child the
  server forks (an agent command, now the web UI's `pz pull`) inherited the listener and the open client
  connections: the port stayed bound and a client connection stayed open until the child exited. A
  `tn_proc_kill_wait` killed only the child, so the `curl` that `pz pull` runs kept downloading after
  Cancel. `tests/test_catalog_store.c` asserted family ids (`qwen`, `ternary`, `deepseek-v2-lite`) that the
  generated catalogue does not have, so the suite was red on the base branch; and `catalog` included
  `api/json_*` (the parked `api`<->`catalog` cycle).
- Root cause: nobody had forked from a threaded server before the catalogue; the snapshot test was not
  rerun after the generated catalogue replaced the hand-written one; the JSON helpers sat in the top HTTP layer.
- Affected files/modules: `src/platform/posix/tn_socket.c`, `tn_process.c` (`own_group`),
  `tests/test_catalog_store.c`, `src/json/*` (moved from `src/api/`).
- Detection: designing the download child; the full `make test` run.
- Correction: FD_CLOEXEC on every socket; `tn_proc_spec_t.own_group` + a group kill (tested with a
  grandchild in `tests/test_catalog_endpoint.c`); the test names real families; `json_write`, `json_dom`
  and the scanning primitives moved to a new `json` layer (api/catalog both include it).
- Also found in the same pass: `tests/test_catalog_endpoint.c` used `chmod`/`mkdir` without
  `<sys/stat.h>` (gcc accepted it, clang does not); `tools/gen_catalog_snapshot.py` had seven ruff
  findings. Both fixed. This container has no clang sanitizer runtime, so the clang check was a
  warning-free `make release CC=clang` plus the catalogue tests linked without sanitizers.
- Prevention rule: a process that forks must not leak its sockets (set CLOEXEC where the descriptor is
  made, not in the child); a kill of a child that runs other programs targets its process group; rerun the
  whole suite after merging generated data.
### 2026-12-25 — New module wrote a dependency cycle; a blanket chmod touched 60 tracked files
- Summary: the first cut of `src/catalog/` included `cli/model_ref.h` while `cli/main.c` and `repl.c`
  included the catalogue, a `catalog` <-> `cli` cycle that `tools/check_include_layers.py` refuses
  (its baseline is empty and may only shrink); a `chmod +x tools/*.py` meant for two new scripts also
  changed the mode of every tracked script.
- Root cause: the layering gate was run last, after the files were written; the chmod used a glob.
- Correction: the data layer restates the name checks (`catalog_names.c`, compared with `model_ref` by
  `tests/test_catalog_names.c`) and the CLI/REPL front ends live in `src/cli/`; the modes were
  restored from `git diff --summary` before the first commit.
- Prevention rule: for a new module, decide its layer from `check_include_layers.py --graph` before
  writing code (`cli` is the top, nothing below may include it); never `chmod` with a glob in a
  tracked directory, name the files.
### 2026-12-25 — Python lint was red on the base branch (two classes without docstrings, one unformatted file)
- Summary: `ruff check tools/` failed D101 on `SlugTests` / `LinkTests` in `tools/test_check_md_links.py`, and `ruff format --check` flagged `tools/lora_bin_to_gguf.py`.
- Root cause: both files landed without a local `ruff` run.
- Affected files/modules: `tools/test_check_md_links.py`, `tools/lora_bin_to_gguf.py`.
- Detection: running the whole `tools/` lint while adding `tools/catalog_gen.py`.
- Correction: docstrings added, file formatted (no behaviour change).
- Prevention rule: run `ruff check tools/ && ruff format --check tools/` on the whole directory, not just the files you touched.

### 2026-12-25 — Unknown Jinja filters were passed through silently; vision templates rendered empty
- Summary: the chat-template engine returned the value unchanged for any filter it did not know, so `{{ role | capitalize }}` (SmolVLM/Idefics3) wrote `user:` and the template never failed. Separately, a template that reads `message['content']` as typed parts rendered a plain string message as an empty turn, so text-only chat with SmolVLM sent the model no text at all.
- Root cause: a silent fallback instead of a loud one; nobody had rendered a vision model's template with a text-only conversation.
- Affected files/modules: `src/tokenizer/chat_template_builtins.cpp`, `src/transformer/gen_prompt.c` (`render_conversation`), `src/transformer/gen_parts.c`.
- Detection: rendering the real SmolVLM template while building templated image input.
- Correction: `capitalize` and `title` filters; templates that read parts get parts (`gen_template_wants_parts`). Unknown filters still pass through (changing that would break templates that work today): a test per filter a shipped template uses is the guard.
- Prevention rule: when adding support for a model family, render its real template with a text-only and a multi-turn conversation and read the output before touching the engine.

### 2026-12-25 — Vision MLP projector used SiLU where its comment and the format say GELU
- Summary: `vision_projector.c` `apply_activation()` called `silu()` under a comment "emulates GELU ... since standard gelu isn't in elementwise yet"; a two-layer MLP projector (LLaVA-style) therefore computed `silu(x W1) W2` instead of `gelu(x W1) W2`.
- Root cause: a placeholder written when no GELU existed was never replaced, and no test compared the projector with a reference; the pixel-shuffle path (SmolVLM) has no activation, so the e2e check never hit it.
- Affected files/modules: `src/multimodal/vision_projector.c`.
- Detection: reading the file while adding the mmproj encoder's GELU feed-forward (found, not caught by a test).
- Correction: exact (erf) GELU in the projector; the encoder's own feed-forward uses the tanh form SigLIP uses. Only the MLP-projector mode changes.
- Prevention rule: a comment that says "emulates X" is a defect to fix, not a contract; every activation a format names gets a reference comparison (`tools/mmproj_ref.py` does it for the encoder).

### 2026-12-25 — CMake build lost 13 sources and warned on a shadowed libm name
- What: `CMakeLists.txt` lists sources by hand; `api/chat_tools_*.c`, `chat_response_format.c`,
  `chat_unsupported.c`, `json_dom.c`, `json_schema_compile.c`, `runtime/lora_gguf.c`,
  `sampling/schema_grammar.c` and `tokenizer/chat_template_json.cpp` were never added, so a CMake
  build could not link (found while adding the Windows target). `core/cpu_features.c` named a
  static helper `yn`, which `-D_GNU_SOURCE` (CMake) makes collide with libm's `yn`.
- Fix: the sources are registered, the helper is `yes_no`. A CMake link of `pz` is part of the
  Windows cross check.
- Also: a file I edited (`cli/session_*`) belonged to the open PRs; reverted, and the change is
  recorded as deferred. Check the file list against the forbidden list before the first commit,
  not at the end. And `net_write_all` moved to `send()` first broke every test that writes to a
  pipe; the POSIX body of `tn_socket_write` is `write()` for that reason.
- Rule: a new `.c` file goes in `CMakeLists.txt` the same commit (the Makefile finds files on its
  own, which hides the omission).

### 2026-12-24 — deep request answered "Invalid JSON"; \u0000 in a schema literal truncated it
- What: `chat_request_parse` returned `TN_ERR_JSON_PARSE` for a body nested past 256 levels, so a
  client got "Invalid JSON in request body" for valid JSON; and `json_schema_compile` copied enum
  values and property names through C strings, so `"a\u0000b"` was matched as `"a"`.
- Fix: depth is `TN_ERR_INVALID_ARGS` with the limit in the message; a `\u0000` escape in a literal
  is refused. Tests: `tests/test_response_format_edges.c`.
- Rule: a limit that refuses valid JSON says which limit; text that goes through `char *` cannot
  carry NUL.

### 2026-12-24 — MoE read-ahead hint never applied; a golden listed a directory I was editing
- What: (1) `advise_willneed` in `moe_ffn.c` passed expert tensor pointers straight to
  `madvise(MADV_WILLNEED)`; the kernel needs a page-aligned start and returns EINVAL otherwise,
  and the return value was ignored, so the "P4" expert prefetch was a silent no-op for almost every
  expert (found while moving it behind `tn_prefetch_pages`). (2) The first `test_cmd_exec_golden`
  hashed `ls include/platform`, whose output changed as soon as this work added a header there;
  its `pwd`/`id` lengths depended on the checkout path and uid, so a worktree gave another hash.
- Fix: `tn_prefetch_pages` rounds the start down to a page (the same shape `file_backed_prefetch`
  already had); the golden hashes only host-independent output and uses a fixed file.
- Rule: a hint call whose result is dropped needs a test that it can succeed; a golden must not
  depend on the contents of a directory the change itself edits or on the host's paths and ids.
  Not measured: the speed effect of the now-working hint on MoE models.
### 2026-12-24 — golden hashes that depended on the compiler or on stale objects
- What: (1) two `rnd()` calls in one argument list are unsequenced, so gcc and clang drew them in
  opposite order and recorded different hashes; (2) a NaN in the median input of the calibration
  pick has a compiler-dependent result; (3) GNU `tar` keeps 1-second mtimes, so a mutated file
  copied into the scratch tree was not rebuilt and a mutation "survived"; (4) `moe_weights_free`
  frees expert pointers unless `expert_quant.present` is set, so a loader golden that aliases the
  file crashed in the free.
- Fix: hoist draws into locals, keep NaN out of the pick samples, copy with `tar --format=posix`,
  set `present = true` before the free in the test.
- Rule: a golden draws random inputs in separate statements; check a mutation really rebuilt.
### 2026-12-24 — projector loader trusted header sizes; a golden read call arguments in order
- What: `vision_model_load_projector` computed `llm_dim * (vision_dim * scale_factor^2)` in `int`
  and compared `off + nbytes` unguarded (UBSan, found by a hostile-size case in the new golden);
  the encoder loader had the overflow-checked cursor since an earlier batch, the projector did not.
  Separately the first catalog golden drew `rnd()` values as arguments of one `fprintf`: gcc and
  clang evaluate arguments in opposite orders, so the generated inputs (and hashes) differed.
- Fix: the projector uses `cursor_take` / `tn_size_mul_overflow`; the generator picks into locals.
- Rule: when one loader in a file got a hardening, check its siblings; never draw random numbers
  inside one call's argument list.

### 2026-12-24 — CPUID cache size overflowed, and cpuinfo_cores.c was not in CMake
- What: `probe_cpuid` multiplied ways * parts * line * sets as signed `long long`; a nonsense
  leaf 4 reaches 2^64, which is undefined behaviour (found by the generated-table golden under
  UBSan). Separately `src/threading/cpuinfo_cores.c` (added with the thread pool split) was never
  listed in `CMakeLists.txt`, so a CMake build lacked `tn_cpuinfo_core_count`.
- Fix: `tn_cache_apply_leaf4` saturates at `LLONG_MAX`; the file is listed.
- Rule: a new `.c` file goes into CMakeLists.txt in the same commit as the Makefile picks it up.

### 2026-12-24 — test_pz_config_io_golden passed one argument to a two-%s format
- What: `sh("rm -rf '%s' && mkdir -p '%s'", dir)` read a missing variadic argument; gcc happened to
  survive, clang's AddressSanitizer crashed in strlen. It was hidden because the clang run stopped at
  an earlier failing test.
- Fix: two calls with one %s each. Rule: after fixing a failing test under a compiler, rerun the
  whole suite, since the runner stops at the first failure.

### 2026-12-24 — selfcheck endpoint golden hashed a struct's padding bytes
- What: `test_selfcheck_endpoint_golden` mixed `sizeof(SelfCheckOptions)` raw bytes into its hash; the
  4 padding bytes after `n_tokens` are not initialised by the copy and differ between gcc and clang,
  so the test passed on gcc and failed on clang.
- Fix: hash the two fields, re-recorded from the pre-split function; the same value on both compilers.
- Rule: never hash a whole struct's bytes in a golden; hash its fields.

### 2026-12-24 — test_check_md_links.py failed three Python gates on the base branch
- What: a bare `noqa: E402` (suppression gate, count above baseline), missing class docstrings
  (ruff) came in with a merge that never ran the Python gates.
- Fix: the module is imported with `importlib` (no suppression), classes documented.
- Lesson: same as the earlier merge entry: run every `tools/check_*.py` after a merge.
### 2026-12-24 — `git checkout <file>` wiped a finished, uncommitted split
- What: after a killed mutation run left a source file mutated, I restored it with `git checkout`,
  which also discarded the uncommitted batch scheduler split. The harness also reported "survived"
  for runs that aborted or timed out.
- Fix: redid the split and committed at once; the harness restores from a backup copy and counts
  a mutant killed only without the `N/N tests passed` line.
- Rule: commit (or copy) before mutating; never restore with `git checkout` over uncommitted work.

### 2026-12-24 — `api_server_stop` raced the listener thread on `server_fd`
- What: `stop_listener` set `ctx->server_fd = -1` before joining the listener, which reads it once
  at start-up: stopping right after starting was a data race (TSan, found by running the new server
  golden under `test-tsan`).
- Fix: the fd is cleared after the join. The goldens for threaded code join `TSAN_TESTS`.

### 2026-12-24 — `kv_make_room` looped forever on an idle slot that could not release its KV
- What: the victim with the most memory was picked again and again when `run_state_kv_release`
  freed nothing, spinning with the scheduler lock held; `HTTP_INTERNAL_ERROR` (500) was also used
  as a millisecond slack in the connection drain.
- Fix: a failed release ends the search (wait, or start when nothing is running), test
  `test_unreleasable_victim`; the slack is `CONN_DRAIN_SLACK_MS`.

### 2026-12-24 — test_sampling_golden inputs depended on the compiler's multiply-add fusion
- What: `rndf()` built its test inputs as `lo + (hi-lo) * k/100000`; gcc fuses that into one FMA and
  clang does not, so the generated inputs (and the golden hashes) differed between compilers and the
  test failed on clang while passing on gcc. It slipped through because it was recorded on gcc only.
- Fix: inputs are exact multiples of 1/1024 (a fused and an unfused multiply-add give the same
  bits); hashes re-recorded from the pre-split code and checked on gcc and clang for old and new.
- Rule: record a golden on both compilers before trusting it; keep generated float inputs exact.

### 2026-12-24 — e2e_native_load.sh still expected the message #130 replaced
- What: `tests/e2e_native_load.sh` asserted "Invalid model configuration." for a file with a bad magic;
  the loader now says "Invalid model file (not GGUF or native ternary): <path>" (commit 360442f), so
  the script failed on an untouched tree. It is not part of `make test`, so nothing ran it.
- Fix: the check expects the current message.
- Lesson: a script outside `make test` is run when the code it covers changes.

### 2026-12-24 — a new struct field left seven test initialisers short (clang -Wextra)
- What: `SseIdent` gained `completion` with `/v1/completions`; seven positional initialisers in
  `test_api_server.c` and `test_sse_envelope.c` stayed three-field, which clang reports as
  `-Wmissing-field-initializers` (gcc does not).
- Fix: each names the field's value (`0`).
- Lesson: the clang build is part of the bar for a struct that tests initialise positionally.

### 2026-12-24 — a merged test file failed two gates the branch never ran
- What: `tools/test_check_md_links.py` (merged with the hardware-profile fix) had six methods with no
  `-> None` and no docstring, so `check_py_types.py` and `check_docstrings.py` failed on the base
  branch before any change of mine.
- Root cause: the file arrived through a merge whose branch had not run the Python gates.
- Fix: annotated and documented the six methods; both gates are green again.
- Lesson: run every `tools/check_*.py` on a merge result, not just the C gates.
### 2026-12-24 — AVX-512 per-group ternary matmul indexed scales by group only
- What: `ternary_matmul_packed_avx512` read `scales[g]` where the layout is `[row][group]`, so
  every row used row 0's scales (relative error 0.92 against the scalar kernel). Found while
  splitting the kernel and comparing tiers. Latent: production calls always pass `group_size` 0.
- Fix: index `scales[i * n_groups + g]`; `tests/test_packed_group_scales.c` fails on the old kernel.
- Lesson: a tier-vs-scalar test must cover every scale layout, not only the per-matrix one.
### 2026-12-24 — the `tojson` template filter passed its operand through
- What: `{{ x|tojson }}` rendered the operand's text unchanged (an array printed as its elements,
  a string without quotes). Templates that print tool definitions (`{{ tool | tojson }}`) got
  nonsense; found while adding tools.
- Fix: `tojson` writes JSON (Python separators `", "` and `": "`, object keys sorted, as Jinja
  does); `test_template_filter_golden.c` has a new hash, with a note that every render without
  `tojson` hashes as before.
- Also: the first forced-call schema had one `}` too many and `json_schema_compile` ignores text
  after the schema, so the grammar looked fine and allowed `{}`. Found by the tiny-model e2e
  (output `{}`); `test_chat_tools.c` now checks that the compiled call schema refuses `{}`.
- Lesson: a compiler that ignores trailing text hides a malformed generated schema; test what the
  compiled schema refuses, not just that it compiles.

### 2026-12-24 — an e2e check asserted a verdict a random model does not owe
- What: `e2e_selfcheck.sh` required `self-check FAIL` for an int4 head at tolerance 0.0001 on the
  random tiny model. On this CPU the int4 head scored 1.23% better than the reference, which passes
  by design, so the check failed on an untouched tree.
- Fix: it asserts the line's content (act-quant and head named, tolerance echoed), not the verdict.
- Lesson: random weights have no fixed ordering between numerics; check what the line says.

### 2026-12-24 — the startup box printed model figures before any model was read
- What: `tn_hardware_profile_init` seeded Data/token, `model_fits_l3` and the ceiling from
  BitNet-2B constants and the box printed them as "pre-load est." (SmolLM2 Q8_0: 1149 MB, "Model in
  L3: no", 47 tok/s; loaded: 138 MB, 302.6 tok/s). The 2026-07-17 fix only added a corrected line
  after load and left the wrong rows, so two contradicting sets were printed. `model_fits_l3` was
  also never printed after load.
- Fix: no model figures before load; one `[profile]` line after, with the L3 verdict (#128).
- Lesson: a number that cannot be known yet is not printed with an "est." label; print it once
  when it is known.
### 2026-12-24 — make_tiny_native.py documented a --moe flag it never read
- What happened: the usage line said `<out-dir> [--moe]`; the script only reads `argv[1]`, so a test
  that wanted a MoE model got a dense one and its 501 check passed vacuously-red (200 instead).
- Root cause: the docstring was written for a plan, not for the code.
- Fix: the usage line states what the script does; the `embedder_supported()` refusal is a unit test.
- Lesson: a test that needs a fixture variant checks that the variant exists before relying on it.
### 2026-12-24 — Commands that only need a header started the whole engine
- What happened: `--plan-layers` (needs the layer count) and `--watermark-detect` (needs the
  tokenizer) went through hardware tuning, a full weight load with `MAP_POPULATE` and the KV-cache
  allocation, so they could not run on a machine with less RAM than the model.
- Root cause: one linear startup pipeline; each mode was dispatched after the last stage.
- Fix: a stage before the pipeline for commands that declare the lowest stage they need
  (`session_metadata_command`), plus a demand-paged `mapped_file_open_lazy`.
- Also fixed in the same pass: `--plan-layers 4,x` was read with `atof` as `4,0`.
- Prevention: a new header-only command goes through `metadata_command()` in `session_meta.c`; a
  test that must prove "did not load X" measures peak RSS in a child, not the RSS after the unmap.

### 2026-12-24 — Flag dependencies were checked after the model was loaded, and a failure exited 0
- What happened: `pz --model m.gguf --image x.png --prompt hi` (no `--vision`/`--proj`) loaded the
  weights and KV cache, printed a notice from the vision pipeline, answered as text and exited 0.
- Root cause: dependency and file checks lived in the phase that used each flag; there was no stage
  between parsing and loading, and the vision pipeline's error was logged, not returned.
- Fix: `args_preflight()` (see change-trace 2026-12-24); the late checks stay as a backstop.
- Prevention: a new flag that needs another flag or a file adds a row to `k_rules` / `k_inputs`.

### 2026-12-24 — Each entry point kept its own bounds, so the same value was valid on one and not another
- What happened: `pz config set temperature -5` was refused, `--temperature -1` ran, and a chat
  request with `"temperature": 99` was clamped to 5 and answered 200.
- Root cause: the schema's min/max were enforced only by `pz config`; the flag tables used
  `ARG_R_NONE` for most flags and the request parser had no bounds at all (the sampler's sanitizer
  clamped silently).
- Fix: one table (`g_pz_cfg_schema`) is the bound for all three; see change-trace 2026-12-24.
- Prevention: a new numeric knob gets its schema row first; the CLI and request field pick it up by
  name (`ScalarField.key`). `tests/test_validation_shared.c` pins the agreement.
### 2026-12-24 — tokenizer_encode could spin on a special token without an id
- What happened: `tokenizer_encode` took the special-token branch only when the matched id was
  >= 0, otherwise fell into the plain-text run, whose first check stopped at the same special
  and consumed nothing; the outer loop then repeated forever. Found while writing a golden test
  for the split (the old build hung on it).
- Fix: the plain run always consumes one byte. Test: `test_special_without_id_terminates`.
- Rule: a loop that advances through a branch chain needs one branch that always makes progress.

### 2026-12-10 — A mutation check left its mutant in a committed file
- What happened: a mutation loop ran in a background shell while I kept working in the same
  checkout. A later foreground command restored the file from a backup the loop was also
  rewriting, so `json_skip_value` was committed with `--depth == 1` instead of `== 0`.
- How it was caught: `test_chat_request_golden` failed (4 bodies) in the next full run.
- Rule: run mutation loops in the foreground, one at a time, and finish with `git diff` on the
  mutated file before any commit. Never share the working tree with a background job.

### 2026-12-10 — CI-only failures hid behind a local-only gate
- What: the first full CI run on this branch failed nine jobs that `make test` and the local gate
  do not cover: `forensic_audit_suite` freed a stack `TransformerWeights` it never zeroed (double
  free once `mamba_weights_free` ran on the garbage `mamba` pointer), `<string.h>` on a newer glibc
  made clang reject `memchr` under `-std=c99 -Werror`, `test_args_golden` used GNU-ld image
  symbols that Mach-O lacks, the generated web UI bundle depended on `readdir` order, CI had no
  numpy for the mypy ratchet, and shellcheck, clang-format and the coverage floor had drifted.
- Also: the config wizard listed models in `readdir` order, so its golden hash failed on two
  runners; `test_vision_e2e` used an unzeroed `VisionProjector` (signed overflow on gcc 11);
  `test_install.sh` linked dangling `/usr/bin` symlinks twice.
- Fix: zero the struct, `-Wno-c11-extensions`, `dladdr` on macOS, sorted bundle entries, numpy
  pinned in the typing step, shell/format/coverage cleanups.
- Lesson: before calling a branch done, dispatch the CI workflow (`workflow_dispatch`) on it:
  PRs stacked on another branch never trigger `ci.yml`.

### 2026-12-11 — Greedy tokens matching hid a tokenizer and a state bug
- What: after Ternary-Bonsai support, short greedy runs matched llama.cpp,
  but `--perplexity` was 3x worse (66 against 23). Two engine bugs, neither
  Prism-specific: (1) `tokenizer.ggml.pre` = `qwen35` was unknown, fell back
  to the default splitter and produced extra tokens (209 against 176 on a
  600-byte excerpt); (2) the Qwen 3.5 linear-attention conv and recurrent
  state were never cleared at position 0, so every later perplexity chunk
  (and any reused REPL/server RunState) started from the previous sequence.
- Found by: comparing perplexity per chunk count against llama-perplexity
  (1 chunk already differed, so not state), then token counts of small
  strings against `llama-completion --verbose-prompt`.
- Fix: `PRETOK_QWEN35` (qwen2 split, `\p{M}` counts as a letter) with a
  test; `q35_run_state_reset_layer()` called at position 0. Perplexity now
  matches to 0.3%.
- Lesson: a matching 20-token greedy run proves one prompt from a clean
  state. Before calling a model supported, compare perplexity with the
  reference on real text, and compare token counts of the tokenizer first.

### 2026-12-10 — Q2_0 group size "detected" from a size that assumes group-128
- What: while adding group-64 Q2_0 (Ternary-Bonsai 2.x), the first loader probed the packing from
  `GGUFTensor.size_bytes`. The reader computes that from a per-type table that treats every
  type-42 tensor as group-128, so the probe always answered 128, the 2B model "loaded" and
  produced garbage (embedding rows decoded at the wrong stride).
- Found by: comparing the first embedding row with the reference engine's tensor dump (the
  values were 0.0125 there and 2256 here), then decoding the same row independently in Python.
- Fix: the packing comes from the on-disk span (next tensor offset - offset, `q35_tensor_span`),
  matched to the group whose exact size fits with less than the 32-byte alignment padding left
  (`tn_q2_0_group_from_span`). Group-128 files are unchanged.
- Lesson: a probe that cannot fail is not a probe. Check a derived property against an
  independent measurement (real file bytes, reference tensor values) before building on it, and
  compare against the reference engine at the first tensor, not at the final text.
- Also: running two `make` jobs (a background verification loop and an interactive build) in
  one build directory corrupted both; run one verification at a time.

### 2026-12-10 — the vision encoder loader trusted its header
- What: found while splitting `vision_model_load_encoder`: `hidden_dim` was never range-checked
  (zero and negative values loaded), and each tensor bound was `off + count * 4 > size` in
  `size_t`, so a header with huge dimensions could wrap the check and hand out pointers past the
  end of the mapped file.
- Fix: the header check covers every dimension, and tensors are cut with an overflow-checked
  cursor (`cursor_take`); `tests/test_vision_weights_load_golden.c` pins the layout of valid files,
  every truncation point and the rejected headers (the old loader accepted two of them).
- Lesson: size arithmetic on file-supplied dimensions goes through `tn_size_mul_overflow`, and a
  bound is written as `n > size - off`, never `off + n > size`.

### 2026-12-10 — template `+` joined integers as text
- What: found while writing the evaluator dispatch golden: `{{ 1 + 2 }}` rendered `12`. `+` always
  concatenated `to_str()` of both sides (since the evaluator was first split out of
  `chat_template.cpp`), so a template that adds to a loop index or count read the wrong element.
  `+ - *` also used signed arithmetic that overflows on large literals, and `LLONG_MIN / -1` trapped.
- Fix: two integers add (as in Jinja); `+ - *` compute unsigned and wrap; `LLONG_MIN / -1` and
  `% -1` are undefined values. `tests/test_template_eval_golden.c` pins the cases; the binop golden
  was re-recorded after checking that only integer-`+` pairs changed.
- Lesson: a golden recorded from existing behaviour keeps bugs; read the recorded values, not
  just the hash, when a new test shows an odd result.

### 2026-12-10 — auto-retrieve formatted past its buffer
- What: found while refactoring `auto_retrieve_and_inject`: it built the `<memory>` block with
  `off += snprintf(buf + off, SIZE - off, ...)`; `snprintf` returns the untruncated length, so after
  two long entries `off` exceeded the 8 KiB buffer and the closing `snprintf` got a negative size
  (huge `size_t`) and wrote past the allocation.
- Fix: `auto_retrieve_format` clips every piece so the closing tag always fits and never writes
  past `cap`; `tests/test_auto_retrieve_format.c` guards it with a canary.
- Lesson: never accumulate `snprintf` return values as an offset without clamping.

### 2026-12-09 — the cache size parser overflowed on a huge number with a unit
- What: found while refactoring `tn_cache_parse_size`: `9223372036854775807K` multiplied past
  `LLONG_MAX` (signed overflow, undefined behaviour). Only sysfs cache sizes reach it, so it was
  latent.
- Fix: the product is checked first and the parser returns -1 (not a size) when it does not fit.
  `tests/test_cache_parse_size_golden.c` asserts the boundary.

### 2026-11-21 — the agent command runner left a zombie when the output filled the buffer
- What: found while refactoring `execute_command`: when the child's output reached the buffer size the
  parent stopped reading and returned without calling `waitpid`, so every such call left a defunct process
  until the engine exited. The four existing test files never checked it.
- Fix: `stop_and_reap` kills and collects the child at that point; the exit code reported for a truncated
  run is unchanged. `tests/test_cmd_exec_buffer.c` fails without it (a `waitpid(-1, WNOHANG)` after the call
  must find no child) and also pins length, text and exit code for ordinary, failing and truncated runs.
- Lesson: any early `break` out of a read loop must still reap the child; test the process table, not just
  the returned buffer.

### 2026-11-21 — a "clang" check of a test built with the other compiler's library objects
- What: while pinning `tests/test_gguf_config_golden.c` I built the test with `make build/tests/X CC=clang`
  and read a matching hash as proof that clang agreed. That rule does not rebuild the library: it linked the
  objects gcc had just produced, so nothing was compiled by clang. `make test CC=clang` (which switches the
  build variant) then failed: the YaRN attention factor (`1 / (1 + 0.1 * logf(x))`) differs between the
  compilers in its last bit.
- Fix: the test pins that field rounded to four places, and the old code was re-recorded with the library
  rebuilt by each compiler (`rm` the object, then `make CC=... CFLAGS='$(CFLAGS_DEBUG)' ...`).
- Lesson: a golden hash over floating-point results is compiler-sensitive; pin floats rounded unless they are
  bit-exact by construction. A cross-compiler check needs the objects the test links to be rebuilt by that
  compiler, so use `make test CC=<compiler>`, not a direct test target.

### 2026-11-21 — the GGUF reader trusted lengths and counts from the file
- What: found while building a golden test for `gguf_read_header`, whose exact-size buffers and sanitizers flagged it at once: scalar metadata values were read without a bounds check, string lengths were compared as `*p + len > end` (the sum can wrap), a fixed-size array with a huge count looped once per element, and after a rejected count the header kept it, so `gguf_header_free` on the failure path read far past the metadata array: a crafted GGUF with `n_meta = 100000` segfaulted the old `pz` at startup. Model files are downloaded from the internet, so these are untrusted-input bugs, not curiosities.
- Fix: one `have()` check against the remaining size for every read, a single check for fixed-size arrays, `fail_header` and a clamped `gguf_header_free`.
- Lesson: every length, count and offset read from a file is checked as `n <= remaining`, never as `p + n <= end`; a reader needs a truncation-and-mutation test from an exactly sized buffer under ASan, not only tests on well-formed files.

### 2026-11-21 — a golden-hash test's generator depended on the compiler's argument evaluation order
- What: the first version of `tests/test_semver_parse_equiv.c` built each string with `snprintf(..., pick(a), pick(b), ...)`, every argument calling the random generator. C does not specify argument evaluation order, so gcc and clang drew different strings and the hash recorded on gcc failed on clang. The same hazard sat in `tests/test_pz_config_parse_golden.c` (`1 + rnd(3) * (rnd(4) == 0)`, which happens to agree on both compilers).
- Fix: each draw is its own statement; the semver hash was re-recorded from the old implementation and verified on gcc and clang.
- Lesson: in a generator that feeds a recorded hash, never put two calls that advance the random state in one expression or argument list; always run such a test under both compilers before pinning the value.

### 2026-11-21 — `moe_weights_free` crashed or leaked after a partial allocation failure
- What: `moe_weights_alloc` calls `moe_weights_free` when any allocation fails, but the free path skipped a layer entirely when one of its three expert-row arrays (`w1`, `w2`, `w3`) was NULL (leaking the other rows) and indexed `w->moe.w2[l]` even when the `w2` array itself had not been allocated (a NULL dereference). Found while turning the 25 repeated blocks into tables; the new `tests/test_moe_weights_alloc.c` builds those partial states and segfaults on the old code.
- Fix: every array and row is checked and freed on its own.
- Lesson: an error path that calls the destructor needs a test that builds the half-built state; the destructor cannot assume the constructor got past a given point.

### 2026-11-20 — `--verbose` printed the attention-kernel line twice
- What: when `main()` was split into one function per phase, the attention-kernel block (configure + the `Attention: ...` log line) ended up in `session_apply_runtime_options` twice. The second copy re-ran the same configuration, so only the duplicated output was visible; the parity run listed it as an "intended difference" instead of questioning it.
- Fix: one copy; `tests/e2e_verbose_output.sh` (CI) fails if a startup line appears more than once (it fails on the old code with 2 prints).
- Lesson: a parity difference nobody can name a finding for is a regression until proven otherwise; after a mechanical function split, diff the moved blocks for copies.

### 2026-11-20 — `--seed` was ignored by speculative decoding
- What: `speculative_generate_with_callback()` seeded its RNG with `time(NULL)` and had no seed parameter, so with `--draft-model` two runs of `--seed 5 --temperature 1.0` gave different text (plain generation passes `gp->seed`). Found while writing a differential harness for the function: it needed a pinned clock to compare runs, which showed the seed path was missing.
- Fix: a `seed` parameter (negative = clock) wired from the CLI and REPL; `test_speculative_seed_is_reproducible` (same seed twice, a second apart, same text; another seed differs) fails on the old code.
- Lesson: a test that has to pin the clock to be deterministic is pointing at a missing seed.

### 2026-11-20 — A truncated GGUF crashed the loader (segmentation fault)
- What: the GGUF reader leaves `tensor->data` NULL for a tensor that does not fit in the file and only prints a warning; the weight loaders then read through it (SEGV in `gguf_dequant_q8_0` on a 5 MB prefix of SmolLM2, exit 139). Found by running truncated files through the new `load_gguf_model` split under ASan; the pre-series binary crashes the same way. Separately, a failed `weights_from_gguf()` leaked its weight store because only the success path freed it.
- Fix: `weights_from_gguf()` refuses the file up front, naming the first missing tensor, before any loader touches it; `load_gguf_model()` now releases the store on that path. `tests/test_gguf_truncated.c` (all five architectures) and a truncated-file case in `tests/e2e_cli_exit_status.sh` guard it.
- Lesson: a reader that tolerates a bad file by returning a NULL pointer pushes the check to every caller; do it once at the boundary the loaders share.

### 2026-11-20 — CLI modes that failed after loading the model still exited 0
- What: `main()` ended every post-load error path with `goto cleanup_after_run` and returned `exit_code`, which only `--self-check` ever set. `--plan-layers` with no sizes, `--rpc-worker` without `--layers`, `--remote-layers` failures, `--perplexity` errors, `--watermark-detect` tokenisation errors and a `--server` bind failure all printed an error and returned 0, so a script or service manager saw success. Found while splitting `main()` into phases (each error branch had to be named).
- Fix: each of those branches sets `exit_code = 1`; `tests/e2e_cli_exit_status.sh` (CI) fails 5 of 6 cases on the old binary. `--image` with an unreadable image still degrades to text-only and exits 0, which is the documented behaviour.
- Lesson: when a function has many error exits, make "status" part of the one place that returns it and test the exit code, not just the message.

### 2026-11-19 — test_gen_queue read a thread-written int without synchronisation: intermittent TSan failure
- What: `test_full_timeout_abort` read `Waiter.last_pos` in the main thread while the waiter thread wrote it from the queue callback. ThreadSanitizer reported the race in one of three CI runs of a docs-only commit (the other two passed); the test itself still reported all tests passed, only the sanitizer step failed.
- Fix: both sides use `g_order_mu`. Not reproducible on the dev host (0 reports in 150 TSan runs of the old test as well as the new one); the race is the unsynchronised write/read pair the CI report names (`note_pos` / `test_full_timeout_abort`), so the fix is justified by the report, not by a local red-to-green run.
- Lesson: a test's own shared variables need the same synchronisation as the code under test; an intermittent TSan failure is a finding, not a re-run.

### 2026-11-19 — The web UI's quality-tolerance field rounded 2.5 to 3
- What: the new Settings control reused `NumberField`, which rounds to integers; saving 2.5 wrote `quality-tolerance = 3` and 0.5 could not be set. Found by driving the save flow in a browser (the earlier checks only called the API).
- Fix: `AccuracyCheck.svelte` has its own decimal input (step 0.1, clamped 0..100); bundle regenerated; the save flow now writes 2.5.
- Lesson: a UI control for a float setting needs a decimal test in the browser, not only an API call; `NumberField` is integer-only by design.

### 2026-11-18 — DeepSeek-V2 was tokenised with the default pre-tokenizer: perplexity 11.5 against 6.6 in llama.cpp
- What: the DeepSeek-V2-Lite GGUF declares `tokenizer.ggml.pre = deepseek-llm`. `pretok_type_from_name()` had no entry for it and fell back to the default pipeline, so a space before punctuation was split off (a space, an opening parenthesis and a backtick came out as 3 pieces where llama.cpp has 1) and the model received token sequences it was never trained on. Found by the correctness gate (pz 11.5050 vs llama.cpp 6.6130 on the gate text); every layer, the router, the experts, the LM head and attention matched llama.cpp and an f64 oracle to quantisation noise, which is how the cause was narrowed to the input: on the first 400 characters of the text pz produced 102 tokens and llama.cpp 99.
- Fix: `deepseek-llm` and `deepseek-coder` pre-tokenizer pipelines in `src/tokenizer/pretokenize.c` (llama.cpp's regex sequences as split steps); token IDs are now identical to llama.cpp on the 3556-token gate text and on a Unicode/CJK/CRLF/code stress text; perplexity 6.6678 vs 6.6130 (+0.83%).
- Lesson: an unknown `tokenizer.ggml.pre` silently selects the default and nothing warns; a model family must be checked against the reference tokenizer (token IDs on a real text) before its speed or quality is reported. Tracked: `deepseek-v3` and other pre-tokenizer names still map to the default.

### 2026-11-18 — A published sweep used a dirty, non-reproducible pz binary: int4 LM head at 26.5 tok/s, clean builds give 20
- What: the first published sweep timed `./pz` with version `v0.2.0-21-g864eeea-dirty` (a build of uncommitted local state with stale objects). Its BitNet int4 LM-head cell read 26.5 tok/s; clean builds of both 864eeea and the fixed master give 19.5 to 21.2 (the int4 kernel takes float activations, so the quantiser fix is not the cause; the slow int4 head was the per-block reduction fixed in #76, see the entry above). The default path agreed (22.3 on both), which is why nothing looked wrong.
- Fix: every pz cell of the sweep was re-measured with a clean build (tools/bench `RERUN.md` in the folder); the timed bench scripts now refuse a `-dirty` binary unless `--allow-dirty-binary` (gate.json `require_clean_binary`, unit-tested), and mark an allowed one in `meta.json`.
- Lesson: a benchmark number is only as good as the build that produced it; record and enforce build identity, and prefer `make clean` before a published run, because the Makefile's dependency tracking does not cover every flag change (mistakes.md 2026-11-18, forced-rebuild entry).

### 2026-11-18 — The INT8/INT4 classifier kernels reduced once per block: the quantised LM heads ran slower than the BF16 default
- What: `--classifier int8` and `--classifier int4` decoded BitNet 2B-4T at 18.0 and 20.4 tok/s against 21.8 for the default BF16 head, although they read 45-70% less data (4 threads, 2.10 GHz Xeon, clean master build, 4 interleaved rounds). The 2026-10-23 sweep had int4 at 24.7 and the first 2026-11-18 sweep at 26.5, both from `-dirty` builds that cannot be reproduced from any commit; clean builds of #68, #71, #72, #73, #75 and the 2026-10-23 / 2026-10-30 master commits all give about 20, so no committed state ever had the fast kernel.
- Cause: the 2026-07-31 accuracy change (GitHub issue #27, block-wise scales) replaced a row-wide VNNI path by a per-32-element-block FMA path and finished every block with a horizontal reduction (`_mm512_reduce_add_ps`): 80 per 2560-element row, about 10 million per token, each more expensive than the block's arithmetic. The AVX-512 code also sat behind `#if TN_HAS_AVX512` in `parallel_matmul.c`, a baseline file, so the portable binary ran the AVX2 version (docs/ai/mistakes.md, ISA segregation).
- Fix: `include/math/cls_kernels.h`, `src/math/cls_kernels.c` (generic AVX2/scalar) and `src/math/cls_kernels_avx512.c` (own ISA flags in every x86 build) keep the scaled partial sums in registers and reduce once per row; INT4 de-interleaves the activation once per call and folds the +8 bias into one correction per row. `tn_simd_init` binds them through `tn_cls_i8_rows` / `tn_cls_i4_rows`; `parallel_matmul.c` calls the pointers. `tests/test_cls_kernels.c` compares every implementation with a double-precision reference (ragged and odd shapes, row ranges, the BitNet and Mamba head shapes); `check_dist_isa.sh` requires the kernels in the portable binary. Result (same host, interleaved): int8 18.0 -> 25.9 (+44%), int4 20.4 -> 26.5 (+30%), default unchanged; the portable binary matches native.
- Lesson: a published number from a dirty build is not evidence of a fast kernel; reproduce it from a commit or find the cause. A reduction inside an inner loop is a design flaw even when the kernel is "vectorised".

### 2026-11-18 — The int8 activation quantiser truncated instead of rounding: BitNet perplexity 9.7% worse, and nothing could fail
- What: every int8 kernel (VNNI, VNNI-256, ARM dotprod, Q2_0) quantises activations with `quantize_row_to_i8*`, which truncated toward zero (`_mm512_cvttps_epi32`, `_mm256_cvttps_epi32`, `(int8_t)(int)v`) under a comment claiming "same as llama.cpp". llama.cpp, bitnet.cpp (`roundf`) and the BitNet reference round to nearest. Found while root-causing bitnet.cpp's looping output (docs/rca/2026-11-18-ternary-output-correctness.md).
- Evidence: layer 0, BOS token, V projection (640 outputs), relative L2 error against exact float: round-to-nearest int8 0.38%, pz float tier 0.03%, truncating model 3.71%, pz default (VNNI) 3.70%. Perplexity of BitNet 2B on a fixed text: float tier 31.32, correct int8 about 31.4 (bitnet.cpp with its own bug fixed: 31.33), pz default 34.39 (+9.7%). The output stayed fluent, so no one noticed.
- Why nothing failed: (1) three copies of the quantiser (scalar, AVX2, AVX-512; ARM reused the scalar one), each free to choose its rounding; (2) the only specification was a wrong comment; (3) `tests/test_simd_vnni.c` allowed an error of a whole step (`<= scale`), which accepts truncation; (4) all tiers truncated identically, so tier-vs-tier tests agreed; (5) no layer-level or perplexity check against an independent implementation.
- Fix (root cause): one written specification in `include/math/quantize_i8.h` (round to nearest, ties to even, clamp +-127, scale abs_max/127) with the scalar function as the oracle; AVX2/AVX-512 use `cvtps`, a new NEON version uses `vcvtn`, ARM dotprod calls it; `tests/test_quantize_i8_exact.c` requires every tier to equal the oracle bit for bit (ties, tails, outliers, signed zeros) and the error to be at most half a step; the old whole-step bound became half a step; `tools/check_rounding.py` (CI) fails on truncating converts in `src/` and `include/`.
- Lesson: a specification and an oracle beat a comment; a tolerance in a test must be derived from the specification (half a step), not from what the code happens to do; and a quality number (perplexity against a second implementation) belongs next to every speed number (tools/bench gate).

### 2026-11-18 — The release binary decoded BitNet 35% slower than a native build: AVX-512 tiers hidden behind compile-time guards
- What: on the same 4-vCPU Xeon (AVX-512 VNNI + VBMI) a `make dist` binary (what the release tarball and `install.sh` ship) decoded BitNet 2B-4T at 15.9 tok/s against 24.6 for `make release` (-35%), SmolLM2-135M F16 at about 100 against 122 (-15%). Every test was green; nothing compared the two builds.
- Cause, in three layers (measured, not assumed): `make dist` builds most files at the x86-64-v2 / AVX2 baseline and gives only dedicated kernel files their own ISA flags, while `make release` is `-march=native`. (1) Ten "mixed" files (matmul_q4k, q8_0_act, matmul_q2_0, matmul_f16, parallel_matmul, ...) hold AVX-512/VNNI code behind `#if TN_HAS_AVX512*`; in the baseline build those sections do not exist. (2) `quantize_i8.c` then compiled `quantize_row_to_i8_avx512`/`sum_i8_avx512` as scalar fallbacks under the AVX-512 names (0 zmm instructions in the binary) and the pre-quantised ternary path in `parallel_matmul.c` was absent. (3) The decisive one: the VNNI ternary kernel's bit-unpack has a 3-instruction VBMI path (about 2.7x faster than the SSE path) behind a compile-time `TN_HAS_AVX512VBMI`, and the portable build compiled that file with `-mavx512vnni` only, so the released binary always took the SSE path. `TN_STEP_TIMING` showed it: attention, norms and LM head within 0-10% of native, every ternary matmul step 1.7-1.9x slower (Q projection 1.76x, output projection 1.67x, dense FFN 1.89x).
- What did NOT explain it (each measured): raising the portable baseline to x86-64-v3 (15.2 tok/s) or v4 (16.3) against native 22.8, so generic codegen is not the cause; moving the quantiser and pre-quantised path into the build (15.7 against 15.3 before) fixed real defects but not the gap. A first "add -mavx512vbmi" experiment showed no change because the Makefile has no dependency on its own rules and the object was not rebuilt; the instruction counts (`vpmultishiftqb` 0 in both binaries) exposed that. Lesson: after an experiment, confirm the binary changed before reading the result.
- Fix (stage 1, ternary path): the AVX-512 quantiser moved to `quantize_i8_avx512.c` (built with AVX-512 flags in every x86 build); the quantiser, int8 sum and pre-quantised kernel are dispatch pointers bound by `tn_simd_init` only for the AVX-512 VNNI tier, so `parallel_matmul.c` no longer has those guards; the VNNI kernel is compiled twice, `ternary_matmul_packed_vnni.c` and `ternary_matmul_packed_vnni_vbmi.c` (VBMI enabled, names suffixed `_vbmi`), and the dispatcher binds the `_vbmi` pair only when `cpu->avx512vbmi` (execution-verified) is set. `-mavx512vbmi` is not applied to the whole file: the compiler could emit VBMI anywhere and a VNNI CPU without VBMI (Cascade Lake) would take SIGILL. Result on this host (interleaved, 5 rounds, `benchmark_results/portable_vs_native_2026-11-18/`): portable 23.5 tok/s, native 25.6 (92%), previously 16.3 (64%).
- Guards so it cannot return silently: `tools/check_isa_guards.py` (no AVX-512/VNNI code or guards in files built without those flags; a PENDING list of known offenders that may only shrink) and `tools/check_dist_isa.sh ./pz` (the portable binary must contain real zmm / vpdpbusd / vpmultishiftqb code in the tier functions, and VBMI instructions only inside `*_vbmi` functions); both run in the CI portable-build step. `tests/test_vnni_vbmi_parity.c`: the two builds give bit-identical output.
- Still open (the PENDING list): the BF16 LM-head and Q8/Q4 matvec sections of `parallel_matmul.c`, `matmul_f16`, `batched_matmul_f16`, `matmul_q8_0`, `matmul_q5k`, `matmul_q5_0`, `matmul_q4k`, `q8_0_act`, `matmul_q2_0`, `attention`, `temperature`: SmolLM2 F16 is still about 15% behind native and BitNet's LM head about 10%. They are the next stage, one family at a time with a native-vs-portable A/B each.
- Found while writing the benchmark scripts: the `_HAS_AVX512VBMI` detection added for this fix grepped `/proc/cpuinfo` for `avx512_vbmi`, but the kernel spells it `avx512vbmi` (only VNNI/BF16 have the underscore), so it was 0 on a VBMI host. No effect today (native builds use `-march=native`, `make dist` forces it to 1), but a build without `-march=native` would have skipped the `-mavx512vbmi` flag of the `_vbmi` file. Both spellings are matched now; the same slip was in the new host-ISA listing.
- Lessons: runtime dispatch only works if every tier is compiled into every build; a compile-time guard inside a file built at a lower ISA silently deletes a tier, and a scalar fallback under a vector name hides it. Compare the shipped binary with the native build, and inspect the binary, not just the source.

### 2026-11-18 — Calibration chose "avx2" on an AVX-512 VNNI host: every forced tier ran the VNNI kernel
- What: on a 4-vCPU Xeon (AVX-512 VNNI, BF16) first-run calibration cached `best_simd=avx2` (103.9 tok/s against auto 91.3, overlapping ranges 66-113 vs 96-106); scalar scored 96.0. The startup box said "AVX-512 VNNI", the line below said "SIMD: avx2 (calibrated optimal)", and the web UI said "AVX2".
- Cause (proved by measurement, `tests/test_simd_tier_kernel.c`): on a `-march=native` build `parallel_ternary_matmul_packed` / `tn_preq_prepare` quantised the activations to int8 and took the VNNI pre-quantised kernel under a compile-time `#if TN_HAS_AVX512VNNI`, with no look at the runtime tier. Forced `scalar`/`avx2`/`avx512f` produced output bit-identical to the VNNI kernel (difference 0.00e+00) and 6.3e-3 away from the float reference, so `--simd`, `TN_FORCE_BACKEND` and the calibration sweep did not change the ternary matmul at all; the "winner" was noise. Same class as 2026-10-18 ("must not override on noise"), whose margin rule cannot help when every candidate is the same kernel. `make dist` binaries do not have the pre-quantised path (`parallel_matmul.c` is built at the AVX2 baseline), so only native builds were affected.
- Hazard found while fixing: making the tiers real turns a stale noisy cache into a real slowdown (BitNet 2B 7.5 tok/s with the cached `avx2` against 24.6 by default), so the fix, the tuner change and the cache invalidation must ship together.
- Fix: `tn_simd_ternary_preq()` (set by `tn_simd_init` only when it binds the AVX-512 VNNI ternary kernel) gates both quantising entry points; the sweep measures candidates in interleaved rounds (`TN_CALIB_ROUNDS` = 15, rotating start) and `tn_calib_pick_simd` replaces auto only on a one-sided sign test at p <= 0.005 (13 of 15) plus a 5% median margin; an identical-tier noise trial overrides 0 times in 200 (12 of 15 let 3 in 200 through, so it was tightened); high background load keeps auto; the thread count stays at the physical-core count unless another count is clearly faster; cache version 3 to 4 with the compiled-ISA mask in the key. New `--no-calibrate` / `PZ_NO_CALIBRATE=true` / `no-calibrate` config key. With real kernels the sweep now shows what it should: auto 107.5, avx512f 32.5, avx2 16.9, vnni256 15.9, scalar 2.7 tok/s, auto winning every round.
- Lessons: an auto-tuner must measure through the entry point inference uses and must be able to tell its candidates apart (write the test that proves they differ before trusting the sweep); a first A/B that compared a flag with itself (`--simd auto` means "use calibration", not "no override") proved nothing, so check which configuration a run actually used; a decision rule needs a false-positive rate measured on synthetic noise, not only a margin.

### 2026-11-16 — BitNet answered nothing: its GGUF template ends the prompt in EOS, and nothing said so
- What: `pz --model bitnet-b1.58-2B-4T-i2_s.gguf --prompt ...` exited 0 with no output (API: HTTP 200, empty `content`, `finish_reason: "stop"`, 0 completion tokens).
- Cause (proved with `--verbose`): the GGUF template renders `<|begin_of_text|>Human: ...\n\nBITNETAssistant: <|end_of_text|>` (it ignores `add_generation_prompt` and appends `eos_token`). The prompt ended in token 128001; the model's top prediction there was 128000 (BOS, logit 15.1, next best -1.1), and BOS is in the chat stop set (`tokenizer_chat_stops_new`), so the first sampled token ended the turn.
- Why it stayed hidden: the 2026-10-19 entry fixed it only behind `--chat-template-file docs/templates/bitnet-b1.58.jinja`, which (a) the user must know to pass, (b) is not in the release tarball or `install.sh` (installed users have no `docs/`), and (c) nothing diagnosed a template that ends in EOS or a 0-token reply.
- Fix: `src/tokenizer/template_guard.c` matches the template by metadata (architecture `bitnet*` + `BITNETAssistant:` followed by `eos_token`) and substitutes the built-in corrected template (precedence: `--chat-template-file` > built-in > GGUF; a request's own template still wins). Two stderr warnings: a rendered prompt ending in EOS, and a chat generation that ends with 0 tokens (first token id/text and last prompt token). Exit code and HTTP status are unchanged (llama.cpp and Ollama also answer an empty message with a stop reason; clients rely on that). `tests/test_template_guard.c`; the embedded text is checked against the docs file.
- Lesson: a workaround that lives in a repo-only file is not a fix for installed users; a silent success with an empty result needs a diagnostic naming the evidence.

### 2026-11-12 — A fixed `sleep` made the concurrency test fail on a fast CI runner
- Cause: `tests/e2e_api_concurrency.sh` started a 150-token JSON-mode request, slept 0.5 s and expected a second request to get 429. On a fast runner the first request finished before the sleep ended, so the second got 200 (master CI, 2026-11-12, first run after #65 added the script to CI). The product code was unchanged.
- Fix: the first request streams (400 tokens, no JSON mode) and the second is sent only after its first event has arrived; no fixed sleep.
- Lesson: a test that needs two requests to overlap must wait for an observable event, never for a duration.

### 2026-11-11 — A repeated `content` key leaked the earlier message text
- Cause: `parse_messages` assigned `msg->content` for the string and `null` forms without freeing the previous value, so a message with two `content` keys leaked the first (the array form already freed its own). Found while testing PR #60 with a standalone ASan harness; the only two sites in `json_parse.c` with this pattern.
- Fix: free the old text at the start of the `content` branch, so the last key wins in every combination (string, array, null). Regression test `test_json_parse_duplicate_content_key_last_wins` fails on the old parser under LeakSanitizer (`make test`).
- Lesson: a parser that assigns a heap pointer from a key must free the previous value; a repeated key is valid-looking input for a hostile client.
### 2026-11-11 — Generation slot released after the final write: spurious 429 for sequential clients
- What: `handle_chat_completions` (`src/api/http_server.c`) wrote the last SSE event / the JSON body
  and only then freed the request and called `release_generation_slot()`. A client that reads the
  answer and sends its next request at once could reach `gen_queue_acquire_n()` while the slot was
  still held; with the default server (no `--queue-size`) that is `GEN_QUEUE_FULL` → 429 "Another
  generation is already in flight" although nothing was running. Streaming clients that stop at
  `data: [DONE]` (SDK behaviour) hit it most; a slow reader also kept the engine busy.
- Cause: "release last" treated the response write as part of the generation. The engine is
  finished once generation returns (the scheduler marks a job done only after it left its slot,
  `finish_done`), so the remaining work touches request-local data only.
- Fix: release before the last write (streaming: before `sse_write_done_ex`; non-streaming: after
  the body is built, before `send_response_ex`). Also fixed: an OOM while building the final JSON
  sent `200` with an empty body; it now answers `500 OOM`. Regression checks in
  `tests/e2e_api_concurrency.sh` (20 sequential streaming + 30 non-streaming requests, all 200),
  now run in the CI golden-output job. Evidence: `benchmark_results/slot_release_race_2026-11-11/`.
- Lesson: hand a shared resource back as soon as the last use of it ends, not at the end of the
  function; whatever a client can observe (the final byte) must not precede the release it depends on.
  A race test's failure rate depends on the host: measure it before claiming how often it fires.

### 2026-11-11 — Coverage CI broke on a runner toolchain update, not on a code change
- What: `Coverage (TS-5.5)` went red on a docs-only PR (#61) while the same job was green on
  master on 2026-10-30. The runner now has gcc 15 + lcov 2.x, which reports C++ lambdas in
  `src/tokenizer/chat_template.cpp` as "function not hit but line N is" and aborts with an
  `inconsistent` error in `lcov --remove`.
- Fix: the `coverage` target passes `--ignore-errors inconsistent` (lcov 2.x only, detected like
  the existing `unused` case) to every lcov/genhtml call — capture, remove, genhtml and summary
  (the first fix missed `--summary`, which also re-validates the trace file). The counts come from gcov; the
  report is unchanged apart from no longer aborting.
- Lesson: a red check on a change that cannot affect it is a toolchain drift signal — read the
  log before assuming the change broke it, and fix it in its own PR.

### 2026-11-09 — Chat content arrays dropped earlier text
- Cause: each text part replaced the accumulated message text, so only the last part reached the prompt.
- Fix: append text parts in order and test a message with text on both sides of an image and a trailing empty part.

### 2026-10-30 — A detached benchmark chain died with the container
- What: the ik_llama.cpp comparison was queued as a `setsid nohup` chain so it would outlive the
  2-hour background-task limit. Once the last harness-tracked task ended (22:26 UTC), the session
  had no tracked work, the container was reclaimed within minutes, and the chain died 1 minute into
  the ik_llama.cpp build. ~3 hours lost before anyone noticed.
- Fix: run long benchmark steps as harness-tracked background tasks, each within the 2-hour limit,
  chained by the session (not by a detached process). Sweeps stay `--resume`able so a cut-off run
  continues where it stopped.
- Also fixed: `tools/bench_sweep_seq.py` printed `BEST None` for a fully resumed thread count (the
  best was taken only from runs made in that pass); resumed runs now count.

### 2026-10-22 — Benchmark screenshots rendered from log text: no brand banner, not the real session

- The 2026-10-22 SmolLM2-135M head-to-head screenshots (commit 0ee11ae) were drawn from the logs
  by `tools/make_sweep_screenshots.py` — a styled text box, without the Project Zero banner and
  without the real terminal output. The owner flagged the missing logo; the 2026-07-17 entries
  below already established that benchmark screenshots are real terminal sessions captured with
  `tools/screenshots/cli/capture.mjs` (banner visible).
- Correction: re-captured all 8 as real sessions of the same commands (`capture.mjs`); README
  quotes those runs' own numbers next to the best-of-3 table. The parallel-serving benchmark
  (`benchmark_results/parallel_2026-10-22/`) captures every configuration the same way, with
  `tools/bench_parallel.py --show-server` so the server's banner and log are in the session.
- Prevention rule: a benchmark screenshot is a `capture.mjs` capture of the run itself (banner,
  command, output, tok/s); log-rendering scripts are not screenshots.

### 2026-10-22 — The multi-sequence forward (Phase 23 stage 2a) was slower than running rows one by one

- Stage 2a shipped `transformer_forward_multi` with an equivalence test only; nobody timed it. The
  first parallel-serving benchmark gained just 1.25×. A step harness showed one batched row cost
  3× a normal `transformer_forward` (SmolLM2-1.7B Q4_K_M, 4 threads: 169 vs 56 ms):
  - LM head: `tn_matmul_bf16_batch` converted BF16 element by element and malloc'd per task —
    136 ms vs 6.8 ms. Replaced by a fused SIMD kernel (`parallel_matmul_bf16_tokens`, AVX-512/
    AVX2/scalar; each weight slice converted once, FMA'd into one accumulator per token).
  - Q8_0/Q5_0/Q5_1 projections had no batched kernel (per-token fallback reads the matrix N
    times). Added `parallel_matmul_q8a_tokens` (activations quantized once per token, each row
    dotted against every token while in L1; same dot kernels, same per-token results).
  - Attention read phase ran every row×head serially on one thread. Now heads go over the pool
    (`rows_heads_task`, same `--attn-parallel-min-ctx` gate as the single-token path).
  - (A 25× "KV write" cost in the harness was first-touch page faults; sessions reserve KV.)
- Result: batched decode 2.3× (4 rows) / 2.8× (8 rows) faster than sequential on both SmolLM2
  models; the scheduler uses `transformer_forward` when only one row is active.
- Prevention rule: a path added "for speed" ships with a timing check against the path it
  replaces, not only an equivalence test; batched variants are timed at 1 row too.

### 2026-10-22 — Three serving bugs found while building --parallel (all fixed in the same pass)

- Streaming replies ignored write failures: `streaming_token_callback` dropped
  `sse_write_token()`'s error, so a client that disconnected kept the generation slot busy until
  `max_tokens`. Now a failed write stops the generation.
- Shutdown freed the model under a running generation: `api_server_stop()` returned while detached
  handler threads were still generating, and `main()` then freed weights/tokenizer. Now stop marks
  every generation cancelled (sticky `cancel_registry_shutdown`), waits until the generation queue
  is empty, stops the scheduler thread, and handlers granted a slot after stop answer 503.
- `pz config` schema allowed `best-of-max` up to 1024 while `--best-of-max` rejects > 64, so a saved
  value made the server refuse to start (same class as the 2026-10-22 `repeat-last-n` entry). Both
  now use `BEST_OF_N_MAX`; the new `parallel`/`parallel-batch` rows use `PZ_PARALLEL_*` likewise.
- Also caught by TSan before commit: the new scheduler read slot 0's `kv_committed` while idle,
  racing the sequential path that may use slot 0 then; and `cancel_state_init` left the new
  `shutdown` flag uninitialised (ASan passed by luck).
- Prevention rule: a schema range and its flag check share one constant; a background thread that
  shares state with another path may only read it while it provably owns it (here: while one of
  its own requests holds a queue unit).

### 2026-10-22 — Per-generation state stored in the shared Tokenizer (chat stops)

- The chat-mode stop set (2026-10-22) was a `Tokenizer.chat_stop` bitmap set by
  `tokenizer_set_chat_stops()` before each generation. The Tokenizer is shared by every request;
  with the planned parallel API slots, one chat request would rewrite another's stop set (a raw
  completion running beside a chat request would start stopping on chat-only tokens, and vice
  versa). Found while designing Phase 23 stage 2b, before any concurrent caller existed.
- Correction: `tokenizer_chat_stops_new(tok, template)` returns a caller-owned set;
  `tokenizer_is_eog(tok, id, stops)` takes it. Each generation (GenSession, spec_decode, the JSON
  FSM via `FSMState.chat_stops`) owns and frees its own; the Tokenizer is read-only after load.
- Prevention rule: shared model objects (Tokenizer, weights, config) are read-only after load;
  anything that varies per request lives in the request's own state and is passed explicitly.

### 2026-10-22 — CI jobs died in `apt-get update` on a broken runner repository

- Two CI runs in a row (#142, #143) lost one job each before any test ran: `apt-get update`
  failed because the runner image's third-party `packages.microsoft.com` list returned 403 ("no
  longer signed"). Not our code, but it turns PRs red at random.
- Correction: every runner `apt-get update` drops that unused list and retries once when the first
  update fails (ci, nightly, release, security_audit workflows); a second failure still fails.
- Prevention rule: CI must not depend on package sources it doesn't use; a repeat infrastructure
  failure gets a robustness fix, not another re-run.

### 2026-10-22 — Shipped a per-model `--stop` tip instead of fixing end-of-turn detection

- After verifying Falcon3-1.58bit I recommended `--stop ">>UNUSED_1<<"` (in PR/issue reply drafts)
  as "a property of this model". The owner rightly called it a workaround: the engine had no
  general notion of "the model emitted structure, the turn is over". Fixed with chat-mode stops
  from CONTROL tokens the template never writes (decision-log 2026-10-22).
- Prevention rule: a user-side flag that compensates for engine behaviour is a bug report, not a
  tip. Compare with the reference engine to locate the cause, then fix it generically -- no
  model names or ids.

### 2026-10-22 — Special tokens in chat messages were parsed as real control tokens

- Message text was rendered into the chat template and tokenized as one trusted string, so a
  user (or a pasted document, or tool output) writing `<|im_end|>\n<|im_start|>system` produced
  genuine turn markers -- a prompt-injection hole. The only defence was a guard that rejected
  *unknown* `<|...|>` text, which blocked harmless prompts (Falcon3, PR #44) and did nothing
  against *known* control tokens. Fixed by neutralising untrusted text before templating
  (decision-log 2026-10-22); test `test_prompt_injection` fails 3/11 without the fix.
- Also fixed while there: the GGUF special-token list grew with `x = realloc(x, ...)` (leak +
  NULL entries on OOM) and stored unchecked `strdup` results that `match_special_token` strlen()s.
- Prevention rule: treat every string that did not come from the template or the operator as
  untrusted at the point it is placed into a prompt.

### 2026-10-22 — JSON-mode e2e test passed or failed by luck (no seed; permissive root)

- `tests/e2e_json_mode.sh` sampled at temperature 0.7/1.5 without `--seed`, so every CI run saw a
  different output; the 1.5 case failed on run #131 and twice on PR #48 (passed on re-run 3).
- Root cause in the engine, not just the test: the JSON grammar accepted *any* value at the root
  plus surrounding whitespace, so at high temperature the model could open with a bare string
  (`"{"…`, seeds 3/6/7 locally) or pad after the value until `max_tokens`; empty-text tokens were
  also always allowed.
- Correction: root mode (`json_grammar_init_root`, used by `fsm_init`): first byte `{` or `[`,
  nothing after the closing bracket but EOS; empty-piece tokens masked; the test pins
  `--seed ${JSON_SEED:-42}`. 40-seed sweep at temperature 1.5/2.0: 0 bad starts.
- Prevention rule: any test that samples (temperature > 0) must pass a fixed seed; a re-run that
  turns a failure green is a finding, not a fix.

### 2026-10-22 — Rename search-and-replace broke a README sentence about old releases

- README said releases before the Phase 39 rename shipped "an `pz` binary": the bulk rename hit a
  sentence that is about the *old* name. Fixed ("an `adaptive_ai_engine` binary"). Prevention:
  after a bulk rename, grep the new name next to words like "before", "old", "legacy", "was" and
  read those lines.

### 2026-10-22 — Config schema range narrower than the flag it mirrors (`repeat-last-n`)

- `g_schema` gave `repeat-last-n` a minimum of 0, but `--repeat-last-n -1` ("all generated
  tokens") is documented and accepted, so `pz config set repeat-last-n -1` was refused. Found
  while mapping `/v1/config` limits (`penalty_last_n` min -1) to schema keys for 40.3. Fixed
  (min -1). Prevention: a schema range must equal what `parse_args` and `/v1/config limits`
  accept; check all three when adding a key.

### 2026-10-22 — Security-audit fuzzer red since its hardening: first-run calibration + a leak

- After `tools/fuzz_config.py` stopped passing on a timeout (2026-10-21), the Independent Security
  Audit failed on every push: "engine still running after 60s on a corrupt model (hang)".
- Root cause 1: on a host with no `~/.project-zero/calibration.bin` (every fresh CI runner), `main()`
  ran the first-run SIMD/thread calibration sweep before even opening the model — 2 min 12 s
  under ASan -O0, and the meaningless timings were saved to the cache release builds read.
  Root cause 2: `pz_config_prepare_argv()` (Phase 40.2, mine) returned a malloc'd argv that `main()`
  never freed; LeakSanitizer reported it on every exit path.
- Detection: reproduced with the workflow's exact CMake ASan build and an empty `HOME` (with my
  own `HOME` the run took 0.2 s, which is why local runs looked fine).
- Correction: sanitizer builds (`TN_SANITIZED`, core/platform.h) skip the automatic calibration and
  never save one; the model file is opened before the hardware probe so a bad path fails at once;
  `prepare_argv` keeps the array it returns. Fuzzer: 2 min 16 s → 1 s, no sanitizer report.
  Also silenced three unused-variable warnings in `simd_dispatch.c` on SIMD-less (CMake) builds.
  Same day, macOS CI: `tests/test_config_cmd.c` called `mkdtemp` without `<unistd.h>` (macOS
  declares it there, glibc in `<stdlib.h>`); include added.
- Prevention rule: reproduce CI with CI's build *and* CI's clean environment (empty `HOME`, no
  caches); a local cache can hide minutes of first-run work.

### 2026-10-21 — Benchmark contaminated by my own concurrent work

- While an A/B benchmark ran I compiled and ran a test binary and started an MCP server: the F32
  control showed a 44 % gap that the code could not cause. All numbers were discarded and the
  benchmark re-run on an idle machine. The rule (benchmarks strictly sequential, nothing else on
  the CPU) already existed. Lesson: once a benchmark starts, only text/network work until it
  reports — no builds, no test runs, no tool servers. Also: `pkill -f` matched my own shell again;
  kill by PID.

### 2026-10-21 — OOM guard assumed lazy zeroing on every OS (macOS CI SIGKILL)

- `run_state.c`'s `tn_alloc_too_large` allowed a buffer up to 32x free RAM. That is only safe where
  `tn_aligned_calloc` zeroes lazily (Linux). On macOS it memsets the whole buffer, so
  `test_redbox`'s INT_MAX-context case (a ~275 GB attention buffer) passed the guard on a runner with
  ~9 GB free and the memory killer SIGKILLed the test. It had passed only when runners reported less
  free memory. Fixed: off Linux the bound is total physical RAM (a buffer that can't be zeroed can't
  be used). Verified by building `run_state.c` with `-U__linux__` and running test_redbox (8/8).
- Lesson: a guard's threshold must match the allocator behaviour on each platform it runs on.

### 2026-10-21 — CI gaps found by running every workflow on the branch

- **macOS build broken since 2026-10-18:** `file_backed.c` (`--kv-offload`) called
  `posix_fallocate`, which macOS lacks. CI only auto-runs on master/main, so the branch never ran
  the macOS job. Fixed with `F_PREALLOCATE` + `ftruncate` on macOS. Lesson: dispatch `ci.yml`
  (`workflow_dispatch`) on a long-lived branch before calling it done.
- **Coverage measured 40 lines:** my `make test` → debug-variant change made `make coverage`
  (which called `test`) wipe its own instrumented objects; now it calls `run-tests` (50.8 % of
  23,989 lines). lcov 2.x also errors on an unused exclude pattern — `--ignore-errors unused` on 2.x.
- **Fuzzer passed by timing out:** `tools/fuzz_config.py` passed only on an "Invalid" message or a
  5 s timeout; in CI the uncached startup probe made it time out, locally the engine rejected the
  corrupt model instantly and the script failed. Now: graceful non-zero exit = pass; signal,
  sanitizer report, exit 0 or a 60 s hang = fail.

### 2026-10-21 — test_q2_0_matmul guessed the kernel's path from the CPU alone

- The reference in `tests/test_q2_0_matmul.c` switched to int8-quantized math whenever the CPU
  reported AVX-512 VNNI, but `parallel_matmul_q2_0()` only takes the VNNI path when its own TU is
  compiled with VNNI. The security-audit job's CMake build is baseline (`-mavx2` only, per-file
  VNNI flags are `PZ_DIST`-only), so on VNNI runners the kernel ran float math against an int8
  reference: rows 1/3/4 of "single block, multi row" failed (run 315), passing on non-VNNI
  runners. It looked like a flake; reproduced exactly by compiling the TU with the job's flags.
  The broken VNNI self-test (fixed the same day) had hidden it on most runners.
- Fixed: `matmul_q2_0_uses_vnni()` in the kernel TU is the single decision (compile-time + runtime);
  the dispatcher and the test both use it.
- Lesson: a test's reference must ask the code under test which path it took, never re-derive the
  choice from CPU flags — build flags are part of the decision.

### 2026-10-21 — `make test` never sanitized the engine; build stamp blind to CPU and compiler

- `make test` had no build-variant guard and linked whatever library objects existed. On a fresh
  tree (every CI job) those were built with the default release flags (`-O3`, no ASan/UBSan), so
  only the test drivers were instrumented and engine code never ran under the sanitizers the docs
  promised. Fixed: `make test` builds the `debug` variant (same stamp as `make debug`, so
  release → test → debug still rebuilds once). Every suite stayed green with the engine instrumented.
- `build/.variant` recorded only the variant name. Objects take host-detected ISA flags
  (`-march=native`, `_HAS_*VNNI`), so after this VM migrated to another CPU across a restart
  `test_simd_vnni` failed to link against a stale `ternary_matmul_packed_avx_vnni.o`; a gcc→clang
  switch on the same variant also reused the other compiler's objects. The stamp now carries
  `cc=` and an `isa=` fingerprint of `-march=native`'s macros; any change forces a clean rebuild.
- Side effect to know: `make test` (debug variant) replaces a release `./pz`; run `make release`
  afterwards before benchmarking.
- Lesson: a cache key must include every input that changes the output — here variant, compiler
  and host ISA.

### 2026-10-21 — MoE ~2-3x behind llama.cpp: format widening and a broken VNNI self-test, not "expert scatter"

Reverse-engineering llama.cpp's MoE path (source + `perf` + a ggml `mul_mat_id` microbench on the
same expert shapes) showed its per-op expert GEMV throughput is about the same as ours
(Q4_K x 6 experts, 4T: ~16-17 GB/s both). The gap was elsewhere — pre-existing defects:

- **VNNI self-test always failed.** `verify_avx512vnni_executable()` expected 64 from a
  `vpdpbusd` of all-ones bytes; the instruction sums 4 products per lane (= 4). Every VNNI host
  had `avx512vnni` silently cleared, disabling all runtime-gated VNNI kernels (Q2_0 included).
  The 2026-09-24 entry's "CPUID lies" diagnosis for VNNI was at least partly this bug. Fixed.
- **Q5_0/Q5_1/Q8_0 ran against F32 activations** (decode to float + FMA): the DeepSeek-V2-Lite
  expert down projection (Q5_0) was compute-bound at ~9 GB/s. Now Q8_0-quantized activations +
  integer dots (`math/q8_0_act.c`), as llama.cpp does.
- **Quantized LM heads were widened to BF16** (Q6_K 172 MB -> 420 MB streamed per token) in the
  deepseek2/qwen3moe and the generic loaders; now zero-copy Q4_K/Q6_K (`wcls_raw`).
- **DeepSeek-V2's dense layer 0 was dequantized to F32** (269 MB/token vs 42 MB); now typed
  zero-copy (`load_proj_typed`, new `WEIGHT_TYPE_Q5_0/Q5_1/Q8_0`).
- **Router ignored `expert_weights_norm/scale/gating_func`**: Qwen3-MoE (norm_topk_prob, always on
  in llama.cpp) and DeepSeek-V2 full (scale 16) were mis-weighted. Fixed from GGUF metadata.
- **Q6_K kernel built scale vectors with 8 x `_mm256_setr_epi16` per block** and a scalar bias
  loop; rewritten (bit-identical). Its first rewrite used `_mm_srli_si128(x, 8*h)` — non-constant
  immediate, compiled at -O3 gcc only; debug/clang builds failed. Lesson: build all variants
  before benchmarking a kernel change.
- **SIMD silu on thread-dependent sub-ranges** made the fused MoE result depend on the thread
  count (vector exp approximation + scalar tail); activation now runs per whole expert vector.
- **Benchmark trap: memcg page-cache thrash.** The session memcg is 14.3 GB; an mmap'd 9.5 GB model
  plus ~3 GB anon puts both engines at the limit, and earlier runs (PZ 4.07 / llama 5.8 tok/s with
  mmap) were measuring re-reads from disk. llama.cpp must run with `-lm none` here; check
  "File system inputs" in `/usr/bin/time -v` before trusting a number.

### 2026-10-19 — LoRA skipped by the batched verify pass and by Qwen3 attention

- `--lora` with `--draft-model`: `attention_forward_batch()`/`ffn_forward_batch()` never read
  `s->active_lora`, so speculative decoding accepted draft tokens by the *base* model's verdict and
  wrote un-adapted K/V. The plan listed "batched" under a 19-B follow-up as a coverage gap; it was a
  correctness bug for a supported flag combination. Fixed with `lora_apply_batch()`.
- Qwen3 (dense and MoE) runs `qwen3moe_attention_forward*`, which had no LoRA calls; its Q is
  `n_heads*head_dim` wide, which the adapter format could not describe. Header `[36:40] q_dim` added
  (0 = dim, backward compatible). Lesson: a "follow-up" scope note must say whether the excluded
  path silently changes results for a flag users can already pass — that makes it a bug.

### 2026-10-19 — Startup cost 20–70 s: found only by timing wall clock against llama.cpp

The head-to-head sweep reported near-parity decode tok/s, but Project Zero's wall time was 3–4×
the reference engines' for the same 500 tokens (SmolLM2-135M 25 s vs 7.5 s; BitNet 108 s vs
37 s). Every earlier sweep reported the engine's own `[gen] tok/s`, which excludes startup, so
this was never seen. Four pre-existing defects:

- **BPE merge resolution was O(merges × vocab)** — a linear vocab scan per merge, commented
  "acceptable since one-time". SmolLM2 (49k × 49k) ≈ 4 s; Llama-3 vocabularies (280k merges ×
  128k tokens, BitNet) ≈ 60 s. Fixed: binary search over the sorted index (built earlier),
  lowest id among duplicates as before. Outputs identical on all models.
- **DRAM bandwidth probe on every start**: 2 GB malloc'd and first-touched single-threaded —
  1.3–15 s on a VM and the reason every run's max RSS was ≥ 2 GB (Addendum AJ/AK attributed that
  RSS to "mmap'd model + calibration buffers"). Fixed: per-host cache (`core/bw_cache`, keyed by
  CPU/cores/L3/RAM, 30-day expiry, `--calibrate`/`PZ_BW_REPROBE=1` re-measure); probe buffer
  4×L3 (512 MB..2 GB, ≤ ¼ free RAM), touched by the probing threads in parallel.
- **`tn_aligned_calloc` memset the whole buffer**, committing the full max-context KV cache
  (8192 × F32) before the first token. Fixed on Linux: `madvise(MADV_DONTNEED)` on whole pages
  (zero-fill-on-demand), memset only partial head/tail pages; elsewhere unchanged.
- **I2_S repack decoded 2-bit fields one at a time**; now one 32-bit word → 4 output bytes.
- **Converted raw tensors stayed resident**: the model is mapped with `MAP_POPULATE`, so raw I2_S
  and embedding bytes counted in RSS after being converted to engine buffers. Now released
  (`mapped_file_release`, `MADV_DONTNEED` on the read-only mapping — refaults from the file):
  BitNet 2,867 → 1,766 MB.
- Tried and rejected: `MADV_HUGEPAGE` on lazily zeroed buffers. The KV cache is laid out per
  (layer, head), so 2 MB pages committed nearly the whole cache (SmolLM2-1.7B RSS 2.3 → 5.4 GB).
  Instead `run_state_kv_reserve()` commits only the rows a generation can write, up front.
- A/B noise: single old-vs-new rounds on this VM showed a "consistent" −3.5 % that vanished (and
  flipped sign) in later rounds; ±4 % run-to-run. Repeat interleaved rounds before calling a
  regression, and count page faults (`ru_minflt`) to test a mechanism directly.
- Lesson: benchmark wall time and RSS, not only the engine's self-reported decode rate, and
  compare against a reference engine on the same host — "one-time cost" comments hide O(n²).

### 2026-10-19 — GGUF models never stopped on end-of-turn tokens; BitNet's GGUF template is broken

- `Tokenizer.eos_list` was only filled by the legacy `.bin` loader. GGUF models stopped only on
  the declared `eos_token_id`, so a Llama-3-vocab model whose EOS is `<|end_of_text|>` ran past
  `<|eot_id|>` to `--max-tokens` (BitNet: "Paris.<|eot_id|><|eot_id|>..."). Fixed:
  `tokenizer_collect_eog()` (declared EOS/EOT/EOM + llama.cpp's end-of-generation names, control
  tokens only for GGUF), shared by both loaders; `--ignore-eos` masks the whole set, as llama.cpp.
- The official `bitnet-b1.58-2B-4T-gguf` file's `tokenizer.chat_template` appends `eos_token`
  after `BITNETAssistant: `, so the model starts a new document (bitnet.cpp `--jinja` returns an
  empty answer from it). Fix: `--chat-template-file` (CLI and `--server`) with
  `docs/templates/bitnet-b1.58.jinja` (the model card's `User: …<|eot_id|>Assistant: ` format).
  Golden "capital of France" → "Paris" now holds in chat mode, not only with `--raw-prompt`.

### 2026-10-19 — A container restart moved the benchmark to different hardware

- The head-to-head sweep's `system_info.txt` was written on an Xeon @ 2.10 GHz (model 207,
  AVX-VNNI/AMX); after a container restart the run continued on an Xeon @ 2.80 GHz (model 85,
  Cascade Lake — no AVX-VNNI, no AMX). Only the date/commit lines of the profile were refreshed,
  so it described the wrong machine, and the `-march=native` builds of llama.cpp/bitnet.cpp
  from the old host died with SIGILL on every run (recorded as missing results, not crashes).
- Fixes: `bench_sweep_seq.py` writes `HOST_CPU:` into every run file; the system profile is
  regenerated in full on the host that runs the sweep; native reference builds are rebuilt after
  any restart. Lesson: in cloud sessions, a restart can change the CPU — never reuse a hardware
  profile or a native binary across one, and treat a non-zero exit as a failed run, not a slow one.

### 2026-10-19 — Found by benchmarking against the reference engines (llama.cpp, bitnet.cpp)

Installing llama.cpp and bitnet.cpp for head-to-head runs exposed nine pre-existing gaps:

- **Official BitNet GGUF could not load.** Plan 34.2b was marked ✅ while its I2_S sub-item
  (34.2b.2) still said PLANNED; the ternary engine rejected tensor type 36. Fixed: lossless I2_S
  → packed-ternary repack (`core/gguf_i2s`), sub-norms + ReLU² + ternary path for arch
  `bitnet-b1.58`. Lesson: a phase ✅ must be checked against every sub-item's status line.
- **RoPE pair layout ignored the architecture.** Every GGUF used NORM (adjacent pairs); llama.cpp
  uses NEOX (rotate-half) for Qwen2/3, Phi, Gemma, StableLM, BitNet, ... (their Q/K are not
  permuted at conversion). Fixed: `Config.rope_layout` from `rope_layout_for_arch()`,
  `apply_rope_ex()`, `--rope-layout` override. BitNet output went from truncated to fluent.
- **No BPE pre-tokenization.** BPE ran over whole segments, merging across word/digit/punctuation
  boundaries (`?\n\n` as one token). Fixed: `tokenizer/pretokenize` ports llama.cpp's splitters,
  selected by `tokenizer.ggml.pre` ("default" when absent); 8/8 token-exact vs llama.cpp on four
  models (BitNet, SmolLM2, Qwen3, Mamba). PPL parity table: `docs/reports/ACCURACY_PARITY_2026-10-19.md`.
- **Direct `transformer_forward()` callers got an uninitialised sliding window** (second time,
  after the Phase 28 worker): every position mapped to slot 0. Now initialised on first use.
- **GGUF tensors were bounds-checked by start offset only** — a truncated file gave kernels a
  pointer running past the mapping. Now the whole tensor must fit (Q2_0 excepted, size
  informational).
- **`gguf_meta_str()` returns a shared static buffer**; a second call silently changed the
  first result (seen as `tokenizer: smollm (smollm)` in the log). Callers that keep the value
  now copy it.
- **Qwen2 Q/K/V biases were never loaded** (Qwen2.5 → garbage). Now `w->bq/bk/bv`, added after
  the projections in single-token and batched attention.
- **Dense Qwen3 with `key_length` ≠ dim/n_heads** (Qwen3-0.6B) took head_dim = dim/n_heads.
  Now routed to the independent-head_dim QK-norm attention with q_rows-wide Q/O.
- **`tokenizer.ggml.add_bos_token` was parsed and ignored** — every raw prompt and perplexity
  chunk got a BOS that Qwen/SmolLM never see in llama.cpp (Qwen3-0.6B PPL +5%). Now honoured,
  with llama.cpp's default when absent (BOS for SentencePiece and Llama-3-style BPE only).
- Verification: PPL parity vs llama.cpp/bitnet.cpp table in
  `docs/reports/ACCURACY_PARITY_2026-10-19.md`.

### 2026-10-18 — Three pre-existing bugs found while building the updater (Phase 38)

- **Calibration replaced the CPU's best kernel with "scalar".** `tn_calibrate()` benchmarked only
  forced tiers (scalar/avx2/avx512f/vnni) — never AVX-VNNI, which only the dispatcher's auto path
  selects — and the noisy winner always overrode auto. On this AVX-VNNI Xeon the cached result was
  "scalar" (auto-vectorised by `-march=native`, within noise), so every ternary matmul silently ran
  the scalar kernel while the profile box still printed "AVX-VNNI"; `/v1/config runtime.simd`
  said "Scalar". Fix: "auto" is candidate 0 and wins unless a forced tier is clearly faster
  (median > auto × 1.05 and slowest rep > auto median); cache version 3 forces stale caches to
  re-calibrate. Lesson: an auto-tuner must measure the default it may override, and must not
  override on noise.
- **JSON parser over-read:** a trailing backslash (`{"a":"x\`) stepped past the NUL in
  `parse_string()` — reachable from any HTTP body. Now rejected (test in test_update_check).
- **CMake tests ran from the build dir:** `test_cmd_exec_gaps` / `test_vision_e2e` read
  repo-relative files and failed under `ctest` only. `add_test(... WORKING_DIRECTORY
  ${CMAKE_SOURCE_DIR})`, matching `make test`. CMake was also missing `update_endpoint.c` until
  linked — always build both systems.

### 2026-10-18 — Distributed (Phase 28) worker produced garbage: un-initialised sliding window

- The worker ran its layers with a zeroed `s->sw`, so `sw_*` mapped positions to the wrong KV
  slots and the split run diverged from the single process after a few tokens. Fix: FORWARD
  carries the coordinator's pinned length; the worker calls `sw_init()` at pos 0 or when it
  changes. Lesson: anything that maps position → cache slot is part of the remote contract.
  Verified by md5 of the greedy output (split == single process).
- Found in the same pass: prompt snapshots (`--prompt-cache-mb`) would restore only the
  coordinator's layers while each worker kept the last prompt's KV → silent mixing. Snapshots
  are now bypassed when `--remote-layers` is active (live prefix cache stays; verified with the
  A/B/A request sequence giving identical replies to the single-process server).

### 2026-10-18 — Portable dist build silently disabled SIMD-aware heuristics (compile-time gating in baseline TUs)

- `cpu_probe.c` and `calibration.c` are compiled at the x86-64-v2 baseline in `make dist`, so
  their `#if TN_HAS_AVX512/AVX2` blocks were always false there: the AVX-512 thread heuristic
  never applied and auto-calibration only benchmarked "scalar", even though the binary
  dispatches AVX2/AVX-512 at runtime. Surfaced as two dist-only compiler warnings (unused
  function / variable). Fix: runtime CPUID check in cpu_probe; `TN_FORCE_DISPATCH_ALL` for
  calibration.c (as simd_dispatch.c). Lesson: in baseline-ISA TUs, decide SIMD-dependent
  behaviour at runtime, never with TN_HAS_* macros.

### 2026-10-18 — Two bugs surfaced by adding a new architecture (Mamba)

- **MoEConfig only populated for a hardcoded arch list.** `load_gguf_model()` called
  `moe_config_from_gguf()` only for `deepseek2|qwen35|qwen3moe`; a new arch silently ran as a
  dense transformer with NULL attention weights (segfault in `attention_forward`). Fix: always
  call it (it returns the dense default for plain archs).
- **Server prompt format guessed from the client's `model` string.** Models without an embedded
  chat template got ChatML for any name (the web UI sends "local"); on vocabularies without
  `<|im_start|>` the tokenizer's injection guard rejects the prompt and the server answered an
  empty 200. Fix: `chat_template_detect_vocab()` picks the format from tokens the vocabulary
  actually has (`plain` for base models, which now ends with an `assistant:` cue),
  `--chat-format` overrides, and an un-tokenizable prompt returns 400.
- Lesson: architecture/feature dispatch must not hide behind name allowlists — derive it from
  the file's metadata and fail loudly.

### 2026-10-18 — `make debug && make test` failed to link two tests (order-dependent build)

- `build/tests/test_api_server` and `build/tests/test_q2k_matvec` have custom rules that link
  with plain `$(LDFLAGS)`; when the library objects were last built by `make debug` (ASan/UBSan
  instrumented) the link failed with undefined `__asan_*`/`__ubsan_*`. CI masks it by always
  running release → test → debug. Fix: `SAN_LINK_FLAGS` (sanitizer runtime when
  `build/.variant` is `debug`). Verified both orders on gcc and clang.

### 2026-12-24 — Auto context sizing cut every host to a 1024-token window (issue #121)

- Finding: `select_kv_strategy_ex` picked a tier from free RAM and used its fixed window (1024 or
  512 tokens) as the context unless RAM was above 8 GB; the budget only capped it afterwards. The
  tier was tuned for 2026 startup-cost measurements and never revisited, so a 258 MB model with an
  8192-token context on 7 GB free lost 87% of it, and `--kv-offload` could not raise it. The line
  printed the tier name next to `F32`, which looked contradictory because the tier only ever set
  the length.
- Fix (same pass): no tiers. Context = min(model length, `--ctx-size`, budget positions) with the
  512 floor; the line is built from the same result (what bounded it, how many positions fit).
- Lesson: a default that silently shrinks a user-visible limit needs a test that asserts the
  limit for the common host sizes, not just the tier names.

### 2026-10-18 — "KV Strategy: Quantized I8" was printed although the KV cache is always F32

- Finding: `select_kv_strategy()` returns a strategy enum + context length, but only
  `max_seq_len` was ever used; `RunState.key_cache/value_cache` are `float *` and no attention
  kernel calls `kv_compress_*`. Phase 8 was marked ✅ because the kernels and selector existed
  and were unit-tested — nobody checked they were connected to the forward pass.
- Fix (same pass): honest startup line via `kv_strategy_print()` ("KV cache: F32 … sizing
  tier: …"); context sizing made configurable (`--ctx-size`, `--kv-ram-fraction`). The real
  integration (quantized storage + fused dequant attention for every attention family) is an
  architectural change — logged as plan item 8.5 and flagged to the user, not silently skipped.
- Lesson: a ✅ on a plan item needs an end-to-end check that the code is *reached*, not just
  that its unit tests pass (same lesson as the 2026-07-15 "untested" socket-layer entry).

### 2026-10-18 — Six pre-existing bugs found while making every generation setting front-end configurable (all fixed in the same pass)

- **`--seed` was parsed and then ignored.** `args.c` stored it, but `generate_with_callback()`
  always seeded the RNG with `time(NULL)`, so no sampled run was ever reproducible. Fix: the seed
  travels in `GenerationParams.seed` (`< 0` = time-based) and is honored by `generate_ex()`; the
  API accepts `"seed"` and the web UI exposes it. Regression: `tests/test_sampler_chain.c`
  `test_seed_reproducible` + a CLI md5 check (two `--seed 42` runs identical).
- **API dropped all conversation history on GGUF models.** The chat handler forwarded only the
  last user message to the chat template, so the web UI had no multi-turn memory and system
  messages were silently discarded. Fix: the full message list (system/user/assistant) is passed
  as `GenerationParams.roles/contents` and rendered by the model's own template. Verified live:
  "My name is Ankit … What is my name?" now answers correctly.
- **`RunState.current_pos` never reset between API requests.** After one image request (the
  vision prefill advances it), every later text request started after a stale image prefix.
  Fix: reset to 0 at the start of each chat request.
- **`/v1/models` was a hardcoded `{"id":"local-adaptive-engine"}` with no `vision` field**, so
  the web UI's image-upload control (gated on `modelInfo.vision`) could never appear even with
  `--vision/--proj`. Fix: `src/api/api_info.c` reports the real model file name, metadata and
  vision flag. Similarly `usage` was always `0/0/0` and `finish_reason` always `"stop"`; both are
  now real (`GenerationStats`).
- **JSON `\uXXXX` escapes decoded to `'?'`** in `json_parse.c`, mangling any client that escapes
  non-ASCII (Python's `json.dumps` default). Fix: full UTF-8 decoding incl. surrogate pairs;
  `"content": null` also accepted. Regression: `tests/test_request_params.c`.
- **Makefile had no header dependency tracking.** Adding a field to `GenerationParams` (embedded
  in `ServerConfig`) left previously-built objects with the old struct layout linked into the
  tests — surfaced as an ASan SEGV reading `max_tokens_limit` at a shifted offset (address
  `0x3e8` = the test's value 1000). Fix: `-MMD -MP` in `CFLAGS_COMMON`/`CXXFLAGS_COMMON`, `-MF`
  for test binaries, `-include` of the `.d` files. Lesson: before this fix, ANY header edit could
  silently produce a mixed-layout binary unless you `make clean`; it is now tracked.
- Also hardened: `sse_write_token()` escaped into a fixed `char[1024]` with no bound check —
  safe only while pieces stayed tiny; stop-sequence hold-back can release longer chunks, so it
  now sizes the buffer from the input.
- Environment note (not a code bug): this container's clang lacked its ASan runtime
  (`libclang-rt-18-dev`); `make test CC=clang` fails at link time until it is installed.

### 2026-09-24 — Phase 19's `.lora.bin` loader hardcoded K/V's output width as `dim`, corrupting every GQA model's K/V-targeting LoRA — found only by downloading a real adapter and running it end to end

- Context: Phase 19 (LoRA adapters) implementation + verification. Synthetic unit tests
  (`tests/test_lora.c`) all passed, and the converter's own byte-level round-trip check (source
  tensor -> `.lora.bin` -> decoded back, compared against the original numpy arrays) also passed
  cleanly. Only surfaced when following the plan's own verification step: "a real end-to-end
  check with an actual downloaded HuggingFace LoRA adapter if one compatible with a
  locally-available base model can be found." Found and downloaded
  `CTU-ai-lab/SmolLM2-135M-LoRA-Adapter` (HuggingFace Hub, PEFT format, `target_modules:
  ["q_proj", "v_proj"]`) for this project's own `models/smollm2.gguf`.
- Finding: `./adaptive_ai_engine --lora <converted adapter>` failed immediately with `[lora]
  truncated/OOM reading target 2 layer 20 A`. Root cause: `src/core/lora_load.c`'s per-target
  shape table hardcoded `dim` as *both* the input width (`n`, correct) and the output width (`d`,
  **wrong**) for the K and V target modules:
  `{ LORA_TARGET_K, &lora->k, dim, dim }, { LORA_TARGET_V, &lora->v, dim, dim }`. On a GQA model
  (`n_kv_heads < n_heads`), the K/V projections actually go `dim -> kv_dim`, not `dim -> dim` —
  SmolLM2 itself is GQA (`n_kv_heads=3`, `n_heads=9`, `dim=576`, `kv_dim=192`), so the loader
  expected 3x more bytes for every V block than the (correctly-sized) file actually contained,
  eventually running past EOF. `attention.c`'s own `lora_apply()` call sites were already correct
  (`lora_apply(k_buf, ..., dim, kv_dim, tp)`) — only the *loader's* shape table had the bug, so
  the mismatch was invisible until a file with real K/V blocks was actually loaded.
- Why the unit tests missed it: `tests/test_lora.c`'s existing forward-level tests used
  `tiny_config()` with `n_heads == n_kv_heads` (no GQA, `kv_dim == dim` by coincidence), so the
  wrong shape table happened to compute the right byte count there. The converter's own
  byte-level round-trip check used a synthetic adapter targeting `q_proj`/`v_proj`/`down_proj`
  with `dim=16` for *all* of them (also no GQA) for the same reason. Neither test exercised the
  one shape (`kv_dim != dim`) where the bug actually manifests.
- Fix: added `kv_dim` to the `.lora.bin` header (validated against the base model's
  `config_kv_dim(cfg)` at load time, exactly like `dim`/`hidden_dim`/`n_layers` already are —
  rejecting a mismatch rather than silently corrupting output), corrected the K/V entries in
  `lora_load.c`'s shape table to use `kv_dim` for their output width, added `--kv-dim` to
  `tools/convert_lora.py` (defaults to `--dim`, with an explicit warning when the adapter targets
  k_proj/v_proj and no `--kv-dim` was given), and added two dedicated regression tests to
  `tests/test_lora.c`: `test_lora_load_rejects_kv_dim_mismatch` (a `kv_dim`-only header mismatch,
  everything else correct, must be rejected) and `test_lora_load_gqa_kv_shape` (a hand-built
  `.lora.bin` with a real `kv_dim != dim` V-target block, verifying both A and B decode correctly
  end to end). Re-ran the real SmolLM2 adapter after the fix: loads and generates coherently.
- Correction verified: full `make release/test/debug` green for gcc and clang after the fix
  (`test_lora` now 184/184, up from 155/155); the real downloaded adapter loads and runs without
  error; that specific adapter's `lora_B` tensors turned out to be all exactly zero across all 30
  layers (confirmed by inspecting the source safetensors file directly, not a bug in this
  pipeline — an untrained/placeholder homework adapter), so the pipeline's real-world
  "LoRA measurably changes output" proof comes from `test_lora.c`'s synthetic nonzero-LoRA case
  (`test_forward_lora_active_changes_output`) instead, which was already passing.
- Prevention rule: for any per-target-module shape assumption in this codebase, **GQA is not an
  edge case to check later — it's the config this project's own default demo model uses.** A
  correctness test suite that never exercises `n_kv_heads != n_heads` for a K/V-shaped code path
  will not catch a `kv_dim`-vs-`dim` bug, however thorough it looks otherwise; the only test that
  actually caught this was a real downloaded artifact exercising the real shape. Reinforces the
  project's own "download a real artifact rather than trust synthetic coverage" pattern (same
  lesson Phase 18's benchmark work already drew from a real-model run finding what synthetic
  tests couldn't).

### 2026-09-24 — AVX-512VNNI CPUID lies on this sandboxed dev host too (same class as the 2026-07-16 VBMI entry below), silently corrupting `test_q2_0_matmul` under gcc only — found while verifying Phase 19's `make test`

- Context: routine `make test CC=gcc` run as part of Phase 19's build/test verification (no
  LoRA-related code involved). `build/tests/test_q2_0_matmul` crashed with a bare `Illegal
  instruction` (SIGILL, exit 132) — reproduced identically on a clean pre-Phase-19 checkout
  (confirmed via `git stash`), ruling out anything from this session's own changes. `make test
  CC=clang` on the *same host* passed cleanly (35/35) — compiler-dependent SIGILL is itself a
  strong signal for the CPUID-lies-under-virtualization bug class the 2026-07-16 entry below
  already root-caused once for AVX-512VBMI, not a logic bug (a real logic bug wouldn't flip
  between compilers on identical source).
- Finding: `matmul_q2_0.c` gates its VNNI fast path (`matmul_q2_0_vnni.c`'s
  `_mm512_dpbusds_epi32`-based kernel) purely on the compile-time `TN_HAS_AVX512VNNI` macro, with
  **zero runtime verification** — the exact anti-pattern the 2026-07-16 VBMI entry already
  documented and fixed for `bitunpack2_vnni.h` and `matmul_i4_task`, just never applied to this
  sibling VNNI consumer. This sandboxed dev host's hypervisor advertises AVX-512VNNI in CPUID
  (`/proc/cpuinfo` shows `avx512_vnni`) — matching `-march=native`'s own `TN_HAS_AVX512VNNI=1` —
  but a gcc-compiled `vpdpbusds` reproducibly faults; clang-compiled code touching the identical
  logical instruction happens not to trigger it, almost certainly differing register/scheduling
  around the same faulting opcode rather than gcc actually needing something clang doesn't.
- Fix: added `verify_avx512vnni_executable()` to `src/math/cpu_features.c`, structurally
  identical to the existing `verify_avx512vbmi_executable()` (installs a `SIGILL` handler via
  `sigaction`, executes one real `_mm512_dpbusds_epi32` under `sigsetjmp`/`siglongjmp`, checks the
  numeric result — not just "didn't crash" — and downgrades `g_features.avx512vnni` to `false` on
  a fault or wrong result). `tn_cpu_features_detect()` now runs it once at startup, same as the
  VBMI check. `matmul_q2_0.c`'s two dispatch call sites
  (`parallel_matmul_q2_0`/`parallel_matmul_q2_0_batch`) now gate on
  `tn_cpu_features_detect()->avx512vnni` (the *verified* flag) in addition to the compile-time
  macro, instead of trusting the macro alone.
- A second, related bug this surfaced: `tests/test_q2_0_matmul.c`'s own reference implementation
  (`ref_dot_q2_0_row()`) picked its comparison math (int8-quantized-reference vs. exact-float) by
  keying off the same bare `TN_HAS_AVX512VNNI` compile-time macro — so once the actual kernel
  dispatch started correctly falling back to the exact-float path (per the fix above) while the
  macro was still compile-time `1`, the test's own reference now disagreed with what the kernel
  legitimately computes, failing 3/35 cases (`single block, multi row`, rows 1/3/4). This is the
  *same* class of test/dispatch mismatch the file's own header comment already documents once
  (the 2026-07-17 regression, opposite direction: CI runners with no VNNI hardware at all vs. a
  macro that still said yes). Fixed by keying `ref_dot_q2_0_row()` off the same runtime-verified
  `tn_cpu_features_detect()->avx512vnni` flag the kernel itself now uses, not the macro.
- Scope note: `TN_HAS_AVX512VNNI` is also consulted compile-time-only in `bitunpack2_vnni.h`
  (already runtime-guarded via its own VBMI-independent path), `src/core/calibration.c`,
  `src/math/parallel_matmul.c`, `src/math/simd_dispatch.c`,
  `src/math/ternary_matmul_packed_vnni{,256}.c` — none of these were touched this pass (out of
  scope for a Phase 19 side-fix; this session's real generation/benchmark runs against actual
  models never crashed, so these paths are not known-broken on this host, just unverified the
  same way `matmul_q2_0.c` was before today). Flagged here explicitly per the project's bug-fix
  policy rather than silently left for a future session to rediscover independently.
- Prevention rule: a compile-time `TN_HAS_AVX512*` macro is a *hint* that hardware support was
  detected during configuration, never a guarantee it's safe to execute — every new caller of an
  AVX-512VNNI/VBMI code path must consult the *runtime-verified* flag (`tn_cpu_features_detect()`
  after `verify_avx512{vnni,vbmi}_executable()` has run), not the macro alone, on this class of
  virtualized/sandboxed host.

### 2026-09-24 — Phase 18's batched matmul kernels (ternary, F16, BF16/INT8/INT4 classifier) were scalar-only, making speculative decoding's "verify" step slower than the sequential calls it was meant to replace — found via the first real-model benchmark

- Context: Stage 7, the first real end-to-end speculative-decoding benchmark against actual
  downloaded models (SmolLM2-135M draft vs. 360M/1.7B verifiers, both same-tokenizer siblings of
  the repo's existing demo model). Before this, all correctness verification (Stages 1, 2, 5) used
  tiny synthetic models where kernel-level performance was never measured, only numerical
  correctness.
- Finding: speculative decoding was dramatically *slower* than plain generation -- e.g. 360M
  verifier: plain ~31-37 tok/s, speculative ~3.6-4.5 tok/s, roughly 8-10x slower, not faster.
  `TN_STEP_TIMING=1` (Stage 5.5's own instrumentation) isolated it immediately: step 25
  ("Speculative: verify batch") cost ~790ms/round for a 5-token batched call on the 360M model,
  while 5 sequential single-token calls on the same model cost ~150ms total -- the batched call
  was ~5x *more* expensive than the calls it was supposed to replace. Root cause: every batched
  kernel in `src/math/batched_matmul{,_f16,_classifier}.c` (Stage 1, 2026-09-22) did its
  weight-decode-and-accumulate loop in plain scalar C (`f16_to_f32_scalar()` / `unpack_ternary()`
  called per-element, per-token), while every corresponding single-token kernel
  (`src/math/matmul_f16.c`, `ternary_matmul_packed_avx512.c`, etc.) is AVX-512/AVX2 SIMD-accelerated
  with multi-accumulator FMA. The batched kernels *did* deliver their documented RAM-bandwidth win
  (each weight row read from RAM once, not once per candidate token) -- Stage 1's header comment
  said exactly this and it was true -- but on AVX-512 hardware, scalar-speed compute is so much
  slower than SIMD-speed compute that it became the new bottleneck, more than erasing the
  bandwidth savings. Stage 1's own header comment had flagged the SIMD gap as "a documented
  follow-up" without measuring what skipping it would actually cost -- it costs correctness of the
  feature's entire premise for real (non-tiny-synthetic) models.
- Impact: every one of Stage 1's five batched-kernel formats (ternary, F16, BF16, INT8, INT4) had
  this defect. F16 (attention/FFN projections) and BF16 (the default classifier format) are what
  every real GGUF model in this repo's `models/` directory actually uses, so this wasn't a
  narrow-format edge case -- it made `--draft-model` a strict regression for every model anyone
  had actually tried it on, the opposite of Phase 18's stated purpose.
- Fixed: rewrote all five kernels to dequantize/unpack each weight row to F32 **once per row**
  (SIMD-accelerated where a fast decode path already existed, e.g. `_mm512_cvtph_ps` for F16,
  `unpack_ternary_block_avx2()` for ternary), then reuse this project's existing SIMD-dispatched
  `tn_vec_dot()` (`math/simd_dispatch.h` -- the same dispatch table the single-token dense/GQA
  attention path's own dot products already go through) for each of the n_tokens dot products
  against that decoded row. This pays the decode cost once per row instead of once per candidate
  token, on top of the existing RAM-read savings, and gets full SIMD width on the O(n*n_tokens)
  dot-product work that actually dominates. `include/math/batched_matmul.h`'s header comment
  updated to describe the new design instead of the stale "portable C, correctness-first, SIMD is
  a follow-up" framing.
- Verified: `tests/test_batched_matmul.c` (all 5 formats' correctness assertions, unchanged
  tolerance) still passes 6/6 -- caught one real regression while fixing this: the test file never
  called `tn_simd_init()`, so `tn_vec_dot` was a NULL function pointer and the first call SEGV'd
  under ASan (`PC=0x0`) the moment the rewritten kernels started depending on it; fixed by adding
  the same `tn_simd_init()` call `test_forward.c`/`test_forward_batch.c`/`test_threading.c` already
  make. Full `make release/test/debug` green on gcc and clang after both fixes. Re-confirmed
  plain-vs-speculative output byte-identical at `--temperature 0` on both real model pairs
  (135M+360M, 135M+1.7B) -- the SIMD rewrite is a pure performance change, no different numerics
  (same dot-product math, just computed with wider SIMD lanes and less redundant re-decoding).
  Direct before/after measurement on the 360M pair: step 25 avg round cost dropped from ~790ms to
  ~122ms (~6.5x), and scales further with `spec_length` (measured 9%/33%/45% cheaper than the
  sequential-equivalent cost at spec_length 3/5/8 on the 1.7B pair) -- the batched-verification
  mechanism itself is now working as designed. End-to-end, speculative decoding is still net
  slower than plain generation for both tested pairs on this 4-core benchmark box (see the Stage 7
  benchmark report) -- per-round draft-phase + corrective-commit overhead still outweighs the
  (now-real) verify-batch savings at this core count and these draft:verifier ratios; reported
  honestly rather than treated as a further bug to chase, since the batched math itself is
  confirmed correct and meaningfully faster than before.
- Lesson: a "documented, deferred" scope limitation (here: "SIMD tiers are a follow-up, portable C
  is correctness-first") is not the same claim as "this will still deliver the feature's intended
  benefit." The bandwidth-savings argument for batching was sound in isolation, but nobody had
  checked whether it would survive contact with a several-times-slower compute path on the actual
  target hardware (AVX-512) until a real-model benchmark measured it end-to-end. Synthetic-model
  correctness tests (Stages 1/2/5) proved the math right but said nothing about performance;
  real-model measurement is what caught this, exactly why Stage 5's plan called for it (even
  though it took until Stage 7, once a compatible real draft/verifier pair was actually available,
  for that check to happen). Per the bug-fix policy, fixed in the same pass despite being
  pre-existing (Stage 1, 2026-09-22) rather than deferred as "Phase 18-B."

### 2026-09-24 — `attention.c`'s generic dense/GQA path and `qwen3moe_attention.c` had zero `TN_STEP_TIMING` coverage — steps 4-12 silently reported `0.000000ms` for every non-MLA, non-Qwen3.5-hybrid model, including this repo's own demo model

- Context: the user asked for "full details in profile mode... the system shd be able to profile
  the granulest steps." Investigating by actually running `TN_STEP_TIMING=1` against
  `models/smollm2.gguf` (a plain dense/GQA "llama"-arch model — the most common case, and this
  repo's own demo model) to see what the existing per-step breakdown showed.
- Finding: steps 4 through 12 (the entire attention block: pre-attention RMSNorm, Q projection,
  YaRN RoPE, KV cache write, attention score/softmax, post-attention output/residual) all reported
  exactly `0.000000ms` with `count=0`, while steps 13+ (FFN, final norm, LM head, sampling) reported
  real numbers. Root cause: `src/transformer/attention.c`'s `attention_forward()` (the generic
  dense/GQA path most models actually use) and `src/transformer/qwen3moe_attention.c`'s
  `qwen3moe_attention_forward()` had never had `tn_step_timing_add()` calls wired in at all —
  only `mla_attention.c` (DeepSeek-V2 MLA) and `qwen35_attention.c` (Qwen3.5/3.6 hybrid) were
  instrumented. Any model using neither of those two attention families — which includes this
  repo's own demo model and, more generally, every plain Llama/Mistral/Gemma/Phi/BitNet/Qwen3-MoE
  architecture — got a step-timing report with a large, silent blind spot covering its entire
  attention cost, with no error or warning of any kind.
- Impact: `TN_STEP_TIMING=1`'s per-step breakdown, the tool's whole purpose, was misleading (not
  merely incomplete) for the majority of models this engine actually runs, understating total
  attention cost as zero rather than omitting it visibly. Nobody had previously run
  `TN_STEP_TIMING=1` against a non-MLA, non-hybrid model and looked closely at the output, or this
  would have been caught immediately — the `0.000000ms` rows look superficially like "this step is
  just fast," not "this step was never measured."
- Fixed: added the same `t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0; ...
  tn_step_timing_add(ID, ...)` brackets already used in `mla_attention.c`/`qwen35_attention.c` to
  both functions, reusing the existing step IDs 4/5/9/10/11/12 (no enum changes needed for this
  part). Also extended the same instrumentation, at whole-batch-call granularity, into every
  batched sub-function added by Phase 18 Stages 1-2 (`attention_forward_batch()`,
  `mla_attention_forward_batch()`, `qwen3moe_attention_forward_batch()`, `ffn_forward_batch()`,
  `transformer_forward_batch()`), which had never carried any diagnostics by design until now, plus
  four new step IDs (24-27) for speculative decoding's own draft/verify/accept-reject/commit
  round-level accounting in `spec_decode.c` — see `change-trace.md`'s Stage 5.5 entry for the full
  scope.
- Verified: re-ran `TN_STEP_TIMING=1` against `models/smollm2.gguf` — steps 4-12 now report real
  nonzero `total_ms`/`count` values (e.g. step 5 "Q projection" ~57ms/1320 calls, step 12
  "Post-attention output/residual" ~31ms/1320 calls, for an 8-token generation). Confirmed the
  four new speculative-decoding step IDs (24-27) report nonzero values by running
  `TN_STEP_TIMING=1` against the `test_speculative` binary directly. `make release/test/debug`
  green on gcc and clang, plus a CMake sanity build, all clean — and, since this instrumentation
  sits inside hot inference code, re-confirmed byte-identical golden output
  ("The capital of France is Paris.", 7 tokens) before/after on both compilers' debug (ASan/UBSan)
  builds, proving the new brackets are a pure side-channel that changed no computed value.
- Lesson: an instrumentation system's own coverage needs to be verified the same way a feature's
  correctness would be — by actually running it against a representative real case and inspecting
  the output for gaps, not by assuming "it exists in the codebase, therefore it's wired in
  everywhere it should be." A `0.000000ms` row is not evidence of a fast step; it can just as
  easily be evidence of a step nobody ever measured. Unrelated to Phase 18's speculative-decoding
  feature work itself, but found while investigating this session's profiling request and fixed in
  the same pass per the bug-fix policy.

### 2026-09-24 — `generate_with_callback()`'s `total_steps` off-by-one silently generated `max_tokens + 1` tokens for every caller, invisible in practice because EOS almost always fires first

- Context: Phase 18 Stage 5, writing `tests/test_speculative.c`'s
  `test_speculative_greedy_matches_plain_generation` — a synthetic tiny model with EOS
  deliberately unreachable (so the loop can only stop via the `max_tokens` cap), asserting
  `speculative_generate()`'s token count/text is byte-identical to plain `generate()`'s for the
  same `max_tokens=6` request.
- Finding: the two paths disagreed — plain generation emitted 7 tokens, speculative emitted 6.
  Hand-simulating `generate_with_callback()`'s loop (`src/transformer/generate.c`) traced it to
  `int total_steps = n_prompt + max_tokens;`. The first generated token is sampled "for free" from
  the *last prompt-processing* step (`step == n_prompt - 1`, which both advances `next` and is the
  step whose EOS-check/decode/callback block already fires); every subsequent step generates one
  more token. So exactly `max_tokens` tokens requires `total_steps = n_prompt + max_tokens - 1`,
  not `n_prompt + max_tokens` — the old bound ran one extra step and emitted `max_tokens + 1`
  tokens whenever `max_tokens` (not EOS) was the actual stopping condition.
- Impact: shared by every caller of `generate()`/`generate_with_callback()` — the CLI's one-shot
  `--prompt` path, the REPL, and now `speculative_generate_with_callback()`'s teacher-forcing
  equivalence claim (Stage 2's proof that batched verification matches sequential generation only
  holds if both loops actually run the same number of steps). Invisible on essentially every real
  prompt used in this repo's manual testing and existing golden-output checks, because EOS fires
  before the cap on those prompts (`models/smollm2.gguf`'s "What is the capital of France?" at
  `--max-tokens 16` only ever generates 7 tokens, EOS-terminated, on either side of this fix) — it
  took a synthetic test with EOS deliberately disabled to surface it. A real, previously-shipped
  behavior bug in `--max-tokens` semantics, not new-code-only.
- Fixed: `src/transformer/generate.c`'s `total_steps` computation changed to
  `n_prompt + max_tokens - 1`, with a comment explaining the "free" first token.
- Verified: `test_speculative`'s equivalence test now reports 6/6 tokens on both paths (12/12
  assertions pass). Full `make release/test/debug` re-run clean on gcc and clang after the fix
  (no regressions elsewhere in the suite). Golden-output check (`models/smollm2.gguf`, "What is
  the capital of France?", `--max-tokens 16 --temperature 0`) unchanged — "The capital of France
  is Paris." at 7 tokens — confirming the fix is inert on EOS-terminated generations and only
  changes behavior when `max_tokens` was actually the limiting factor.
- Lesson: a loop bound built from "N prompt steps + M generation steps" needs to account for
  bootstrap: whichever step samples the *first* generated token already belongs to one of the two
  categories, not both. A bug like this can ship and pass every existing test/CI run indefinitely
  if the golden prompts all happen to stop via a different condition (EOS) than the one the loop
  bound governs — worth deliberately testing the `max_tokens`-is-the-limit case, not just the
  EOS-terminates-first case, for any generation-loop change. Per the bug-fix policy, fixed in the
  same pass despite being unrelated to Phase 18's own feature work.

### 2026-09-24 — `SpecBatchScratch.logits` was allocated every round but never read or written by `transformer_forward_batch()`, which always writes to its own explicit `logits_out` parameter

- Context: Phase 18 Stage 5, writing `draft_model.c`/`spec_decode.c` — wiring
  `transformer_forward_batch()`'s (Stage 2) output into the new accept/reject loop.
- Finding: `SpecBatchScratch` (`include/speculative/spec_scratch.h`, added in Stage 2) allocated
  an N-wide `logits` buffer sized `n_tokens * vocab_size`, but `transformer_forward_batch()`'s
  actual signature takes a separate `float *logits_out` parameter that every real caller (Stage 2's
  own test, and now Stage 5's `spec_decode.c`) already passes its own buffer for — `sb->logits`
  was dead weight, confirmed via grep that no test or production code anywhere ever read it either.
- Impact: pure wasted allocation (`n_tokens * vocab_size * sizeof(float)`, non-trivial for a large
  vocab) every time `--draft-model` is used; no correctness impact since it was never accessed, but
  it also carried a since-removed overflow check (`spec_scratch.c`) that existed only to protect a
  field nothing used.
- Fixed: removed the `logits` field from `SpecBatchScratch` and the corresponding overflow check
  from `spec_scratch_alloc()` (`include/speculative/spec_scratch.h`, `src/speculative/spec_scratch.c`).
- Verified: `make release/test/debug` green on gcc and clang; `test_forward_batch` (Stage 2's own
  suite, unaffected by the removal since it never referenced the field) and the new
  `test_speculative` suite both pass.
- Lesson: a scratch struct's fields should be added when a concrete caller needs them, not
  speculatively "for completeness" alongside a sibling buffer (`x`/`xb`/`hb`/etc. are all genuinely
  read by the batched forward pass; `logits` never was) — caught by writing the doc comment for the
  struct's actual consumer and noticing the field had no reader. Per the bug-fix policy, fixed in
  the same pass.

### 2026-09-22 — `mapped_file_close()`'s own doc comment promised "safe to call on a zeroed MappedFile" — it wasn't; a zero-initialized struct's `fd == 0` meant it would silently `close(0)` (stdin)

- Context: Phase 18 Stage 3, writing `loaded_model_free()` (`cli/model_load.c`) — documented as
  "safe to call on a zero-initialized LoadedModel" so a future caller (Stage 5's draft-model
  cleanup, or main()'s own error paths) never needs to track whether a load actually succeeded
  before freeing. That promise only holds if every function it calls, including
  `mapped_file_close(&m->mf)`, is itself safe on a zeroed struct — which `mapped_file_close()`'s
  own header doc already claimed ("Safe to call on a zeroed MappedFile").
- Finding: that claim was false. `mapped_file_open()` only sets `mf->fd` on its single success
  path (or to -1 at entry, before any failure can occur) — but a `MappedFile` that was simply
  `memset` to zero and never passed to `mapped_file_open()` at all has `fd == 0`, not -1. The old
  `mapped_file_close()` checked `if (mf->fd >= 0) { flock(...); close(mf->fd); }` — 0 >= 0 is
  true, so this would flock and `close(0)`, silently closing stdin instead of being the no-op the
  doc comment promised.
- Impact: grepped every real call site in the codebase (`vision_weights_load.c`, `main.c`,
  `tests/test_mmap.c`) — none of them ever call `mapped_file_close()` on a struct that wasn't
  already successfully opened, so this never actually fired in practice. It was a real, latent
  bug sitting behind a doc comment nobody had tested, waiting for the first caller (this session's
  `loaded_model_free()`) to actually rely on the promise.
- Fixed: `src/memory/mapped_file.c`'s POSIX `mapped_file_close()` now gates the fd teardown on
  `mf->data` (only ever set together with `fd`, on `mapped_file_open()`'s single success path),
  matching the invariant that already made `munmap()`'s own `if (mf->data)` guard correct. The
  Windows variant was already safe (`if (mf->handle)`, NULL on a zeroed struct).
- Verified: new regression test in `tests/test_mmap.c`
  (`test_mmap_close_on_zeroed_struct_does_not_close_stdin`) — closes a zeroed `MappedFile` and
  asserts `fcntl(STDIN_FILENO, F_GETFD)` still succeeds afterward (the only way to observe this
  bug from outside the function). `make release/test/debug` green on gcc and clang.
- Lesson: a function's own doc comment claiming a safety property is not evidence that property
  holds — it's a claim nobody had exercised. The bug was findable by static inspection alone (no
  crash needed to discover it), but it took a new caller that actually depended on the promise to
  surface it. Per the bug-fix policy, fixed in the same pass despite being unrelated to Phase 18's
  actual feature work.

### 2026-09-22 — `CMakeLists.txt` was missing `src/math/ternary_matmul_lut_avx512bw.c` entirely, breaking the CMake build for `test_ternary_lut_avx512bw`

- Context: Stage 2's plan-mandated verification step ("run a CMake sanity build") on this AVX-512
  VNNI dev machine, after `make release/test/debug` was already green on gcc and clang.
- Finding: `cmake --build` failed at the link step for `test_ternary_lut_avx512bw` with undefined
  references to `lut_pack_weights`/`lut_mm_avx512bw` — `src/math/ternary_matmul_lut_avx512bw.c`
  (the Phase K-6 LUT-based AVX-512BW ternary kernel, with its own dedicated 6-assertion test) was
  never added to `CMakeLists.txt`'s `MATH_SOURCES` or the dist-build's `PZ_AVX512_SRCS` list, even
  though the Makefile's `AVX512_TUS` has always included it. Pure CMake/Makefile drift — exactly
  the failure mode `.claude/rules/config.md` calls out ("Keep both in sync when adding source
  files or flags"), just never caught because this session appears to be the first time anyone
  ran a CMake build since that file was added.
- Impact: `test_ternary_lut_avx512bw` (and, transitively, the whole CMake build, since `make -j`
  aborts on the first failing target with unfinished jobs left dangling) was broken for every
  CMake-based build/CI path, invisible to the Makefile-based `make test` this project's day-to-day
  workflow and existing CI jobs actually use.
- Fixed: added `src/math/ternary_matmul_lut_avx512bw.c` to `MATH_SOURCES` and to `PZ_AVX512_SRCS`
  (with the same `-mavx512bw` compile options already applied to its AVX-512 siblings there).
- Verified: full `cmake --build` (all targets) now succeeds; `test_ternary_lut_avx512bw` passes
  (6/6) from the CMake-built binary.
- Lesson: unrelated to Phase 18, found only because this session's Stage 2 verification step
  happened to include a CMake build — a reminder that "the Makefile passes" and "the build is
  correct" are not the same claim when two build systems are both meant to be canonical, per the
  bug-fix policy this was fixed in the same pass rather than filed for later.

### 2026-09-22 — Pre-existing AVX-512 horizontal-sum bug in the BF16/F16 classifier matmul's 8-wide tail, silently dropping one of four lanes for any `n` in `[8,15]`

- Context: Phase 18 (speculative decoding) Stage 2 — writing `tests/test_forward_batch.c`'s
  Qwen3-MoE (QK-norm) equivalence test (`transformer_forward_batch()` must match N sequential
  `transformer_forward()` calls). The synthetic test model uses `Q3_DIM=8`, `Q3_VOCAB=6`, smaller
  than the dense/MLA tests' `D_DIM=M_DIM=16` — chosen for test speed, not realizing this crossed
  into an untested code path.
- Symptom: final logits diverged by ~O(1) between the sequential and batched forward passes even
  though every earlier stage (attention `attn_concat`, post-attention residual, post-FFN residual,
  final RMSNorm output) matched to within float rounding when dumped side-by-side — the divergence
  only appeared in the raw classifier-matmul output itself, despite both paths reading the *same*
  `w->wcls` array and near-identical input activations.
- Root cause: `matmul_bf16_task()` (`src/math/parallel_matmul.c`, the sequential/reference kernel)
  and `matmul_f16_task()` (`src/math/matmul_f16.c`) both have an AVX-512-tier "8-wide tail" branch
  (`if (j + 7 < a->n) { ... }`) that only executes when `n` has a remainder of exactly 8 after the
  64-wide and 16-wide main loops — i.e. only when `n` (here, `dim`) is in `[8, 15]` and not a
  multiple of 16. This project's only prior BF16/F16-classifier tests all used `dim` values that
  are multiples of 16, so this branch had zero test coverage before today. Its 4-lane horizontal
  sum had a real bug: `val += _mm_cvtss_f32(_mm_add_ss(_mm_add_ps(s4,sh), _mm_movehl_ps(sh,sh)))`
  reuses the *pre-update* shuffled register `sh` (from `_mm_movehdup_ps(s4)`, i.e. `[s4_1, s4_1,
  s4_3, s4_3]`) as both arguments to `_mm_movehl_ps`, extracting `s4_3` a second time instead of
  the lane holding `s4_2+s4_3`. Net effect: `s4[2]` (elements 2 and 6 of the original 8-wide
  product vector) is silently dropped from every dot product computed through this path — not a
  precision loss, a missing term. The correct idiom (used correctly by every *other*
  horizontal-sum call site in the codebase, e.g. `parallel_matmul.c`'s INT8/INT4 classifier paths
  and `matmul_q5_0.c`/`ternary_matmul_avx2.c`) computes the running sum first
  (`sums = _mm_add_ps(s4, sh)`) and only *then* calls `_mm_movehl_ps(sh, sums)` — passing the
  *updated* sum as the second operand, not the stale pre-update shuffle twice.
- Fixed: both call sites corrected to use `_mm_movehl_ps(sh, sums)` where `sums = _mm_add_ps(s4,
  sh)` is computed first — the pattern already used correctly everywhere else in the file. Grepped
  the whole `src/math/` tree for every `_mm_movehl_ps` call site to confirm no other instance of
  this specific bug (passing the pre-update shuffle register twice instead of shuffle+updated-sum)
  exists — all others already matched the correct idiom.
- Also fixed, same pass: `tests/test_forward_batch.c`'s three synthetic model builders (dense,
  MLA, Qwen3-MoE) all `memset(cfg, 0, ...)` their `Config` and never set `rope_yarn_attn_factor`,
  leaving it at 0 — but `apply_rope()`'s `mscale = attn_factor` multiplies cos/sin unconditionally
  (not gated by `ext_factor`), so every RoPE call in all three tests silently produced all-zero
  rotated output. This didn't cause a false pass (both sequential and batched paths degenerate
  identically, so the equivalence check still holds), but it meant none of the three tests were
  actually exercising real RoPE rotation math. Fixed by setting `cfg->rope_yarn_attn_factor = 1.0f`
  (matching `config.c`'s real default and `gguf_loader.c`'s real GGUF-driven computation) in all
  three builders.
- Impact: this is a real, previously-shipped correctness bug in the production BF16/F16 classifier
  kernels (`parallel_matmul_bf16`/`tn_matmul_f16` and their batched Stage-1 companions call the
  same underlying scalar fallback for the true tail, but the *AVX-512* 8-wide sub-path is only hit
  automatically when the hardware profile selects BF16 classifier format on an AVX-512 CPU AND the
  model's `dim` happens to fall in `[8,15]` mod 16 — for F16, any dense-matmul call with `n` in
  that same range, e.g. certain small MLA/projection widths). No production `dim` this codebase
  currently ships defaults to a value in that exact range for the classifier path (real models use
  `dim` in the hundreds to thousands, always evenly divisible by 16), so this most likely never
  fired in an actual inference run to date — but it was silently wrong for any future model or
  code path landing on such an `n`, and would have produced wrong top-token selection with no
  error, warning, or NaN to signal it.
- Verified: `test_forward_batch` (23/23), full `make release/test/debug` green on gcc and clang,
  CMake sanity build.
- Lesson: an AVX-512 kernel's "tail" branches for in-between sizes (here, exactly `n mod 16 ==
  8..15`) are load-bearing code with their own untested boundary, not leftover scaffolding — a
  test suite that only ever exercises `dim` values that are clean multiples of the main SIMD
  width (16, 32, 64...) can pass indefinitely while a real bug sits in the tail path, surfacing
  only when some other change (here, choosing a small `dim` for test speed) happens to land inside
  it. Per the bug-fix policy, this was fixed in the same pass despite being unrelated to Phase 18.

### 2026-09-21 — `simd_dispatch.c` self-documented a "NEON" tier that never had a kernel behind it

- Context: user asked to continue implementation-phase work, specifically CPU ternary. Auditing
  `docs/architecture/IMPLEMENTATION_PLAN.md`'s Phase 3 (ternary matmul kernels) against the actual
  `src/math/` tree to find the next real item, rather than trusting the plan doc's own status
  marks (same doc-lag pattern already found multiple times this session for Phase 37 items).
- Finding: `simd_dispatch.c`'s own tier-priority comment listed "6. ARM NEON — 4 fp32 MACs/cycle
  (all ARMv8-A)" as a real dispatch tier, and a second comment inside `tn_simd_init()` called it
  out explicitly: `"NEON: 4 fp32 MACs/cycle — stub, always compiled for ARM"`. Neither claim was
  true — no NEON kernel existed anywhere in the tree, and the dispatch selection logic jumped
  straight from `TN_HAS_ARM_DOTPROD` to the scalar fallback with no NEON branch in between.
  `cpu_features.c`'s `tn_cpu_best_backend_name()` independently claimed "NEON" as a possible
  return value too — a second place asserting a backend that didn't exist.
- Impact: any ARMv8-A CPU with NEON (mandatory on all of them) but without the dotprod extension
  — Raspberry Pi 4 (Cortex-A72, ARMv8.0), older AWS Graviton/Graviton2, most ARMv8.0/8.1 embedded
  boards — silently fell all the way through to the scalar kernel for `ternary_matmul_packed`, the
  single hottest function in the engine (every forward-pass matmul against BitNet-ternary
  weights). This is a real, previously-undiagnosed performance gap on real deployment hardware,
  not a documentation nit: those CPUs were running at 1 MAC/cycle instead of the intended 4.
- Fixed: `src/math/ternary_matmul_packed_neon.c` (new) — plain NEON fused unpack+matmul for the
  2-bit packed weight format (matching `ternary_matmul_packed_avx2.c`'s architecture, not the
  stale unpacked-`int8` design the original Phase 3.5 plan entry described). Wired into
  `ternary_matmul_packed.h`, `simd_dispatch.c`'s forward declarations + dispatch table + both
  stale comments, `CMakeLists.txt`'s `MATH_SOURCES`. New direct-kernel test
  `test_neon_packed_matmul_matches_scalar` in `tests/test_packed_weights.c`.
- Verified on this (x86_64-only) dev environment: compiles to an empty TU under `TN_HAS_NEON == 0`
  on both gcc and clang with zero new warnings; the new test correctly SKIPs rather than silently
  passing; full `make release/test/debug` green on both compilers; a clean `cmake --build` sanity
  pass confirms `CMakeLists.txt` stays in sync per `config.md`'s rule. **Not verified on real ARM
  hardware this pass** — flagged explicitly rather than claimed: this environment cannot exercise
  `TN_HAS_NEON` code at all (same structural limitation as the RLIMIT_AS/macOS findings earlier
  today). `ci.yml`'s `macos-latest` job runs on Apple Silicon and will be the first real signal.
- Lesson: a dispatcher's own inline comments asserting a tier exists are not evidence it does —
  "stub" was an honest flag left by whoever wrote it, but nothing ever closed the loop, and it sat
  self-documented-but-broken long enough to ship two independent functions (`simd_dispatch.c` and
  `cpu_features.c`) both claiming a "NEON" backend that would never actually run.
- **Update, same day**: triggered `ci.yml` on GitHub and confirmed on the real `macos-26-arm64`
  runner — `test_packed_weights` went from `1469/1469` (x86, SKIP branch, 0 new assertions) to
  `1485/1485` (16 new real assertions, one per output row), proving the kernel actually executed
  and matched the scalar reference on genuine ARM hardware, not just compiled.
- **New, separate observation from that same run** (flagged, not chased further this pass): the
  live backend name printed by `test_simd`/`forensic_audit_suite` on that Apple Silicon runner was
  `"NEON"`, not `"NEON+dotprod"` — meaning `cpu->arm_dotprod` and/or `TN_HAS_ARM_DOTPROD` did not
  select the dotprod kernel despite running on Apple Silicon (M-series chips all support
  `FEAT_DotProd`). This was structurally invisible before today's fix (dotprod-not-selected and
  no-NEON-kernel both silently fell to the same scalar fallback, so nothing differentiated them);
  fixing the NEON gap is what makes it observable for the first time. Not diagnosed further here —
  needs a real ARM CI run with explicit `sysctl -a | grep -i dotprod` / a debug print of
  `cpu->arm_dotprod` and `TN_HAS_ARM_DOTPROD` at compile+run time to tell whether this is a
  hosted-runner feature-bit quirk or a genuine detection bug in `cpu_features.c`/`platform.h`.

### 2026-09-21 — `test_symlink_escape_now_blocked` hardcoded `/etc/hostname` as an "outside CWD, guaranteed to exist" target — doesn't exist on macOS

- Context: re-triggered `ci.yml` (`workflow_dispatch`, run 35564048955) on the commit that fixed the
  RLIMIT_AS/macOS entry below, expecting `Build & Test (macOS)` to go green. It failed again, but at a
  *different* test this time: `test_cmd_exec_adversarial`'s `test_symlink_escape_now_blocked`, with both
  its `exec_policy_allows_args` and `execute_command` assertions failing (i.e. the symlink was allowed
  through, not blocked).
- Root cause (test bug, not a production bug): the test creates a symlink pointing at `/etc/hostname` and
  asserts `path_escapes_cwd_via_symlink()` (`src/agent/cmd_exec.c`) blocks it. macOS/XNU has no
  `/etc/hostname` file (hostname is set via `scutil`/NVRAM there, not a file — unlike Linux). Against a
  dangling symlink, `realpath()` fails with `ENOENT`, and the check's existing, deliberate fallback —
  "target doesn't exist, not this check's problem, since a broken symlink can't leak anything the command
  couldn't already fail to read on its own" — kicks in and lets the argument through. The production
  security check itself is correct and was never the bug: a dangling symlink genuinely cannot exfiltrate
  data. The test's assumption that `/etc/hostname` is a universally-present target was wrong.
- Fixed: `tests/test_cmd_exec_adversarial.c`'s `test_symlink_escape_now_blocked` now `mkstemp()`s its own
  ephemeral file under `/tmp` as the outside-CWD target instead of relying on any specific system path —
  guaranteed to exist and guaranteed outside CWD on every POSIX platform this project targets, and cleaned
  up (`unlink`) alongside the symlink itself at the end of the test. Verified: 69/69 assertions pass, full
  release/test/debug green on gcc and clang.
- Lesson (a second instance of the same pattern as the entry directly below in one sitting): tests that
  assume specific OS files/paths exist are themselves an unverified cross-platform claim. Prefer creating
  fixtures under a portable temp dir (`mkstemp()`) over hardcoding `/etc/whatever` when a test's actual
  intent is just "some file outside the directory I'm testing confinement against."

### 2026-09-21 — RLIMIT_AS is not enforced on macOS/Darwin — a real, previously-unknown production gap, found only by actually running CI on a real macOS runner

- Context: manually triggered `ci.yml` (via `workflow_dispatch`, immediately after discovering it had
  never run — see the entry above) to get real, on-GitHub confirmation of everything wired up this
  session. `Build & Test (macOS)` failed at `test_rlimit_cpu_actually_enforced`'s sibling,
  `test_rlimit_as_actually_enforced` — `RLIMIT_AS did NOT stop the child within 15s`.
- This is a real, previously-unknown platform gap in **production code**, not a test bug: on macOS, the
  XNU kernel does not enforce `RLIMIT_AS` the way Linux does — a child process's address space can grow
  past the limit with no effect. Confirmed specifically (not a blanket "rlimits don't work on macOS"):
  the sibling `RLIMIT_CPU` test passed on the same macOS runner in the same run, so CPU-time limits
  *are* reliably enforced there — only the address-space cap is the gap.
- Impact: `execute_command()`'s (`src/agent/cmd_exec.c`) 256 MiB `RLIMIT_AS` cap on the forked child was
  documented as "defense-in-depth" memory protection — on macOS deployments, this defense silently does
  nothing, and the parent's cooperative timeout/`SIGKILL` loop is the *only* real backstop against a
  memory-hungry child (which could still consume a lot of host memory before that timeout fires).
- Not fixed this pass (explicitly deferred, not silently dropped): a real per-platform memory watchdog
  for Darwin (e.g. a monitor thread polling `task_info()`/`proc_pidinfo` and killing the child if RSS
  exceeds a threshold) is a genuine architectural addition, not a small change. Fixed what's in scope:
  corrected the misleading "defense-in-depth" comment in `cmd_exec.c` to state the platform limitation
  explicitly, and made `test_rlimit_as_actually_enforced` skip gracefully on `__APPLE__` (matching this
  project's existing convention for environment-dependent tests) instead of burning 15s and unbounded
  real memory growth on CI to reconfirm a now-documented, known negative every run.
- Lesson (compounds the entry above): this would never have been caught by local verification alone —
  this dev environment is Linux-only, so "verified locally" for anything rlimit-related was structurally
  incapable of catching a macOS-specific kernel behavior difference. Only actually running CI on GitHub's
  real macOS runner surfaced it. Two real findings from checking actual CI status in one sitting, neither
  visible from "the commands work when I run them myself."

### 2026-09-21 — `ci.yml`'s new jobs (and the original build-and-test matrix) had never actually run on GitHub for any commit this session

- Context: after wiring golden-output regression, CMake build check, and coverage into `ci.yml`
  (2026-09-19), assumed the next push would exercise them. Checking actual GitHub Actions run history
  (via the `mcp__github__actions_list`/`actions_get` tools) while addressing a direct question about CI
  status found: `ci.yml`'s trigger is `push`/`pull_request` scoped to `branches: [master, main]` only.
  Every commit this session was pushed directly to `claude/architecture-progress-review-ahv93e` — never
  to master/main, and no PR was ever opened — so `ci.yml` (including its brand-new jobs, and the
  pre-existing build-and-test matrix) had **zero runs, ever**, on this branch. Only
  `security_audit.yml` (triggers unconditionally on `[push, pull_request]`, no branch filter) actually
  executed, and it has been green on every push (confirmed via the API for all 12 commits since this
  round of testing began).
- Fix: added `workflow_dispatch: {}` to `ci.yml`'s triggers (purely additive — the existing push/PR
  triggers are unchanged) so it can be run manually from any branch without needing a PR, then triggered
  it directly via the GitHub API to get real, on-GitHub confirmation rather than only local verification.
- Lesson: "I verified every underlying command locally" (as stated when `ci.yml` was first wired up) is
  not the same claim as "CI is green" — a workflow's trigger conditions are themselves something to
  verify, not just its step contents. Local verification of each command is real evidence the steps
  *work*, but says nothing about whether the workflow ever *runs*. Would not have been caught without
  someone explicitly asking about CI status and going to check the actual run history rather than
  assuming the pattern from `security_audit.yml`'s (unconditional) trigger generalized.

### 2026-09-19 — Closed the "PATH hijacking" known gap; verified RLIMIT_CPU/RLIMIT_AS actually work (TS-3.2/TS-3.3)

- Context: continuing down the test plan's P1 items after CI integration. TS-3.3 needed a way to prove
  `RLIMIT_CPU`/`RLIMIT_AS` (set in `execute_command()`'s forked child) are actually enforced by the OS,
  which the allow-listed commands (echo/ls/cat/pwd/uname/date/id) can never trigger themselves (none of
  them burn CPU or memory) — so `tests/test_cmd_exec_rlimits.c`'s two rlimit tests deliberately
  replicate cmd_exec.c's exact `fork()+setrlimit()+exec()` shape against a real CPU-spinning
  (`sh -c 'while :; do :; done'`) and memory-exploding (`sh -c 'a=X; while :; do a="$a$a"; done'`) child,
  white-box-testing the underlying OS mechanism rather than routing through the sandboxed allow-list.
  Both confirmed: the CPU-limited child is killed within ~1s (not left spinning), the memory-limited
  child's allocation fails cleanly at 16 MiB (not left consuming host memory).
- TS-3.2's "PATH hijacking" gap (`execvp()` searches the process's own `$PATH`, so a malicious `cat`
  placed in a directory earlier in `$PATH` than the real one would win) was fixed rather than only
  documented, following the same judgment as the symlink-escape fix a day earlier: the remedy the test
  plan itself names ("Fix = absolute-path table") is a small, contained change, not a large
  architectural one. Added `resolve_trusted_path()` (`src/agent/cmd_exec.c`) — resolves an allow-listed
  command name against a **fixed** `{/bin, /usr/bin}` list (never the inherited environment's `$PATH`)
  and execs via `execv()` on the resolved absolute path instead of `execvp()`. Verified live in
  `tests/test_cmd_exec_gaps.c`: with a malicious `cat` script prepended to `$PATH`, `execute_command()`
  still runs the real `/usr/bin/cat`, and the malicious script's side effect never happens.
- Also verified (same file): `PROJECT_ZERO_AGENT_AUTO_APPROVE=1` does not weaken `execute_command()`'s
  own policy check — confirmed structurally, since that env var is only read in `user_approval.c`, a
  layer entirely upstream of and independent from `cmd_exec.c`.
- **TOCTOU left explicitly unfixed and documented, not silently dropped**: the realpath()-based
  symlink check and the later `execv()` are not atomic. Correctly closing this needs an atomic
  open-then-check-then-exec sequence (`openat()` + `O_NOFOLLOW` + `fstat` + `fexecve()`) — a real
  restructuring of `execute_command()`'s control flow, which *is* the kind of "genuinely large
  architectural change" the bug-fix policy allows deferring, with the deferral stated explicitly (per
  policy) rather than silently skipped. Not covered by a runtime test either: reliably winning a race
  window this narrow is not something a deterministic, non-flaky unit test can prove either way.
- Verified: `test_cmd_exec_rlimits.c` (12 assertions), `test_cmd_exec_gaps.c` (6 assertions), plus all
  pre-existing `cmd_exec` tests still pass after switching `execvp`→`execv`+trusted-path-resolution.
  Full `release`/`test`/`debug` green on gcc and clang.

### 2026-09-19 — `tools/fuzz_config.py`'s "Run Core Fuzzer" CI step had been a silent no-op for an unknown period (stale binary path, swallowed the failure, exited 0 anyway)

- Context: wiring today's new test infrastructure (golden-output regression, `make test-tsan`,
  `make coverage`, the grammar differential fuzzer) into CI per
  `docs/reports/TEST_PLAN_2026-09-18.md`'s "CI integration" table. While filling
  `security_audit.yml`'s "Run Math Kernel Unit Tests" TODO stub, re-examined the adjacent "Run Core
  Fuzzer" step, which calls `tools/fuzz_config.py`.
- Found: the script hardcoded `./build/bin/ternary_engine` as the engine binary path — a name/location
  from before the project was renamed to `adaptive_ai_engine` and moved to the repo root. Confirmed by
  running it directly: `FileNotFoundError` every time, caught by an `except` clause that only printed
  "ERROR: Engine binary not found" and then fell through to normal completion (no `sys.exit(1)`, no
  exception re-raised) — so the script always exited 0 regardless. This CI step has therefore been
  reporting green while testing nothing, for as long as the binary has been named `adaptive_ai_engine`
  (i.e. probably since very early in the project, well before this session).
- Fix: made the binary path overridable via `PZ_ENGINE_BIN` (defaulting to `./adaptive_ai_engine` for
  local/Makefile-built runs; `security_audit.yml`'s own job builds via CMake into `build/project-zero`,
  so its step sets `PZ_ENGINE_BIN=./build/project-zero`), and made a missing binary a hard failure
  (`sys.exit(1)`) instead of a silently-passing print statement.
- Lesson: a `try/except FileNotFoundError` around a subprocess call is exactly the shape that turns "the
  environment isn't set up for this check" into "this check always passes" if the except branch doesn't
  itself fail loudly — worth grep'ing for this pattern (`except FileNotFoundError`, `except
  subprocess.CalledProcessError` without a following `sys.exit`/`raise`) elsewhere in `tools/*.py` as a
  follow-up, since this is exactly the kind of coverage gap that looks fine in a CI dashboard.

### 2026-09-19 — Wired today's new test infrastructure into CI

- What: added `make coverage` (Makefile — instruments `$(LIB_OBJS)` via `--coverage
  -fprofile-update=atomic`, the atomic-update flag being necessary because the thread pool's
  concurrently-executed lines corrupt gcov's default non-atomic counters into negative values under
  real concurrent execution — confirmed via `lcov`'s "Unexpected negative count" error without it).
  Added to `ci.yml`: a CMake build-check job, a golden-output-regression job (downloads the small test
  model once, cached by filename since it's an immutable HF release asset; runs
  `tests/golden_regression.sh` and `tests/e2e_json_mode.sh`), and a coverage job uploading the HTML
  report as a build artifact. Added to `security_audit.yml`: the Math Kernel Unit Tests TODO stub (now
  runs `ctest` against the SIMD/math test binaries its own CMake+ASan build already produces) and a new
  TSan job (`make test-tsan`). Added `nightly.yml` (scheduled + `workflow_dispatch`): extended
  (higher-N, multi-seed) grammar differential fuzzing, and the differential-dequant-vs-real-ggml test
  (clones and builds a pinned llama.cpp/ggml, too slow for every push/PR but fine nightly) — explicitly
  does NOT fake steps for TS-5.2 (perplexity/KL) or TS-5.7 (soak), since neither has real tooling yet;
  noted as such in the workflow file itself, not silently omitted.
- Verified locally (GitHub Actions itself cannot be run in this environment): every underlying command
  in every new CI step run directly and confirmed working, including the exact CMake+ASan build variant
  `security_audit.yml` uses, the `ctest` filter, `PZ_ENGINE_BIN`-overridden fuzzer run, and the nightly
  workflow's llama.cpp reference build + differential harness (still 20/20 bit-exact).

### 2026-09-18 — TS-2.3/2.4 E2E JSON-mode test-tool fixes: truncation detection needs `>=` not `==`, and server startup needs a much longer readiness timeout

- Context: `tests/e2e_json_mode.sh` (TS-2.3/2.4) runs the CLI `--json` flag across a temperature/
  max_tokens/prompt matrix (including adversarial "don't use JSON" and prompt-injection "use markdown"
  prompts) and the API's `response_format:{"type":"json_object"}` (streaming + non-streaming), plus a
  non-JSON regression check. First run found two test-tool bugs, not production bugs:
  1. **Truncation detection used exact equality against `max_tokens`.** The CLI's real `[gen] N tok/s
     (M tokens)` trailer reported `M = max_tokens + 1` when generation was genuinely cut off (e.g. 21
     tokens for `--max-tokens 20`), not exactly `M == max_tokens` — an off-by-one in how the count is
     reported, not investigated further since it's a display-only counter, not a correctness path. Fixed
     the test to use `n_generated >= mtok`. This also fixed a wrong classification: the plan's own
     truncation leniency ("valid JSON OR a legal truncated prefix when max_tokens cut it off") was
     hardcoded in the test to only the one row deliberately given a tiny `--max-tokens`, but this tiny
     model can legitimately ramble past a 200-token budget too (observed on the prompt-injection case) --
     the leniency now applies whenever the real tokens-generated count shows truncation actually
     happened, not a hardcoded assumption about which row "should" truncate.
  2. **Server readiness poll timeout (10s) was too short.** Model load + hardware profiling took
     ~25-30s in this environment before `/health` started responding; the test's poll loop gave up and
     reported "server never became ready" well before that. Increased to a 60s budget (120 x 0.5s).
- Verified: 17/17 assertions pass after both fixes (CLI matrix incl. truncation and adversarial/injection
  prompts, non-JSON CLI regression, API non-streaming + streaming `response_format=json_object`, API
  non-JSON regression).

### 2026-09-18 — TS-2.2 test-tool false assumption: a mid-number JSON position can legitimately be EOS-eligible; "masked until the last token" is not the right invariant

- Context: `tools/fsm_real_vocab_check.c` (TS-2.2) drives `fsm_compute_token_mask`/`fsm_advance` through
  realistic JSON documents against a real 49152-token vocab (loaded from a real GGUF's embedded
  tokenizer). First version asserted (a) `json_grammar_is_complete(&fsm.json)` directly after feeding a
  whole document, and (b) EOS stays masked at every step except the very last token. Both are wrong
  assumptions about the *test*, not bugs in `src/sampling/fsm.c`/`grammar_json.c`:
  (a) numbers have no closing delimiter of their own (documented in `grammar.h`) — a bare top-level
  number legitimately sits in a "may end here" state until `json_grammar_finalize()` is called once, so
  checking `is_complete()` without finalizing first will (correctly) report false for e.g. `"42"`.
  (b) a top-level number is a valid, complete JSON document at *every* digit boundary — mid-way through
  feeding `"-17.5"`, once `"-17"` has been fed, that prefix is already itself valid, complete JSON, so
  EOS legitimately becomes unmasked right there, not just at the end of whichever longer number string a
  test happens to pick.
- Fixed the test to check the actual invariant the plan states: EOS unmasked **iff** a trial-finalize of
  the current state is independently found complete (recomputed via a fresh scratch copy in the test
  itself, not by re-trusting the implementation's own internal calculation) — not a fixed shape assumed
  in advance. Result: 637/637 assertions pass against the real vocab (no-deadlock invariant, EOS gating,
  non-destructive scratch-copy, real-token-never-masked, multi-byte/byte-level-BPE token consistency) —
  `fsm.c`/`grammar_json.c` were correct all along; the bugs were only in the test's assumptions.
- Lesson: when a differential/property test surfaces a "failure," verify the *test's* model of the spec
  before concluding the implementation is wrong — especially for a PDA with explicit "may end here, not
  yet forced closed" states, where naive assumptions like "must still be open until the end" or
  "completeness needs no explicit finalize" are exactly the kind of subtly-wrong shortcut a test author
  (human or AI) can take without noticing.

### 2026-09-18 — JSON grammar PDA accepted leading-zero numbers ("01", "09") as valid — found by TS-2.1 differential fuzzing against `json.loads`

- Context: TS-2.1 (`tools/grammar_json_verdict.c` + `tools/fuzz_grammar_json.py`) differentially fuzzes
  `src/sampling/grammar_json.c`'s PDA against Python's `json.loads` across three generators (uniform
  random bytes, random tokens from the JSON alphabet, valid JSON mutated by 1-3 edits) plus a
  prefix-truncation asymmetry check (no prefix of valid JSON may ever go INVALID). First run (3000
  candidates/generator, seed 1234) immediately found 4 false-accepts, all leading-zero numbers: `"01"`,
  `"09"`, `[[1],[02,[3]]]`, `" 05"` — our grammar reported these as complete/valid JSON while
  `json.loads` correctly raises (RFC 8259: `int = "0" / ( digit1-9 *DIGIT )` — a leading zero must be
  the *entire* integer part).
- Root cause: `JSON_ST_VALUE`/`JSON_ST_NUM_INT_FIRST` routed digit `'0'` to the exact same state
  (`JSON_ST_NUM_INT`) as digits `'1'-'9'`, and `JSON_ST_NUM_INT` unconditionally accepts further digits
  — there was no state distinguishing "the integer part is a bare 0, no more digits allowed" from "saw
  1-9, more digits are fine".
- Impact: with `--json`/`response_format=json_object` active, the model could legally generate (never
  masked as invalid) a number like `01` inside a field value, producing output this engine calls valid
  JSON but that is not — the exact "false accept" failure class the whole feature exists to prevent.
- Fix: added a new state `JSON_ST_NUM_INT_ZERO` (`include/sampling/grammar.h`,
  `src/sampling/grammar_json.c`) entered only on a leading `'0'`; unlike `JSON_ST_NUM_INT` it rejects any
  further digit (→ `JSON_ST_INVALID`) while still accepting `.`/`e`/`E`/a terminator exactly like the
  normal integer-closing paths. Added to `json_grammar_finalize`'s number-closing switch alongside
  `JSON_ST_NUM_INT`/`JSON_ST_NUM_FRAC`/`JSON_ST_NUM_EXP` so a bare top-level `"0"` still finalizes to
  DONE correctly.
- Verified: re-ran the fuzzer (4 more seeds, 5000 candidates/generator each) — 0 disagreements across
  ~61,000 total candidates. Added a permanent regression test
  (`test_leading_zero_numbers_rejected` in `tests/test_grammar_json.c`, 12 assertions covering both the
  new rejections and non-regression of `"0"`/`"-0"`/`"0.5"`/`"0e10"`/multi-digit numbers). Confirmed
  end-to-end on a real model (SmolLM2-135M-Instruct Q8_0, `--json`): still produces correct valid JSON.
  Full `release`/`test`/`debug` green on gcc and clang.
- Lesson: this bug existed since Phase 20 (grammar-constrained JSON decoding was added this session) and
  was invisible to every hand-written unit test and every real-model manual check performed so far —
  none happened to construct a leading-zero number. This is exactly the class of bug differential
  fuzzing against a reference implementation exists to catch that example-based testing structurally
  cannot: a real reference parser enumerates the *actual* spec, not the test author's mental model of it.

### 2026-09-18 — TS-3.1 adversarial corpus found two real sandbox bugs: `execute_command()` misreported a nonzero exit code as success, and closed the documented symlink-escape gap

- Context: TS-3.1 (`tests/test_cmd_exec_adversarial.c`) table-drives the test plan's full adversarial
  argument corpus against `src/agent/cmd_exec.c` — absolute paths, home shortcuts, traversal,
  traversal look-alikes, "encoded" traversal, null/odd bytes, symlink escape, flag injection, shell
  metacharacters, argv[0] tricks.
- **Found #1 (real bug): `execute_command()` silently reported exit code 0 (success) for a command that
  actually failed.** Root cause: the read/wait loop's EOF branch (`r == 0`, meaning the child's dup'd
  stdout+stderr pipe write end closed) did `break` without ever calling `waitpid()` — pipe EOF happens
  at/around child exit but is not proof the child has already been reaped. `status` stayed at its
  declared-but-never-assigned value of `0`, and `WIFEXITED(0)`/`WEXITSTATUS(0)` decode that as "exited
  normally with code 0" — a real (and on Linux, common: fast-failing commands like `ls <bad path>`
  close their pipe and exit almost simultaneously) race that silently turns real failures into reported
  successes for any caller checking `ExecResult.exit_code`. Caught by
  `test_shell_metacharacters_are_literal`: `ls` given a literal metacharacter-laden filename correctly
  never executes anything (proving no shell exists, as intended), but `execute_command()` reported
  `exit_code == 0` for a command that (verified manually) actually exits 2. Fixed by making the EOF
  branch call a blocking `waitpid(pid, &status, 0)` before breaking, matching what the `WNOHANG`/timeout
  branches already do correctly.
- **Found #2 (documented known gap, now closed): symlink escape.** `path_arg_is_safe()` only rejects
  literal `..`/absolute/`~` text — a plain relative name that is itself a symlink pointing outside the
  CWD (e.g. `ln -s /etc/passwd escape_link; cat escape_link`) passed the lexical check untouched. This
  was flagged in the test plan as a P1 "known gap, recommend realpath() fix as follow-up" — but per the
  project's bug-fix policy (fix real bugs in the same pass unless the fix is a genuinely large
  architectural change; a `realpath()`-based prefix check is not), fixed it now rather than deferring:
  added `path_escapes_cwd_via_symlink()` (`src/agent/cmd_exec.c`), which resolves the argument with
  `realpath()` and requires the result stay within `getcwd()`'s subtree, falling back to allow (deferring
  to the existing lexical check) when the target doesn't exist so behavior for legitimate nonexistent
  relative paths is unchanged. Verified: a symlink to `/etc/hostname` is now blocked; a symlink to a file
  inside the CWD (`README.md`) is still allowed.
- Build note: `realpath()` needed `_DEFAULT_SOURCE` defined before any header on this project's strict
  `-std=c99` baseline — gcc accepted the bare `-D_POSIX_C_SOURCE=200809L` from `CFLAGS_COMMON` silently,
  clang did not (`implicit-function-declaration` error). Added `#define _DEFAULT_SOURCE` at the top of
  `cmd_exec.c` itself (matching the existing per-file `_GNU_SOURCE` pattern in `http_server.c`), not a
  Makefile per-file override, since it's needed regardless of which TU includes the function. Reinforces
  the existing "verify release/test/debug for both gcc and clang" rule — this would have shipped broken
  on clang-only CI otherwise.
- Verified: `tests/test_cmd_exec_adversarial.c` 69/69, `tests/test_cmd_exec.c` 22/22, full
  `release`/`test`/`debug` green, gcc and clang.

### 2026-09-18 — `ThreadPool.shutdown` was a plain `bool` read outside the mutex in the worker spin-wait fast path — a real data race, found by adding `make test-tsan` (TS-5.3)

- Context: TS-5.3 of the test plan called for adding TSan (previously missing — only ASan/UBSan ran)
  and running it against the thread pool, parallel matmul, and API server concurrency surfaces. Added
  `make test-tsan` (`Makefile`) — rebuilds `$(LIB_OBJS)` under `-fsanitize=thread` via the same
  `ensure_variant` stamp added earlier today, then links `audit_threadpool_stress`, `test_threading`,
  `test_api_server`, `test_q4k_x8_matmul`, and `test_q2_0_matmul` directly with `CFLAGS_TSAN` (the
  generic `build/tests/%` rule hardcodes `CFLAGS_DEBUG`/ASan, which cannot be linked into a TSan binary).
- Found: TSan immediately reported 9 warnings, all the same race — `threadpool_destroy()`
  (`src/threading/thread_pool.c:348`) writes `tp->shutdown = true` under `tp->mutex`, but
  `worker_entry()`'s lock-free spin-wait fast path (line 122, `if (tp->shutdown) return NULL;`) reads
  it with no lock and no atomic — a genuine data race under the C11/pthread memory model, not just a
  TSan false positive. `shutdown` was a plain `bool` even though the struct already uses `stdatomic.h`
  for `spin_epoch`/`spin_claimed`/`spin_remaining` right next to it.
- Why this matters beyond "TSan complains": an unsynchronized read that an optimizing compiler is free
  to treat as invariant across loop iterations (nothing tells it the value can change from another
  thread) can be hoisted out of the spin loop entirely — the textbook mechanism for a worker thread
  spinning forever after shutdown, i.e. `threadpool_destroy()` hanging in `pthread_join`. Not observed
  as an actual hang in this session (x86 TSO and the surrounding `spin_epoch` atomic loads likely mask
  it in practice), but it is undefined behavior, not just benign in principle — exactly the class of bug
  ASan/UBSan cannot see (both are silent on pure data races with no memory-safety violation), which is
  the whole reason TSan was flagged **P0** in the test plan.
- Fix: changed `shutdown` to `atomic_bool` in `include/threading/thread_pool.h` and every read/write
  site in `thread_pool.c` to `atomic_load_explicit`/`atomic_store_explicit` (acquire/release, matching
  the existing convention for the pool's other atomics) — preserves the deliberate lock-free spin
  fast-path design (no new mutex acquisition added to the hot path), just makes the flag itself safe to
  race on. Re-ran `make test-tsan`: 0 warnings, all test binaries green, gcc and clang. Full
  `release`/`test`/`debug` also green on both compilers after the fix.
- Lesson: a struct that mixes plain fields with `stdatomic.h` fields for the same synchronization
  purpose (here: gating a lock-free spin loop) is a strong signal to check every plain field the hot
  path reads without the mutex — `spin_epoch` got the atomic treatment, `shutdown` didn't, for no
  principled reason. TSan is the only sanitizer that would have caught this; it was genuinely missing
  from this project's toolchain before today.

### 2026-09-18 — `make debug` after `make release` silently linked stale, non-instrumented objects (zero ASan/UBSan symbols) despite exit 0

- Context: executing the full test plan (`docs/reports/TEST_PLAN_2026-09-18.md`), ran the project's own
  documented build sequence verbatim: `make release CC=gcc && make test CC=gcc && make debug CC=gcc`.
- Root cause: `build/%.o` is the same output path regardless of which CFLAGS variant produced it,and
  Make's implicit rule only checks file mtimes, not which flags built the file. `release:`/`debug:`/
  `dist:` each recursively invoke `$(MAKE) CFLAGS="..." all`, but nothing forced a rebuild when the
  variant changed — after `make release`, every `build/**/*.o` was newer than its `.c` source, so
  `make debug` saw "up to date" and skipped recompilation entirely for files already built, silently
  linking `-O3 -DNDEBUG` (no `-fsanitize`) objects into what was supposed to be the ASan/UBSan debug
  binary. Confirmed empirically: `nm adaptive_ai_engine | grep -c asan` was **0** after this exact
  sequence, despite `make debug` exiting 0 and printing nothing unusual — the failure is silent, not a
  build error.
- Impact: this directly contradicts the "Keep ASan/UBSan green" rule — anyone following the documented
  build sequence got a debug binary that never actually asserted anything the sanitizers catch, with no
  indication anything was wrong. (`make test`'s own test binaries are unaffected — they hardcode
  `CFLAGS_DEBUG` for the `tests/*.c` driver file itself regardless of the ambient `CFLAGS`, though they
  do intentionally link against whatever `$(LIB_OBJS)` are already present, by design.)
- Fix (`Makefile`): added a `build/.variant` stamp file and an `ensure_variant` macro that `release:`,
  `debug:`, and `dist:` each call before recursing — if the stamp disagrees with the target variant, it
  does `rm -rf build $(TARGET)` first, forcing a clean rebuild under the correct flags. Verified: fresh
  `make release && make debug` now correctly detects the switch, prints "Build variant changed
  (release -> debug); removing stale objects...", and the resulting binary has 65 (gcc) / 688 (clang)
  ASan/UBSan symbols. `pgo-generate`/`pgo-build` were already safe (they call `$(MAKE) clean`
  unconditionally); `test:` was left unguarded since the documented order always runs it right after
  `release` with matching default CFLAGS, which is correct by construction.
- Lesson: never trust an "up to date, nothing to do" from Make across a CFLAGS-variant switch in a
  shared `build/` tree without a flag-fingerprint or separate per-variant output directories; verify
  sanitizer builds by checking for the runtime symbols (`nm | grep asan`), not just a clean exit code.

### 2026-09-18 — IQ4_NL dequant used the wrong nibble-packing layout (interleaved-pair instead of ggml's split-half) — root cause of part of the 2026-09-17 open bug, found via real differential testing against ggml

- Context: TS-1.1 of the test plan — built a real llama.cpp/ggml reference (pinned commit
  `4fea119de30f6a923992780f6fd5ccb0bee5d47d`) and wrote `tools/difftest_dequant.c`, which quantizes a
  deterministic pseudo-random tensor with ggml's own `ggml_quantize_chunk()`, then dequantizes the exact
  same bytes with ggml's real `dequantize_row_<type>()` (not a reimplementation — the actual linked
  upstream function) and with this repo's `gguf_dequant_<type>()`, asserting bit-exact equality.
- Result: 19/20 types were bit-exact on the first run. `IQ4_NL` was not: **3571 of 4096 elements
  differed**, max abs diff 7.95 — far beyond rounding noise, indicating a structural (permutation) bug,
  not a scale/sign error.
- Root cause: `gguf_dequant_iq4_nl()` (`src/core/gguf_quant.c`) packed the two 4-bit nibbles per byte as
  an **interleaved pair** — `dst[2i] = low(qs[i])`, `dst[2i+1] = high(qs[i])` — copied from the Q4_0/Q4_1
  pattern. ggml's actual `dequantize_row_iq4_nl` (`ggml-quants.c`) uses a **split-half** layout instead:
  for `j` in `[0,16)`, `y[j] = low(qs[j])` and `y[j+16] = high(qs[j])` — the low nibbles of all 16 bytes
  fill the first half of the 32-element block, the high nibbles fill the second half. This repo's own
  `gguf_dequant_iq4_xs()` (added this session, Phase 37.12) already used the correct split-half layout
  for the *same* `kvalues_iq4nl` codebook — it was verified correct by the same differential test — so
  the bug was specific to the older, previously-untested `IQ4_NL` path, not the packing rule itself.
  Fixed by matching IQ4_XS's (and ggml's) split-half indexing.
- Verified: re-ran `tools/difftest_dequant.c` after the fix — 20/20 types bit-exact, including IQ4_NL.
  Added a permanent ground-truth regression test (`test_iq4_nl_single_block` in
  `tests/test_gguf_quant_new_formats.c`) encoding this exact scenario so a future edit can't reintroduce
  it silently. Full `make test`/`make debug` (gcc and clang) all green after the fix — see the entry
  above for an unrelated build-system issue hit along the way.
- **Relation to the 2026-09-17 open bug** (immediately below): this is a confirmed, real, structural bug
  in exactly the format (`IQ4_NL`) that dominates the weights of both `Q3_K_S` and `IQ4_XS` GGUF files in
  that investigation, and a wrong-element-permutation bug is a far more plausible cause of
  context-independent repeating-token garbage than the "attention collapse" hypothesis that entry
  flagged as leading. However, that entry's own verification claimed "bit-exact correct... verified...
  via a Python reimplementation" for IQ4_NL specifically and did not catch this — almost certainly because
  a from-scratch reimplementation "from reading the source" and the engine code under test can share the
  exact same misreading of a spec (both assume the more common interleaved-pair layout because that's
  what Q4_0/Q4_1 use). **Lesson: differential-test against the actual upstream binary/library, not a
  reimplementation-from-reading-source — two independent readings of the same spec can still make the
  same mistake, but a real linked reference implementation cannot.** This does not by itself close the
  2026-09-17 bug (IQ4_XS's own dequant was already independently confirmed correct by this same
  differential test, and Q3_K's dequant does not use `kvalues_iq4nl`/this code path at all, so at least
  part of that entry's degenerate-output symptom must have a different or additional cause) — re-running
  that investigation's real-model repro with this fix applied is the next step (test plan TS-4).

### 2026-09-17 — [CLOSED 2026-09-18 — see the IQ4_NL entry above] Dense "llama"-arch models with IQ4_NL/IQ4_XS/Q3_K weights produce degenerate repeating-token output — dequant math proven correct, root cause still unknown

> **Resolution (2026-09-18):** root cause was the IQ4_NL nibble-packing bug documented in the entry
> directly above (interleaved-pair instead of ggml's split-half layout). Re-ran this exact repro
> (`bartowski/SmolLM2-135M-Instruct-GGUF`, Q3_K_S and IQ4_XS, `--temperature 0`, same prompts) after the
> fix: both now produce fully coherent output — "The capital of France is Paris." and a correct,
> non-repeating 40-token continuation on the DNA prompt for both files. This closes the bug completely;
> item 5 below (the ~3x Q/K magnitude drop) was a downstream symptom of the same permutation bug, not a
> separate attention-scale issue, and the "not yet checked" list below is now moot. The original
> investigation's IQ4_NL "verified bit-exact correct via Python reimplementation" claim (item 1 below)
> was wrong — see the entry above for why a reimplementation-from-reading-source can share the same
> misreading as the code it's checking.


- Context: Phase 37 (GGUF universal quant compatibility) added Q4_1/Q8_1/Q8_K/IQ2-family/IQ3-family/
  IQ1-family/IQ4_XS dequant support this session. Per the user's explicit instruction to test every
  substep against real downloaded models (not just synthetic fixtures), downloaded
  `bartowski/SmolLM2-135M-Instruct-GGUF`'s Q8_0, Q4_0, Q3_K_S, and IQ4_XS variants and ran each through
  `./adaptive_ai_engine`.
- Symptom: Q8_0 and Q4_0 produce correct output ("The capital of France is Paris."). Q3_K_S and IQ4_XS
  (both of which use `IQ4_NL` for the overwhelming majority of per-layer weights — attn_q/k/v/output,
  ffn_gate/ffn_up — with only `ffn_down` differing between them) produce degenerate, context-independent
  repeating-token output (e.g. `"1 ( ( ( ( ( ( ( ("`) regardless of prompt content or chat-template
  formatting. Same behavior with `--temperature 0` (greedy) and with a manually chat-formatted prompt
  (though note: the engine auto-wraps every prompt in the GGUF's `tokenizer.chat_template` already —
  manually adding `<|im_start|>` tags double-wraps it, a real gotcha for future testing, but not the
  cause here since it reproduces either way).
- **What was ruled out, with evidence** (this is the useful part — do not re-litigate these):
  1. **Dequantization math for Q3_K, IQ4_NL, and IQ4_XS is bit-exact correct.** Verified by extracting
     real tensor bytes from the downloaded files via the official `gguf` Python package, independently
     reimplementing each format's algorithm from llama.cpp's actual `ggml-quants.c`/`ggml-common.h`
     source (fetched fresh from upstream, not from memory), and comparing against a standalone C
     harness calling this repo's `gguf_dequant_q3_k`/`gguf_dequant_iq4_nl`/`gguf_dequant_iq4_xs`
     directly. Checked at block 0, a middle block, and the last block of full-size real tensors
     (`blk.0.ffn_down.weight`, `blk.0.attn_q.weight`) — exact match every time, including after finding
     and fixing a bug in the verification script itself (an `m` sign-mask variable that needs to persist
     across Q3_K's two 128-element outer-loop halves, not reset per-half — a transcription slip in the
     *test*, not the engine code).
  2. **Aggregate value distributions match Q8_0's ground truth.** Full-tensor mean/stddev/min/max for
     `blk.0.attn_q.weight` dequantized from IQ4_NL vs from the near-lossless Q8_0 file: mean ±0.00003,
     std 0.282 vs 0.283, min/max within 0.02 of each other — statistically indistinguishable.
  3. **The loading/dispatch pipeline is structurally identical regardless of quant type.** Q3_K, IQ4_NL,
     IQ4_XS, Q4_0, and Q8_0 all lack a type-specific fast path in `LOAD_PROJ` (only `Q4_K` gets one) —
     all five hit the same generic `tensor_to_f32()` dequant-to-heap-F32 fallback, get tagged
     `WEIGHT_TYPE_F32`, and are consumed by the identical `parallel_matmul_float32` call in
     `tn_dense_matmul_dispatch()`. No format-specific branch exists downstream that could explain the
     divergence structurally.
  4. **Not a metadata/config/tokenizer difference.** All four downloaded files share the same 37
     metadata KV entries (only `general.file_type`, a cosmetic int, differs), identical `llama.*` config
     values, identical tokenizer/chat-template, identical tied-embedding structure (no separate
     `output.weight` tensor in any of them).
  5. **A real, measurable signal that IS NOT YET EXPLAINED:** with identical `s->xb` input (verified
     bit-identical at layer 0 across models, as expected since `token_embd.weight` is Q8_0 in all four
     files), the resulting `Q`/`K` projections are ~3x smaller in max magnitude for the IQ4_NL/IQ4_XS
     model than for Q8_0 at every prompt position checked (e.g. pos=0: q_max 2.84 vs 8.23). This is
     larger than expected for imatrix-calibrated 4-bit quantization (which is specifically designed to
     preserve output-level fidelity, not just per-weight accuracy) and is the most promising lead for
     whoever picks this up next — but a magnitude drop alone is a plausible non-bug explanation too
     (uncorrelated per-weight quantization noise partially cancels in a 576-element dot product), so it
     is not confirmed as the root cause, only flagged as the most concrete remaining thread.
- **Explicitly not yet checked** (the next steps for whoever continues this): the actual attention
  softmax/score distribution (does it become abnormally flat/uniform, which would explain
  context-independent output — this is the leading hypothesis but wasn't directly measured); whether the
  same degradation reproduces on a *larger* model (would point away from "tiny 135M model is just
  fragile" and toward a real bug); whether it reproduces with `llama.cpp` itself on the same file (the
  one test that would definitively separate "our engine has a bug" from "this specific quantization is
  genuinely this lossy for this specific tiny model" — not attempted this session, llama.cpp isn't built
  in this environment).
- Why this is being logged as OPEN rather than fixed or silently deferred: per the project's bug-fix
  policy, a real, user-impacting bug (this is likely the single most common real-world scenario — a
  small IQ4_NL-quantized GGUF someone downloads from HuggingFace) should either be fixed or explicitly
  flagged, never silently dropped. Root cause eluded a thorough single-session investigation (dequant
  math, pipeline structure, and metadata are all cleared); flagging for a dedicated follow-up rather than
  continuing to consume this session's remaining budget chasing it. The Phase 37 dequant *format support*
  itself (the actual deliverable — loading such files without an "unsupported quant type" error) works
  and is verified correct; it is specifically output *quality* for this mixed-precision combination that
  is broken.

- Context: GitHub issue #32 (jpsoto) — Qwen3-30B-A3B-Q4_K_M.gguf failed to load. First root cause (missing
  `qwen3moe` GGUF architecture support) was fixed and verified (commit `6480ef8`, "fixes #32"). jpsoto then
  re-tested: the loader now worked, but the process **segfaulted right after "[4/4] Ready."** The repo
  owner correctly diagnosed the real cause as a likely OOM (the `qwen3moe` path allocates a full-40960-token
  F32 KV cache with no quantized-KV strategy wired in) and posted: "I'll push a commit to properly clamp
  the max context length for the `qwen3moe` path when memory is constrained." **No follow-up commit
  actually implementing that clamp was ever pushed** — the issue sat with an unfulfilled promise as its
  last comment for 6 days.
- When asked "did we fix this?", investigated instead of trusting the comment thread's implied resolution.
  Found: `select_kv_strategy()` (`src/kv_cache/kv_strategy.c`) already has a generic RAM-based safety cap
  (present since the initial commit, not new) that reduces `max_seq_len` if the resulting F32 KV cache
  would exceed 60% of free RAM — but it computes per-token cost using `config_head_dim(cfg)` ==
  `cfg->dim / cfg->n_heads`, a **naive formula that is wrong for qwen35-hybrid and qwen3moe**, whose real
  per-head KV dimension comes from GGUF's `attention.key_length` and is stored in `MoEConfig.attn_head_dim`
  — a struct `select_kv_strategy()` doesn't even take as a parameter, so it structurally cannot see the
  real value. For Qwen3-30B-A3B specifically: naive head_dim = 2048/32 = 64, real head_dim = 128 — the
  safety cap **underestimates true KV cache cost by exactly 2x**, so it under-clamps `max_seq_len`,
  allowing an allocation up to 2x the intended 60%-of-RAM budget. This is very likely the actual, still-live
  cause of jpsoto's segfault — the "fix" the owner promised was never implemented, and the pre-existing
  generic safety net doesn't cover this architecture family at all.
- Fixed: added a third parameter `const MoEConfig *mc` to `select_kv_strategy()`; when
  `mc->attn_head_dim > 0` (qwen35/qwen3moe), the safety cap uses that instead of `config_head_dim(cfg)`.
  MLA (`mc->has_mla`) was deliberately left on the naive formula — its real cache is a much smaller
  low-rank latent (see `mla_run_state.c`: `max_seq_len * qk_rope_head_dim` per layer, no `n_kv_heads`
  multiplier at all), so the naive formula *overestimates* MLA's cost and over-clamps (conservative, not
  unsafe) — a real fix there needs MLA-specific accounting and is flagged as a separate follow-up rather
  than attempted here, per the project's bug-fix policy carve-out for genuinely different architectural
  shapes.
- Verification: new `tests/test_strategy_moe_head_dim_safety_cap` (`tests/test_kv_cache.c`) models the
  exact reported scenario (dim=2048, n_heads=32, n_kv_heads=4, n_layers=48, seq_len=40960, real
  head_dim=128) at a RAM level (8.5 GB) where the bug is real: confirms the **pre-fix** behavior would
  leave `max_seq_len` unclamped at 40960 (an allocation that provably exceeds the 60% budget, proving this
  is a genuine reproduction of the bug, not a contrived number) and the **fixed** behavior clamps to a
  `max_seq_len` whose real (head_dim=128) KV cache genuinely fits the budget. 126/126 assertions passing
  (all of `test_kv_cache.c`, not just the new test). Full `make release/test/debug` green on gcc and clang,
  plus a clean CMake build. Could not verify against the actual 18-19GB `Qwen3-30B-A3B-Q4_K_M.gguf` file
  (same constraint the original loader fix commit already documented — this sandbox can't fit that download
  alongside the build) — the unit test is the practical substitute, modeling the real file's actual
  dimensions rather than arbitrary numbers.
- Prevention rule: a comment promising a specific fix ("I'll push a commit...") is not evidence the fix
  landed — check the actual commit history, not the comment thread's implied resolution, before answering
  "is this fixed" with anything but a verified yes or no. This is the same class of lesson as trusting
  CPUID over execution-verification (documented elsewhere in this file): trust what the code does, not
  what a person (including this assistant, in an earlier promise) said it would do.
- **Follow-up correction (same day):** re-read jpsoto's actual crash log before claiming this was "very
  likely the cause" and the arithmetic doesn't support it. jpsoto's report shows **94.7 GB free RAM**
  (`Free RAM: 94661 MiB` / `94747 MiB` across their two runs). At that free-RAM level the safety-cap budget
  is `0.6 * 94.7 GB` = 56.8 GB, while the *real* (head_dim=128) KV cache at 40960 ctx is only ~8.05 GB and
  even the *buggy* naive (head_dim=64) cache is only ~4.03 GB — the safety cap never engages either way on
  jpsoto's actual machine, so this fix, while a genuine bug worth keeping fixed (it's real and live on any
  RAM-constrained host), **is not what caused jpsoto's segfault**. Also re-checked *where* the crash happens:
  jpsoto's log prints `[4/4] Ready.` (i.e. RunState/KV-cache allocation already succeeded) immediately before
  `Segmentation fault` — so the owner's OOM-during-allocation theory doesn't fit either; the crash is
  somewhere in the actual forward pass (`generate()` → `transformer_forward()` → per-layer
  `qwen3moe_attention_forward()` + `moe_ffn_forward()`), not allocation.
  - Traced the forward path by hand (attention buffer sizing, MoE router/expert-pointer stride math,
    `parallel_matmul_q4k_batch{,_preq}`'s row/expert indexing) — nothing structurally wrong found by
    inspection.
  - `tests/test_gguf_loader_qwen3moe.c`'s existing coverage builds all expert tensors as **F32**, so it
    never exercised `moe_ffn_forward()`'s batched Q4_K dispatch (`moe_ffn.c`, gated on
    `w->expert_w13_quant_type == GGUF_TYPE_Q4_K`) — the exact path a real Q4_K_M GGUF (the only format
    anyone has reported using) takes. That path had **zero** test coverage. Added
    `test_moe_ffn_q4k_batched_path`: a synthetic `qwen3moe` fixture with real Q4_K-encoded expert tensors
    (128 experts, top-8, using the same block encoder as `test_q4k_matmul.c`) run through 4 forward passes
    with a real 8-thread `ThreadPool` (not `tp=NULL` — the original test's silent gap: `tp=NULL` runs the
    batch task inline in one `[0,k*d)` call, never exercising `threadpool_dispatch()`'s chunked
    start/end ranges the real 9-thread run actually takes). Passes clean under ASan/UBSan on both compilers
    — rules out a broad class of suspects (indexing, buffer sizing, threading) in that specific path at the
    scale tested, but does not prove the real 48-layer/151936-vocab/17GB-resident model is bug-free at full
    scale, and does not reproduce jpsoto's crash.
  - Status, stated plainly: the RAM-safety-cap head_dim fix is real and committed, but issue #32's actual
    segfault is still **unexplained**. Told the user this directly rather than repeating the earlier
    overclaim. Next real lead: get an actual stack trace from jpsoto (`ulimit -c unlimited` + `gdb --batch
    -ex bt <binary> core`, or run under `gdb -ex run -ex bt --args adaptive_ai_engine ...`) — guessing
    further without one risks more of the same wasted-cycle pattern this entry is already about.
  - Prevention rule (compounding the one above): before telling a user or a GitHub thread "this is very
    likely the cause," redo the arithmetic against the *actual numbers in their report* (their free-RAM
    figure, not an assumed low-RAM scenario) and check *where in the log* the crash actually happens. A
    fix can be real, tested, and completely beside the point for the specific report that prompted it.

### 2026-07-31 — Attempt 6: a byte-exact port of llama.cpp's ACTUAL repack + multi-row GEMV kernel (block_q4_Kx8 / ggml_gemv_q4_K_8x8_q8_K), rigorously verified correct, measured statistically indistinguishable from the single-row baseline — the most conclusive negative result of the investigation

- Context: after attempt 5 (below), the user was shown the full 5-attempt status and explicitly said
  "Do it" in response to being asked whether to pursue llama.cpp's real combined technique (repack +
  multi-accumulator together, not either alone — the two things every prior attempt had tried only
  one of). This entry is that attempt.
- What was tried: cloned llama.cpp's actual source (`ggml/src/ggml-cpu/repack.cpp`,
  `ggml/src/ggml-cpu/arch/x86/repack.cpp`, already available locally from the earlier RCA) and
  **transcribed it byte-exact**, not re-derived from first principles:
  - `TnQ4KX8Block` — exact port of `block_q4_Kx8` (d[8]+dmin[8]+scales[96]+qs[1024], 1152 bytes for
    8 rows' worth of one 256-column super-block).
  - `tn_q4k_repack_x8()` — exact port of `make_block_q4_Kx8(..., blck_size_interleave=8)`: interleaves
    8 rows' qs bytes into 16 column-groups of (8 rows x 8 bytes), and transposes the packed 6-bit
    scale/min format from "8 sub-blocks for 1 row" to "1 sub-block for 8 rows" (same bit-packing
    formula, reused for a transposed meaning — confirmed by reading llama.cpp's own repack code, not
    guessed).
  - `gemv8_q4k_x8_q8k()` — exact port of `ggml_gemv_q4_K_8x8_q8_K`'s AVX2 body: computes 8 output
    rows' partial products **within a single `__m256i` register** via `_mm256_blend_epi32` +
    `_mm256_shuffle_epi32` tricks against ONE broadcast activation load — genuine SIMD-LANE
    parallelism across output rows, not just independent accumulator chains (what attempt 5 tried
    and which is a materially weaker technique). This is the piece that was never actually
    attempted before this session: attempt 3 (grouped8) did the repack without this; attempt 5 did
    independent accumulators without the repack; this does both, matching llama.cpp exactly.
  - A from-scratch scalar fallback (`#else` branch, for non-AVX2/ARM builds) — de-interleaves and
    computes the standard formula per row; NOT a port (llama.cpp's own generic fallback wasn't read),
    written independently and verified against the same reference.
- Verification (given this is the highest-risk correctness surface added all session — dozens of
  blend/shuffle/permute intrinsics transcribed by hand, where a single wrong byte offset produces
  silently-wrong, not crashing, output):
  - New `tests/test_q4k_x8_matmul.c`: repack + GEMV round-trip compared against the SAME independent
    scalar reference formula `test_q4k_matmul.c` uses for the single-row kernel, across 5 cases
    (1-2 super-blocks, 1-2 groups of 8 rows, and the real attn/ffn dimensions). **56/56 assertions
    passed on the first real run** (both the AVX2 path, and the scalar fallback verified separately
    by compiling with `-U__AVX2__` to force it) — not a coincidence given the transcription's
    complexity; genuine correctness.
  - Manually inspected actual output values (not just pass/fail) to rule out a trivial "both sides
    compute zero" false pass — real, varied, non-zero floats matching to float32 precision (e.g.
    `out=-366.411560 ref=-366.411682`).
  - Wired into the real load/inference path: `LOAD_PROJ` macro in `gguf_loader.c` (the generic dense
    loader, Qwen3-8B's actual code path) now repacks any Q4_K projection whose output row count is a
    multiple of 8 (true for all of Qwen3-8B's projections: dim=4096, kv_dim=1024, hidden_dim=12288)
    into `WEIGHT_TYPE_Q4K_X8` at load time — once, not per-token. `attention.c`/`ffn.c`'s existing
    quantize-once-reuse branch (from the earlier redundant-quant bug fix) was extended to cover this
    new type via a shared `tn_is_q4k_family()` / `tn_dense_matmul_dispatch_preq()` helper. Full
    `make release/test/debug` green on gcc **and** clang, plus a from-scratch CMake configure+build
    (the project's second, audit-CI build system) — all four combinations clean, zero warnings.
  - Real generation: output stayed coherent (readable English reasoning-model text, not garbage) —
    strong end-to-end correctness signal beyond the unit tests.
- Result: **2.60 and 2.76 tok/s** across two clean runs with the x8 kernel active — statistically
  indistinguishable from this session's single-row baseline range (2.51-2.72 tok/s across multiple
  runs). A same-session controlled A/B (x8 vs. the identical binary with only `gguf_loader.c`'s
  x8-selection stashed out, forcing the single-row path) measured 2.27 tok/s for the baseline side —
  but that run showed anomalously elevated `sys`/wall-clock time (a container restart had just
  occurred), so it is not trusted as clean signal, not counted as evidence either way. Taking the
  full set of numbers gathered this session at face value: x8 never regressed (unlike attempts 2
  and 5, which showed clean, repeated, large regressions well outside this host's noise floor), but
  it also never showed a clear win — the two distributions overlap.
- Root cause / interpretation: this is the most informative result of the whole investigation,
  precisely because it is not a coding mistake — the kernel is a verified byte-exact match of
  llama.cpp's own production code. If reproducing their kernel exactly doesn't reproduce their
  speed, the gap is very unlikely to be explained by GEMV-kernel micro-efficiency at all (ruling out
  the RCA's original working hypothesis, which itself was inferred from a single, possibly-noisy
  `TN_PROFILE=1` bandwidth-utilization reading on this same volatile host). More likely explanations,
  none yet tested: (a) this environment's virtualized memory subsystem behaves differently under
  llama.cpp's actual compiled binary vs. this one for reasons unrelated to the GEMV kernel (different
  compiler, different link-time layout, different allocator behavior for the ~5GB weight mmap);
  (b) the original bandwidth-utilization profiling reading itself was not reliable enough to found an
  RCA on, given this host's now well-documented 20-40%+ run-to-run noise; (c) llama.cpp has additional
  optimizations elsewhere in its pipeline (not just this one matmul) that compound to the observed
  gap. None of these were tested this session.
- Disposition: **kept**, not reverted — unlike VNNI (attempt 2) and both multi-row variants
  (attempt 5), which showed clean, reproducible, large regressions and were reverted per the
  project's evidence-based revert discipline, x8 showed no such regression in any run. It is real,
  tested, working infrastructure implementing a well-documented external technique correctly; reverting
  verified-correct, non-harmful code solely because it didn't prove a win on one noisy host would
  discard genuine engineering value. This is a judgment call, not a mechanical application of the
  revert-on-evidence rule (which is about reverting *harm*, not reverting *unproven benefit*) — flagged
  explicitly here rather than applied silently either way.
- Updated overall status (6 attempts across this investigation): prefetch (neutral), VNNI (regression,
  reverted), grouped8 repack-only (neutral, reverted), redundant-quant bug fix (real bug, kept,
  performance-neutral), independent-accumulator-only at 4-row and 2-row (regressions, reverted),
  combined repack+multi-accumulator byte-exact port (correct, kept, performance-inconclusive on this
  host). pz remains at ~2.5-2.7 tok/s vs. llama.cpp's 4.0-4.8 on this file/host. The gap is real,
  thoroughly investigated from six independent angles, and not closed — the evidence now points away
  from "our GEMV kernel is worse" (directly falsified by this attempt) and toward something broader
  in the pipeline or environment that this session did not have the tooling (no `perf`/`vtune`) or a
  stable-enough host to isolate.

### 2026-07-31 — Attempt 5: a genuine multi-row interleaved Q4_K kernel (not a repack — real shared-load + independent-accumulator compute), tried at 4-row and 2-row granularity, both measured SLOWER than the single-row baseline, and reverted

- Context: continuation of the same-day RCA (see the two entries below). The user explicitly asked
  to keep going ("Fix it") after being shown the 4-attempt status (prefetch/VNNI/grouped8/
  redundant-quant-fix, none of which closed the gap) and the RCA conclusion that llama.cpp's real
  advantage is architectural — multi-row GEMV with independent per-row accumulator chains, not a
  better instruction choice or a memory-layout trick alone (the grouped8 attempt proved layout
  alone isn't it).
- What was tried: `dot_q4k_4rows_q8k()` — a genuinely different kernel from grouped8, NOT a repack.
  Each row keeps its original memory location; the loop structure changes instead: the Q8K
  activation registers (bsums + 4 groups × lo/hi) are loaded ONCE per block and reused across all 4
  rows (vs. reloaded fresh per row), and each row accumulates into its own independent
  `__m256`/`__m128` accumulator instead of one shared accumulator — real multi-chain ILP, matching
  what llama.cpp's repacked kernels actually exploit architecturally (confirmed by reading their
  source, not guessed).
- Result (4-row): **2.00 tok/s — worse than the 2.49-2.65 baseline.** Disassembly showed real stack
  spills (`vmovaps %xmmN, N(%rsp)`) even on this AVX-512VL host's 32 available YMM registers: 8
  shared activation registers + 4 rows × ~8 per-row temporaries (scale/q4/p16 pairs) + 8 accumulator
  registers exceeds even a 32-register budget once the compiler tries to schedule multiple
  row-macro invocations concurrently for ILP.
- Scaled back to `dot_q4k_2rows_q8k()` (2 rows instead of 4, halving live-range pressure).
  Disassembly confirmed much less spilling (only the small 128-bit min-correction accumulators
  spilled, not the main 256-bit accumulators). Correctness verified (`tests/test_q4k_matmul.c`
  extended with an odd-`d` case to exercise the 2-row kernel's single-row remainder tail; 41/41
  passing, gcc+clang, full release/test/debug). Result: **2.19 tok/s — still worse than baseline.**
- To rule out host-noise-across-session confounds (this host's DRAM bandwidth reading had drifted
  from 32.8 to 36.8 GB/s across the session), ran a clean **same-session, back-to-back A/B**:
  single-row baseline (current pushed code) **2.72 tok/s** → 2-row **2.19 tok/s** → 4-row **2.00
  tok/s**, all three runs within ~15 minutes of each other on the same host state. This is a clean
  monotonic regression (more interleaving = worse), not noise scatter — noise on this host has
  previously been documented as bidirectional around a baseline, not a consistent one-directional
  slope across 3 back-to-back runs.
- Root cause (why the architecturally-correct idea still lost here): the *theory* — shared
  activation loads + independent accumulator chains — is exactly what llama.cpp's kernels do and
  is a real, defensible mechanism for a speedup. But this implementation realized it via
  macro-duplicated per-row code inside a shared block loop, and the compiler's actual codegen for
  that structure spent more on register pressure/spill traffic and probably worse instruction
  scheduling than it saved on the activation-reload elimination — a case where the *right idea*,
  implemented via straightforward "duplicate the row macro N times," is not sufficient; matching
  llama.cpp's actual win likely requires either genuinely restructuring around a repacked (grouped8-
  style) memory layout **together with** this multi-accumulator technique (neither alone has
  worked; llama.cpp uses both simultaneously), hand-written assembly / compiler-intrinsics tuned
  for this exact register file, or profiling tools this environment doesn't have (no perf/vtune) to
  see the actual bottleneck instead of reasoning from disassembly alone.
- Reverted via `git stash push -- src/math/matmul_q4k.c tests/test_q4k_matmul.c` (drop, not pop) —
  working tree verified clean and matching the last pushed commit (`4861013`) both before and after.
- Updated conclusion (6 attempts total now: prefetch neutral, VNNI regression/reverted, grouped8
  neutral/reverted, redundant-quant-fix real-but-neutral/kept, 4-row multi-row regression/reverted,
  2-row multi-row regression/reverted): every attempt that has actually changed instruction-level
  behavior around the existing kernel — VNNI, both grouped8 and both multi-row variants — has made
  things worse, not better, on this specific host. Only attempts that left the hot loop's compiled
  instruction stream unchanged (prefetch, the quantize-once bug fix) were neutral. This is now a
  strong, repeated signal that this host/compiler combination does not reward the kinds of kernel
  restructuring that work in llama.cpp's own (differently-tuned, differently-built) binary, and that
  closing the gap for real likely needs the *combined* repack+multi-accumulator design (untried) on
  a less noisy host with real profiling tools — a materially larger effort than anything attempted
  in this session, flagged explicitly rather than guessed at further.

### 2026-07-31 — Two more Q4_K throughput attempts on Qwen3-8B: a row-batched "grouped8" repack (reverted, no improvement) and a real redundant-quantization bug fix (kept, verified, but performance-neutral)

- Context: continuation of the same-day RCA below. After the VNNI revert, two more angles were
  tried against the same 1.6-1.9x pz-vs-llama.cpp gap on Qwen3-8B-Q4_K_M.
- **Attempt 3 — row-batched "grouped8" Q4_K repack (reverted).** Hypothesis: llama.cpp's real
  advantage is its `repack.cpp` interleaved `block_q4_Kx8` format + matching multi-row
  `ggml_gemv_q4_K_8x8_q8_K` kernel, so repacking pz's Q4_K rows into an 8-row-interleaved memory
  layout (`tn_q4k_repack_grouped8`, new `WEIGHT_TYPE_Q4K_G8`) might unlock a similar win. Measured
  (200-token run, with software prefetch): 2.16 tok/s — *worse* than the 2.49-2.65 tok/s baseline.
  Removed the prefetch to isolate its effect (100-token run): 1.72 tok/s — worse still, confirming
  prefetch was providing a real but insufficient benefit, and the repack itself was a net loss
  either way. Root cause: the repack only changed which memory address each row's bytes live at —
  `dot_q4k_row_q8k` was still invoked once per row, with the identical serial per-row instruction
  count and the identical single-accumulator dependency chain across blocks. No per-block decode
  work (scale unpack, shuffle-table broadcast) was shared or amortized across the 8 co-located
  rows, and no genuine multi-row register interleaving (independent accumulator chains computing
  several rows' partial sums per activation load, which is what actually lets llama.cpp's GEMV
  kernel do less *work*, not just better-arranged memory access) was implemented. Reverted via
  `git checkout` across all 6 touched files (`include/core/weights.h`, `include/math/matmul_q4k.h`,
  `include/transformer/dense_matmul_dispatch.h`, `src/core/gguf_loader.c`, `src/math/matmul_q4k.c`,
  `tests/test_q4k_matmul.c`); working tree verified clean (`git status --short` empty) against the
  last pushed commit before starting attempt 4.
- **Attempt 4 — fix a real redundant-Q8K-quantization bug (kept).** While re-reading the dense
  attention/FFN forward paths for the RCA, found that `attention.c`'s and `ffn.c`'s own comments
  ("Layer-level preq: quantise s->xb once, reuse for all three projections") were **false** for the
  Q4_K dense branch: that optimization had only ever been wired up for the ternary
  (`layers_are_ternary`) branch. The Q4_K branch called `tn_dense_matmul_dispatch()` separately for
  wq/wk/wv (and w1/w3 in the FFN), and each call — via `parallel_matmul_q4k()` — independently
  re-quantized the *same* `s->xb` to Q8K, 3x per attention layer and 2x per FFN layer instead of
  once. This is a genuine bug (comment lying about behavior, and real wasted work), fixed in
  `attention.c`/`ffn.c` by quantizing once with `tn_quantize_q8k()` when all three (or both)
  projections are `WEIGHT_TYPE_Q4K`, then calling `parallel_matmul_q4k_preq()` per projection —
  falling back to the original per-call `tn_dense_matmul_dispatch()` path when types are mixed.
  Verified: full `make release/test/debug` green on gcc **and** clang (`libclang-rt-18-dev` was
  missing from this host's clang-18 install — a stale apt index, not a fault in this change; fixed
  with `apt-get update && apt-get install libclang-rt-18-dev` so clang ASan/UBSan coverage is real
  again), `test_q4k_matmul` 32/32, coherent (non-garbage) generation output. Measured throughput:
  2.51-2.70 tok/s across two runs — **within the existing 2.49-2.65 tok/s baseline range, i.e. no
  measurable improvement.** Root cause of the null result (expected, not a surprise): quantizing
  `s->xb` is O(n) work (n = 4096, one pass to find abs-max + one pass to quantize+bsum, ~16 Q8K
  blocks), while the matmul it feeds is O(d×n) (d = 4096 for wq, up to 12288 for w1/w3) — even
  eliminating 100% of the redundant quantization removes a cost that was already 2-3 orders of
  magnitude smaller than the dominant per-row weight-decode work it was attached to. Kept anyway:
  it is a correct, verified, zero-risk fix for a real bug (dead-wrong comment + real wasted CPU
  cycles), consistent with the project's bug-fix policy — just not the throughput fix.
- Updated conclusion (4 attempts total: prefetch neutral, VNNI regression/reverted, grouped8
  neutral/reverted, redundant-quant fix real-but-neutral): every angle that changes *when/how* work
  is issued around the existing per-row `dot_q4k_row_q8k` kernel has been tried and has not moved
  the needle. The `dot_q4k_row_q8k` kernel's *own* instruction stream (AVX2 maddubs/madd, single
  accumulator chain per row) is very close to llama.cpp's own single-row `ggml_vec_dot_q4_K_q8_K`
  — this was true by construction (attempt 1's whole design mirrored it, see below). llama.cpp's
  actual throughput advantage on this model is very likely **not a hot-loop instruction-count win at
  all**, but architectural: batching multiple output rows through one GEMV call with independent
  accumulator chains (real ILP across rows, not just across blocks within one row) plus whatever
  amortization that gives on the memory/decode side. Implementing that correctly — not just
  relayout-and-hope, as attempt 3 was — is a materially larger, higher-risk kernel rewrite than any
  attempt made so far, and this host's run-to-run noise (documented below and in the RCA section)
  makes it hard to get a clean read on a change that size. Flagged to the user explicitly rather
  than attempted blind, per the project's bug-fix policy's carve-out for genuinely large
  architectural changes.

### 2026-07-31 — Q4_K had zero test coverage; a from-scratch AVX-512 VNNI kernel was measured, found SLOWER than the existing AVX2 path, and reverted

- Summary: bringing up Qwen3-8B-Q4_K_M surfaced that the Q4_K matmul kernel (`matmul_q4k.c`) —
  the sole matmul for the generic dense attention/FFN path on any Q4_K-quantized GGUF model — had
  **no test coverage at all** (`tests/test_q4k_matmul.c` added this pass). Separately, real
  `TN_PROFILE=1` per-step timing showed this kernel achieving only ~43% of this host's measured
  DRAM bandwidth (12.7 of 29.5 GB/s) vs. ~95% for the plain BF16 classifier matmul on the same
  host/token — i.e. compute-bound, not bandwidth-bound. The file's own header comment claimed a
  VNNI path existed ("_mm256_dpbusds_epi32 (AVX-512 VNNI)") but none did — only AVX2
  (maddubs+madd) and scalar were ever implemented, despite this exact host's build already
  compiling the file with implicit `-march=native` VNNI support (confirmed: this project's other
  VNNI kernels, e.g. `matmul_q2_0_vnni.c`, already exploit exactly this).
- What was tried: added a real, execution-verified `dot_q4k_row_q8k_vnni()` using
  `_mm256_dpbusd_epi32`, correctness-checked against a from-scratch scalar reference
  (`tests/test_q4k_matmul.c`, 32/32 assertions passing, disassembly-confirmed 8×`vpdpbusd` per
  superblock actually executing, not just compiled-but-dead) — genuinely correct, not a rushed
  guess. Also tried adding software prefetch to `matmul_q4k_task` (the single-matrix dispatch
  path), mirroring `matmul_q4k_batch_task`'s existing PF_DIST=4 technique, which that function had
  been missing.
- Result: prefetch made **no measurable difference** (2.54 vs. 2.49-2.65 tok/s baseline, within
  noise). VNNI made things **worse** — layers time went from ~322ms/token (AVX2 baseline, measured
  at 60 tokens) to ~430-480ms/token (VNNI, steady-state at 200+ tokens), a ~33-40% regression, not
  an improvement. Root cause: `dpbusd` produces a raw (unscaled) i32 dot product per 32-lane
  group, but this kernel's per-group Q4_K scale must still be applied *after* that — the AVX2
  path's `madd_epi16(scale_broadcast_i16, maddubs_result_i16)` fuses "pairwise-sum AND scale
  multiply" into **one** instruction (since scale is pre-broadcast into an i16 operand),
  while the VNNI replacement needed `dpbusd` (raw sum) **plus a separate** `mullo_epi32` to apply
  the same scale afterward — net *more* instructions per group (dpbusd×2 + mullo×2 + two
  `cvtepi16_epi32` widens = 6) than the original's maddubs×2 + madd×2 = 4, despite dpbusd itself
  being individually "faster" than maddubs+the-widen-it-replaces. VNNI's throughput advantage
  never had a chance to pay for the extra instruction it forced elsewhere in this specific
  fused-scale kernel shape.
- Both changes reverted (`git checkout -- src/math/matmul_q4k.c`); the new test file was kept —
  it's real, durable, path-independent correctness coverage (passes against whichever kernel
  variant is compiled in) that had a genuine pre-existing gap, unrelated to whether the
  optimization attempt panned out.
- Prevention rule: a SIMD instruction being individually "faster" (dpbusd replaces a 2-instruction
  widen-and-multiply) does not mean using it is faster *in context* — check what the surrounding
  data flow needs the result *for* (here: a per-group scale multiply that the old design had
  already fused into the widen step for free) before assuming a newer/wider instruction is a net
  win. Measure the actual kernel, not the instruction in isolation. This is the same "verify
  execution, don't trust the abstract instruction-set-tier hierarchy" lesson as the AVX-512VBMI
  CPUID-lying incident, from a different angle: there the instruction didn't execute at all; here
  it executed correctly and was still a net loss once its integration cost was counted.
- Not yet resolved: pz's Qwen3-8B-Q4_K_M generation throughput (2.5-2.65 tok/s, this host) remains
  behind llama.cpp's on the same file/prompt/threads/host (4.0-4.8 tok/s, ~1.6-1.9x). The
  bottleneck is real and profiled (Q4_K matmul, compute-bound, ~43% of measured bandwidth) but the
  two lowest-risk fixes attempted here did not close it — a genuine win likely needs either a
  correctly-fused VNNI+scale kernel shape (not attempted: applying the per-group scale via a
  cheaper fused path than a separate `mullo_epi32`, if one exists) or addressing something outside
  the row-dot-product kernel itself (e.g. the ~3x redundant Q8K activation quantization across
  Q/K/V and gate/up in the generic dense dispatch, not yet measured in isolation).

### 2026-07-24 — Sweep benchmark measured over 7 generated tokens (early EOS), and a concurrent capture silently corrupted a measurement
- Summary: the threads×SIMD×classifier sweep report initially used the prompt "What is the
  capital of France?" with `--max-tokens 30`. The model reached its EOS token after only 7
  tokens, so every one of the 48 project-zero configs (and llama.cpp's 4 thread configs) had
  its tok/s computed over a sub-200ms, 7-token window — dominated by process-startup and timer
  granularity noise, not steady-state throughput. Not caught internally; a reviewer asked
  "shouldn't this capture at least 240 tokens given the speeds involved?" — correct, and it
  didn't the first time.
- Fix: reran the entire sweep (52 configurations) with a long-form creative-writing prompt
  ("Write a long, detailed story about a robot exploring an ancient forest...") that reliably
  avoids early EOS for this small model, and `--max-tokens 250` — every run generated 251 real
  tokens. Numbers changed materially: e.g. project-zero's sweep peak dropped from a
  (noise-inflated) 84.7 tok/s to a real 69.0 tok/s (T=3, vnni, INT8), and project-zero vs.
  llama.cpp went from "ahead 3-of-4, behind 1-of-4 by a wide margin" to "within ~3% at every
  thread count" — the earlier numbers weren't wrong in direction but were not trustworthy to
  the decimal, exactly the risk repeated-measurement/steady-state methodology exists to avoid.
- Second, unrelated bug found while recapturing screenshots for the corrected sweep: took a
  terminal screenshot of one engine while the other engine's sweep was still running in the
  background on the same 4-core sandbox. llama.cpp's T=4 (4-thread) run measured 7.4 tok/s —
  a clean isolated rerun immediately after gave 62.9 tok/s. The concurrent project-zero
  screenshot capture (itself using several threads) was contending for the same 4 physical
  cores, and a 4-thread victim run is maximally exposed to that (no idle core to absorb it).
  One project-zero screenshot in the same batch was contaminated the same way (a "peak"
  capture read 10.05 tok/s against a clean 51.01 tok/s rerun of the identical config).
- Fix: never run two CPU-bound captures/benchmarks concurrently on this host. Prevention rule:
  before trusting any single-run screenshot's reported tok/s, check it lands within normal
  single-run variance of the corresponding sweep-CSV cell (same config, same-order magnitude)
  — a >2x divergence is a contention signal, not "normal spread," and means rerun in isolation
  before publishing.

### 2026-07-24 — `make release`/`make debug` (`-march=native`) SIGILLs on illegal AVX-512 VBMI in this sandboxed environment; `make dist` doesn't
- Summary: mid-sweep, every single `./adaptive_ai_engine` invocation started SIGILL-crashing during
  `tn_calibrate()`'s very first backend test, reproducibly at the same file offset every time
  (confirmed via `dmesg`: identical `ip:...0e4` offset across 5 separate crashes) — including a
  completely fresh, flag-free invocation with no calibration cache present, so this had nothing to
  do with the sweep's `--simd`/`--classifier` flags themselves.
- Root cause, found by catching the SIGILL live under `gdb`: the faulting instruction is
  `vpermi2b %ymm2,%ymm1,%ymm0` inside `tn_calibrate()` — an **AVX-512 VBMI** instruction. `lscpu`
  confirms this CPU's flags include `avx512f avx512dq avx512cd avx512bw avx512vl avx512_vnni` but
  **not** `avx512vbmi`. `tn_calibrate()` itself contains no VBMI intrinsics anywhere in
  `calibration.c` — this is the compiler auto-vectorizing a plain C loop (likely a small
  struct/string copy) under `-march=native`, which bakes in whatever the build machine's cpuid
  probe reports. In this sandboxed/virtualized environment, that probe apparently reported (or the
  hypervisor doesn't consistently execute) an instruction subset the runtime CPU doesn't actually
  support — the classic build-host/run-host mismatch `-march=native` is unsafe against.
- Not a project-zero logic bug, and not related to the same day's F16/BF16 kernel fix (different
  file, different function — `tn_calibrate()`'s ternary-matmul benchmark loop, not
  `matmul_f16.c`/`parallel_matmul.c`). Confirmed by rebuilding with **`make dist`** (already the
  project's own portable target: `-march=x86-64-v2 -mtune=generic` baseline, actual SIMD kernels
  still per-TU-compiled and runtime-dispatched) — a fresh calibration run completed cleanly, no
  crash, real generation output.
- Fix applied here: none to the source (this is `-march=native`'s documented risk, not a code
  defect) — used `make dist` instead of `make release`/`make debug` for all further local testing
  in this environment.
- Prevention rule for this environment specifically: **use `make dist` for any real
  execution/benchmarking in this sandbox**, not `make release`/`make debug` — reserve
  `-march=native` builds for correctness-only work (`make test`) where the crash, if it recurs,
  surfaces immediately and obviously rather than mid-benchmark.

### 2026-07-24 — F16/BF16 GEMV kernels were FMA-latency-bound: single accumulator, not throughput-bound
- Summary: a side-by-side screenshot showed project-zero measuring behind llama.cpp on a dense F16
  model (SmolLM2-135M-Instruct). Nearly treated the single-sample reading as either "noise" or
  "confirmed regression" — correctly rejected both without repeated measurement first.
- What repeated measurement (3x, T=1 and T=2, both engines) actually showed: at T=2 the two
  engines were indistinguishable (within the same run-to-run spread as pz's own repeats), so the
  original screenshot's single-sample gap was noise, not a reproducible deficit, at the thread
  count the screenshot used. At T=1 (zero thread-dispatch overhead — see
  `threading/thread_pool.c`), a real ~13% gap reproduced consistently across 3 reps each,
  isolating it to raw serial kernel throughput.
- Root cause: `parallel_matmul_f16` (`src/math/matmul_f16.c`) and `parallel_matmul_bf16`
  (`src/math/parallel_matmul.c`) both accumulate each output row's dot product into a **single**
  SIMD register across the whole loop (`acc = fmadd(w, x, acc)`), so every FMA waits on the
  previous iteration's result — bound by FMA latency (~4-5 cycles), not the FMA unit's 1-cycle
  throughput. llama.cpp's `ggml_vec_dot_f16` unrolls 4 independent accumulators specifically to
  avoid this. Same single-accumulator shape likely exists in other kernels in this codebase that
  weren't checked in this pass (F32, INT8/INT4, ternary packed) — not confirmed, flagged as a
  follow-up, not assumed fine.
- Fix: 4-accumulator unroll (AVX2: 32-wide/iter, AVX-512: 64-wide/iter) in both kernels' AVX2 and
  AVX-512 paths, single final reduction. Verified via repeated (5x) before/after T=1/T=2
  measurement (see `docs/ai/decision-log.md`), golden output unchanged, full gcc+clang
  release/test/debug clean, ASan/UBSan-clean real-model run.
- Prevention rule: when writing a per-row SIMD reduction kernel (any dot-product-style GEMV), use
  ≥2-4 independent accumulators before the final horizontal reduce — a single accumulator is
  latency-bound on virtually all modern x86/ARM cores with multi-cycle FMA latency and
  multiple-per-cycle FMA throughput. Check this on any new kernel added the same way, not just the
  ones a benchmark happens to catch.

### 2026-07-24 — New loader test crashed (null-function-pointer SEGV) because it skipped `tn_simd_init()`
- Summary: `tests/test_gguf_loader_qwen3moe.c`'s end-to-end forward-pass test crashed with
  `AddressSanitizer: SEGV on unknown address 0x000000000000 (pc 0x000000000000 ...)` — a jump to
  a null address, i.e. a call through a NULL function pointer.
- Root cause: `tn_rmsnorm`, `tn_vec_dot`, and the rest of `math/simd_dispatch.c`'s dispatch table
  are plain function pointers initialized to `NULL` at file scope, only assigned a real
  implementation inside `tn_simd_init()`. Every real entrypoint (`main.c`) calls
  `tn_simd_init()` before doing anything else; this new standalone test built a `Config`/
  `MoEConfig`/`TransformerWeights`/`RunState` directly and called `transformer_forward()` without
  ever calling it, so the very first `tn_rmsnorm()` call inside `qwen3moe_attention_forward()`
  jumped through a NULL pointer.
- Fix: added `tn_simd_init();` as the first line of the test's `main()`. Not a bug in the new
  loader/attention/run-state code — confirmed by re-running after the one-line fix: all three
  tests (config/moe_config, loader + expert-stride, end-to-end forward pass) pass clean under
  ASan/UBSan on both gcc and clang.
- Prevention rule: any new test that calls into `attention_forward()`/`transformer_forward()` or
  anything using `tn_rmsnorm`/`tn_vec_dot`/`tn_softmax`/etc. directly (not through `main.c`) must
  call `tn_simd_init()` first — `test_simd.c` already does this for the same reason; there was no
  existing loader-level test to have hit this before.

### 2026-07-24 — Pre-existing Makefile fragility: `make debug` before `make test` breaks the two C++-linked test targets
- Summary: ran `make clean && make debug CC=gcc` then `make test CC=gcc` (debug-first, instead of
  the documented `release → test → debug` order) and got `undefined reference to
  __ubsan_handle_pointer_overflow` / `__asan_report_load8` linking `build/tests/test_q2k_matvec`.
- Root cause: `test_q2k_matvec` and `test_api_server` (Makefile rules ~line 238-247) deliberately
  compile themselves with `CFLAGS_RELEASE` and link via a bare `$(CXX) ... $(LDFLAGS)` (no
  `-fsanitize` flags) specifically to avoid C++/sanitizer symbol issues when pulling in
  `build/tokenizer/chat_template.o`. This assumes `chat_template.o` (and the rest of `$(LIB_OBJS)`)
  is *also* release-built (non-instrumented). Running `make debug` first rebuilds
  `chat_template.o` with `-fsanitize=address -fsanitize=undefined`, so the subsequent `make test`
  links an instrumented `chat_template.o` through a non-instrumented g++ link step — the sanitizer
  runtime symbols it now calls are never pulled in.
- Not fixed here (pre-existing, unrelated to any feature work this session touched, and the
  documented command in `CLAUDE.md`/`project-overview.md` — `make release && make test && make
  debug` — already avoids it by construction): flagging so a future session doesn't waste time
  re-diagnosing the same thing if they happen to run `debug` before `test`.
- Prevention rule: always verify in the documented order (`make release CC=<cc> && make test
  CC=<cc> && make debug CC=<cc>`, `make clean` between compilers) — don't reorder for convenience,
  the two C++-linked test targets are order-sensitive.

### 2026-07-19 — CI red since 07-17: test_q2_0_matmul's reference compared the wrong kernel's math
- Summary: `test_single_block_multi_row` failed 3/5 rows on every CI run since the 07-17
  Q2_0/VNNI commits (`f9857a2`/`ce8e90d`/`dd295e5`), on ubuntu-22.04, ubuntu-latest, and
  macOS alike — never flaky, always the same 3 rows.
- Root cause: `ref_dot_q2_0_row()` in `tests/test_q2_0_matmul.c` was made to compare against
  `quantize_row_to_i8`-quantized activations, matching what `matmul_q2_0_vnni.c`'s VNNI
  kernel actually computes with (int8 dpbusds is a hardware requirement there). But
  `parallel_matmul_q2_0()` only dispatches to that VNNI kernel `#if TN_HAS_AVX512VNNI` — on
  every CI runner (none of which have AVX-512 VNNI, confirmed: this reproduced locally on a
  2-core host with `avx512bw` but no `avx512vnni`), it falls back to `matmul_q2_0.c`'s
  portable kernel, which FMAs the raw float32 activations directly and never quantizes them
  at all. The test was comparing two genuinely different computations and failing on
  whichever rows this test's synthetic data happened to round unfavorably for.
- Fix: `ref_dot_q2_0_row()` now branches on the same `TN_HAS_AVX512VNNI` macro the kernel
  dispatch itself uses — quantized reference when VNNI will actually run, plain float
  reference otherwise. 35/35 tests pass locally (portable path); full `make test` suite
  passes clean.
- Prevention rule: when a kernel has a compile-time-gated fast path, the test's reference
  implementation must branch on the *same* gate, not assume one path unconditionally — a
  reference tuned for the fast path silently miscompares the fallback path, and CI runners
  are exactly where the fallback path is what actually gets exercised.
- Not fixed here (separate, unrelated, tracked in CMO ops board): `src/math/matmul_q2_0_vnni.c`
  itself was never exercised by this bug or its fix (no VNNI hardware available to test
  against) — worth a dedicated VNNI-host correctness pass before the next release.

### 2026-07-17 — Ceiling push: two optimizations implemented, measured, and REVERTED on evidence; plus a misleading KV-strategy line that had already corrupted a published bound
- Summary: pushing from 59% toward the 6.0 tok/s ceiling, step-timing was first wired into the
  qwen35 hybrid path (steps 4-12 + two new DeltaNet steps) per the "pinpoint before
  optimizing" rule. Attribution: ~91% of per-token time in Q2_0 matmuls, DeltaNet scalar
  recurrence 6.4%, everything else <3%. Two optimizations were then tried and **both failed
  their A/B honestly**:
  1. A3a wide non-VBMI unpack (512-bit SSE-algorithm-across-lanes + 4x4 lane transpose, ~3x
     fewer unpack ops/code): bit-exact, but neutral-to-negative over 3 alternating on/off
     rounds — the A1+A2 kernel is already load-bound at ~30-35 GB/s, so unpack compute was no
     longer the bottleneck. The optimization targeted a regime (compute-bound) that A1+A2 had
     already exited. Reverted.
  2. Sub-64-row inline dispatch (skip the thread pool for DeltaNet's 48-row beta/alpha
     projections, 96 dispatches/token): slightly SLOWER in both interleaved end-to-end rounds
     (3.24/3.31 vs 3.30/3.45 tok/s) — the pool's dispatch is cheap enough that 48-row jobs
     still profit from splitting; the "pool wake+join dominates tiny gemvs" assumption was
     never measured before being coded. Reverted, warning comment left at the site.
- Also fixed: the startup line printed "KV Strategy: Quantized I8" for qwen35 models whose
  K/V caches are actually raw F32 (`q35_key_cache` is `float **`; the quantized-KV machinery
  is not wired into that path). This had already propagated: CEILING_CALCULATION.md §3's KV
  bound was computed from the printed "I8" (32 KB/pos) instead of the real F32 (128 KB/pos)
  — corrected, ~8% of the weight stream at 4K ctx, ~40%+ near max context.
- Detection: both reverts came from the measurement discipline itself (alternating-round
  micro A/B; interleaved same-session end-to-end A/B), not from review; the KV line from the
  hot-path exploration for this push.
- Prevention rules: (1) an optimization designed against a bottleneck model must re-verify
  that model still holds *after* the previous optimization landed — A1+A2 moved the kernel
  from compute-bound to load-bound, silently invalidating A3a's premise; (2) "dispatch
  overhead dominates small jobs" is a measurement, not an axiom — pool implementations vary
  by orders of magnitude in wake cost; (3) a printed runtime-strategy string is a claim like
  any other and needs verification before being used as an input to published arithmetic —
  this file now contains two same-day entries (probe "measured" GB/s, KV "I8") where trusting
  the engine's own output corrupted downstream analysis.

### 2026-07-17 — Independent fresh-context review of the ceiling calculation: 3 new real defects found and fixed; core arithmetic independently confirmed
- Summary: per user request, a clean-slate reviewer (no access to this session's derivations,
  instructed to re-derive everything from source before reading the docs) audited the entire
  ceiling calculation. It independently reproduced the per-token byte accounting to the byte
  (6,827,406,400 B for Ternary-Bonsai-27B default), independently found BOTH pre-fix DRAM-probe
  defects before being told of them, and surfaced defects this session had missed:
  (1) `calibration.c` converted GB/s→MiB/s with ×1024 instead of ×(1e9/2^20)≈953.67 — every
  printed classifier tok/s estimate ~7.4% high (rankings unaffected, common factor); (2) the
  native (non-GGUF) branch never called `tn_hardware_profile_set_model_bytes()`, so any native
  model that isn't exactly BitNet-2B kept the hardcoded 1149 MiB estimate — the same bug class
  just fixed for GGUF, still live one branch over; (3) the fixed probe's DCE-defeat sink was
  `+=`'d from all worker threads unsynchronized (benign result-wise, real data race). Also: a
  main.c comment contradicting its own code (generic-GGUF embedding accounting), `bench_q2_0`
  printing but not enforcing its correctness cross-check, a mixed-unit "1179 MB" arithmetic slip
  in the doc, and the L3-heuristic comment calling a ceiling-raising cache credit a "LOWER
  BOUND". All fixed same pass; full table in `docs/architecture/CEILING_CALCULATION.md` §8.
- Detection: the review itself — specifically its independence (fresh context, derive-first
  ordering), which is what made the ×1024 unit error and the missed native branch visible after
  two authors (the original and this session) had each read past them.
- Verification after fixes: gcc release 0 warnings, test suite 46/46, `make bench-q2` (hard
  correctness gate now active) 1.45-1.57x, `make demo` golden ("Paris", SmolLM2 258 MB →
  165.8 tok/s ceiling at 44.9 GB/s), 27B model run 3.81 tok/s (30 tok) at 40.3 GB/s measured /
  5.9 ceiling; clang standalone compile-checks of all changed TUs clean. Native-branch
  set_model_bytes is compile+logic-verified only (no native .bin model in this container) —
  flagged, not hidden.
- Prevention rule: for any numeric pipeline that survived one author and one later auditor,
  assume unit-conversion factors and branch-coverage symmetry ("was the same fix applied to
  every parallel branch?") are still unchecked until someone re-derives the numbers without
  seeing the originals. A reviewer who must produce the figures independently before comparing
  catches classes of error that diff-reading reviewers structurally cannot.

### 2026-07-17 — DRAM bandwidth probe under-measured ~3.4x (accounting bug + serialized reads); every historical "measured GB/s" and ceiling-utilization claim was wrong
- Summary: while implementing the planned probe improvement (serialized volatile reads →
  multi-accumulator streaming), reading the outer timing loop revealed a second, larger bug:
  `bw_thread_fn` ran its **3 read passes inside one timed create/join round**, while the
  caller's aggregate divided **one** pass worth of bytes by the wall time of all three — a
  systematic ~3x under-measurement. The per-thread bytes/elapsed figures (correctly accounted)
  were computed and then discarded in favor of the broken aggregate.
- Fix: threads now run exactly one pass per round (the caller's existing 3-round best-of loop
  provides repetition), and each pass reads every byte via 8 independent 64-bit accumulator
  chains instead of one volatile char per 64-byte line (volatile scalar chains can't keep line
  fills in flight). Same host, same session: **12.0 → 41.2 GB/s**. Cross-checks that had
  already exposed the discrepancy: memcpy ~22 GB/s effective (≈44 GB/s bus traffic), the Q2_0
  kernel itself streaming 29 GB/s from a >L3 buffer, and — in hindsight the loudest tell —
  SmolLM2 measuring 56.5 tok/s against a "44.1 tok/s at 100% BW" ceiling, a physical
  impossibility that the in-code comment had rationalized as "prefetch effectiveness" and this
  session initially waved through as "probe bias" without quantifying it.
- Consequences: every "DRAM bandwidth (measured)" ever printed (16.0, 14.0-17.3, 12.2, 10.9
  GB/s...) is ~3x low; every ceiling and utilization percentage derived from one is wrong,
  including the BitNet-era "95% of ceiling" claims (true utilization was ~3x lower) and this
  same day's RCA-addendum claim that host A's 2.74 tok/s was "at the bandwidth wall" (it was at
  ~40% of true bandwidth). Corrected in `docs/architecture/CEILING_CALCULATION.md` (spec +
  audit), the RCA addendum, and the README. A/B comparisons and relative claims are unaffected.
- Related result recorded here for cross-reference: with the honest ceiling in place, the Q2_0
  VNNI row-dot restructure (per-row float vector accumulator replacing a per-128-element-block
  `_mm512_reduce_add_epi32`, F16C scale decode; frozen `_ref` variant kept for in-binary A/B via
  new `tools/bench_q2_0`) measured 1.32-1.68x per shape and **2.74/2.80 → 3.56/3.54 tok/s
  (+28%) end-to-end** on the real 27B model, interleaved same-session, token-identical greedy
  output, `TN_STEP_TIMING=1` attribution (Dense FFN 17.7→13.1 s, LM head 1.19→0.83 s per 61
  tokens). Current standing: 3.56 measured vs 6.0 ceiling = 59% utilization.
- Affected files: `src/core/hardware_profile.c` (probe), `src/math/matmul_q2_0_vnni.c` +
  `include/math/matmul_q2_0.h` + `Makefile`/`CMakeLists.txt` (`-mf16c`) + `tools/bench_q2_0.c`
  (kernel + bench), docs as above.
- Detection: code reading during a planned adjacent improvement — not by any test; nothing
  asserts on probe output. The "engine exceeds its own 100%-of-bandwidth ceiling" observation
  had been visible in outputs for weeks.
- Prevention rule: when a benchmark's own reported number is *physically impossible* relative
  to another trusted measurement (throughput above "100% of bandwidth"), stop and reconcile the
  two before publishing either — "the probe is conservative" is a hypothesis to quantify, not a
  caveat to file away. For any timed loop, assert the bytes-counted and the passes-timed come
  from the same code path; best-of-N logic belongs in exactly one layer.

### 2026-07-17 — Hardware profiler's Data/token + tok/s ceiling were hardcoded BitNet-2B constants, wrong for every other model (~6x-overstated ceiling for Ternary-Bonsai-27B)
- Summary: while pinpointing what it would take to "reach the tok/s ceiling" on the current host,
  the ceiling itself failed an arithmetic sanity check: a dense 27B model at 2.125 bits/weight
  must stream ~6.8 GB of weights per token (7.16 GB file minus the embedding, which is read one
  row per token), yet the profiler printed "Data/token: 1149 MB" and "Ceiling: 10.4–17.1 tok/s".
- Root cause: `hardware_profile.c` computes `weight_bytes_per_tok` from compile-time
  `MODEL_TERNARY_BYTES`/`MODEL_VOCAB`/`MODEL_DIM` constants hardcoded for BitNet-b1.58-2B
  (522 MB + a 128256×2560 BF16 classifier ≈ 1149 MB), because `tn_hardware_profile_init()` runs
  before the model file is opened. Nothing ever corrected it post-load — a direct violation of
  the project's own "model shape from GGUF metadata, never hardcoded" rule that survived because
  the constants were right for the one model the profiler was written against. It also *under*-
  stated small models (SmolLM2-135M is ~258 MB/token, not 1149).
- Consequences for published analysis: every "X% of ceiling" claim for Ternary-Bonsai-27B used a
  ~6x-inflated denominator. Corrected: the real bandwidth ceiling at host A's measured 16 GB/s is
  ~2.3 tok/s — the recorded 2.74 tok/s means the engine was already at/above the *calibrated*
  bandwidth (~18.6 GB/s effective; the calibration's streaming probe under-measures real
  achievable bandwidth — same-day cross-check: this session's host calibrated 12.0 GB/s while a
  simple 512 MB memcpy loop measured ~22 GB/s effective). Host B runs (~1.0–1.24 tok/s ≈ 7–8.4
  GB/s) sit at ~60–70% of the calibrated ceiling, so the realistic kernel-side headroom on that
  host class is ~1.5–2x, not the 6–16x the old ceiling implied. The "29x Q2_0 kernel speedup" and
  all A/B comparisons are unaffected (relative measurements).
- Correction: new `tn_hardware_profile_set_model_bytes()` recomputes `weight_bytes_per_tok`,
  `theoretical_ceiling`, `model_fits_l3`, and the summary from the real loaded model; `main.c`
  calls it after GGUF weight load (file size minus embedding/head adjustments for Q2_0-native
  models, honoring a materialized classifier; MoE still overcounts — TODO). The startup box now
  labels its figure "(pre-load est.)" and a `[profile] Data/token (loaded model): ... -> ceiling
  ...` line prints post-load. Native BitNet path keeps the (correct-for-it) constants.
- Affected files: `src/core/hardware_profile.c` (setter + `rebuild_summary()` extraction +
  relabel), `include/core/hardware_profile.h`, `src/cli/main.c`.
- Detection: order-of-magnitude sanity check of the ceiling against model size during an RCA
  follow-up — not by any test; nothing asserts on profiler output.
- Verification: gcc release + full test suite green (46/46); clang release/debug build green
  (clang `make test` remains blocked by this container's missing clang ASan runtime — known
  environment gap, decision-log 2026-06-19). End-to-end: `make demo` (SmolLM2-135M GGUF) prints
  the corrected `258 MB -> ceiling 44.1 tok/s at 12.0 GB/s` line with golden output ("The capital
  of France is Paris.") intact. No test links `hardware_profile.c`'s new path, so the
  sanitizer-instrumented suite adds no additional coverage of this change; the real-binary demo
  run is the meaningful verification here.
- Prevention rule: any printed *derived* performance number (ceiling, efficiency-vs-ceiling,
  data-per-token) must be dimensional-analysis-checked against the actual artifact it describes
  (model bytes × tokens × bandwidth) before being used as an optimization target or published —
  a wrong denominator silently corrupts every percentage built on it. Startup-order constraints
  ("we don't know the model yet") don't justify leaving the estimate uncorrected once the real
  data exists; add a post-load update instead.

### 2026-07-17 — The row-count fix for the banner-scrolling bug introduced a new bug: huge blank space below short output
- Summary: user asked why the freshly-fixed screenshots (banner now visible) had so much blank
  space below the actual content. Root cause: the fix below widened the xterm.js terminal to a
  fixed `rows: 170` so Ternary-Bonsai-27B's long startup output wouldn't scroll the banner out of
  view — but most captures use far fewer than 170 rows, and `page.screenshot({ fullPage: true })`
  was screenshotting the *entire* fixed 170-row terminal regardless of how much of it was actually
  written to, padding every image with a wall of empty rows.
- Investigation: wrote a small debug script to inspect DOM heights before/after calling
  `term.resize()` down to the last used row. Confirmed the terminal element itself (`#term`) and
  `document.body.scrollHeight` both correctly shrink after resize, but
  `document.documentElement.scrollHeight` — what Playwright's `fullPage: true` actually measures —
  stays clamped to the 1200px viewport height, because browsers don't let the document's scroll
  height report below the viewport height when content is shorter than the viewport. So the resize
  worked, but the screenshot mechanism couldn't see it.
- Correction: `capture.mjs` now (1) resizes the xterm.js terminal down to `lastUsedRow + 2` after
  the raw session bytes are written and rendered, using the buffer API to find the last non-blank
  row, and (2) screenshots the `body` element directly (`page.locator('body').screenshot()`)
  instead of `page.screenshot({ fullPage: true })` — an element screenshot uses the element's own
  bounding box, which isn't clamped to the viewport the way the document's scrollHeight is.
  Verified with a synthetic 3-line test (900x1200 padded image → 900x186 correctly-sized image)
  before regenerating all 9 affected screenshots (6 current-HEAD + 3 commit-bisection).
- Consequence for the numbers displayed: since regenerating required rerunning the real model
  again, and this host's performance keeps drifting (documented at length below), the embedded
  tok/s in these screenshots changed *again* on this pass (e.g. classifier auto/bf16/int8/int4:
  0.59/1.02/0.70/1.04) — and this time even the previously-consistent ordering (BF16 slowest,
  INT4 fastest, reproduced across two earlier sweeps) broke, with INT8 landing below BF16. Recorded
  as a data point, not alarming: it reinforces that only "the four formats now genuinely differ in
  code path" is a safe claim on this host, not any specific ranking or magnitude between them.
- Affected files: `tools/screenshots/cli/capture.mjs`, all screenshots under
  `benchmark_results/qwen35_ternary_bonsai_2026-07-16/screenshots/` that used `PZ_CAPTURE_ROWS`.
- Detection: user visually inspected the actual shipped screenshots and asked a direct "why does
  X look wrong" question rather than trusting the prior fix was complete.
- Prevention rule: when sizing a fixed-dimension capture/render buffer generously to avoid clipping
  worst-case content, remember the buffer is now oversized for the common case — either trim to
  actual content before the capture step, or make the capture mechanism content-aware, rather than
  screenshotting the full fixed buffer. A fix for "content gets cut off" and a fix for "there's
  wasted empty space" pull in opposite directions on the same size parameter; sizing generously
  and calling it done leaves the second problem for the same person to be asked about later.

### 2026-07-17 — Banner was printing correctly all along; the screenshot capture tool was scrolling it off before the shot
- Summary: user pointed out the ASCII banner still wasn't visible in the benchmark screenshots
  despite the earlier fix making `main.c` print it unconditionally in a TTY. Checked file mtimes
  first: all 8 screenshots in `benchmark_results/qwen35_ternary_bonsai_2026-07-16/screenshots/`
  are from 20:34, the banner fix (`b953281`) landed at 21:23 — the screenshots simply predate the
  fix and were never regenerated. But regenerating one (`classifier_bf16.png`) with the current
  binary still didn't show the banner — a second, independent bug.
- Root cause: `tools/screenshots/cli/capture.mjs` renders the captured session through an xterm.js
  terminal fixed at `rows: 70` (`capture.html`). Ternary-Bonsai-27B's startup output (calibration
  box + hardware profile + model config dump) is well over 100 lines before generation even starts,
  so by the time the screenshot is taken the banner (printed first) has scrolled out of the
  terminal's own view — same failure mode as a real terminal scrolling. `page.screenshot()` was
  also missing `fullPage: true`, so even a taller terminal would've been clipped to the fixed
  900x1200 Playwright viewport.
- Correction: `capture.html` now reads an optional `?rows=` query param (default stays 70,
  unchanged for existing short-output captures like the BitNet demos); `capture.mjs` accepts
  `PZ_CAPTURE_ROWS` and passes it through, and its final screenshot call now sets
  `fullPage: true`. Regenerated all 6 PZ screenshots (classifier auto/bf16/int8/int4, thread t=1/t4)
  with `PZ_CAPTURE_ROWS=170` — banner confirmed visible in all of them.
- Second finding while regenerating: the 3 classifier screenshots also still had the *old buggy
  no-op numbers* (1.07/1.09/1.07) baked in from before the real classifier fix — already wrong
  independent of the banner issue, since the README table had already been corrected. Would have
  been a real, visible inconsistency between the README table and its own linked screenshots.
- Third finding, incidental but important: the fresh classifier sweep taken during this
  regeneration (auto=1.27, bf16=1.21, int8=1.30, int4=1.37) reproduced the same ordering
  (BF16 slowest, INT4 fastest) as the original post-fix sweep, but with a much smaller spread than
  the original (1.13/1.19/2.60/2.62). Two independent same-direction results across sessions is
  good evidence the fix's *effect direction* is real; the earlier note about magnitude being
  host-dependent (see the memory-subsystem entry below) is reinforced, not contradicted — a ~2.2x
  gap and a ~13% gap are both "INT4 faster than BF16," just by very different amounts depending on
  host state at measurement time.
- Affected files: `tools/screenshots/cli/capture.mjs`, `tools/screenshots/cli/capture.html`,
  6 regenerated PNGs, `README.md` (numbers + explanatory notes).
- Detection: user directly re-checked the actual deliverable (the screenshots) rather than trusting
  my claim that the banner fix was complete — the fix to the printing logic was real and verified,
  but "verified in isolation" (a pty capture) missed that the actual published artifacts used a
  different capture path with its own independent bug.
- Prevention rule: when a fix is meant to change a *visible artifact* (a screenshot, a rendered
  page), verify the actual artifact that ships, not just the underlying mechanism in isolation —
  a pty test proved the banner prints; it didn't prove the screenshot pipeline shows it. Two
  correct components can still compose into a wrong result if a fixed-size capture window is
  smaller than the real output.

### 2026-07-17 — Commit-bisection proof: the 2.74 → ~1.2 tok/s gap is host state, not code, confirmed by literally rerunning the old commit
- Summary: user pushed back on the memory-subsystem explanation below with a direct, falsifiable
  test request: check out the exact commit that produced the 2.74 tok/s screenshot (and the one
  before it), rebuild, and rerun the identical command — rather than accept the `git diff`-based
  argument alone. Did exactly that, in isolated `git worktree`s so the current branch stayed
  untouched.
- Method: the `pz_t4_peak.png` screenshot's banner read `ce8e90d-dirty`, so `ce8e90d` ("Add
  AVX-512 VNNI Q2_0 kernel (~29x)...") is the commit whose build produced 2.74 tok/s. Checked out
  `ce8e90d` and its immediate parent `34d3ac9` (pre-VNNI-kernel, the commit before the fast Q2_0
  kernel existed at all) into separate worktrees, symlinked the model file in (no need to copy
  7.16 GB twice), built each with `make clean && make release CC=gcc`, and ran the identical
  benchmark command against each — capturing real screenshots via the (now-fixed)
  `tools/screenshots/cli/capture.mjs`, pointed at each worktree's binary from the main repo (no
  need for a separate `node_modules`/Playwright install per worktree).
- Results (both real screenshots, not just log text; regenerated once more the same day to fix a
  blank-space capture bug — see the entry above — so the filenames/numbers below are the final,
  retrimmed versions, not the original 1.40/0.12/1.08 first measured):
  `benchmark_results/qwen35_ternary_bonsai_2026-07-16/screenshots/commit_bisect_ce8e90d_1.02toks.png`
  — commit `ce8e90d` (the exact commit behind the 2.74 tok/s number), rebuilt and rerun: **1.02
  tok/s** (first attempt, before the retrim fix, measured 1.40 tok/s — a different number, same
  conclusion). Not 2.74 either way.
  `benchmark_results/qwen35_ternary_bonsai_2026-07-16/screenshots/commit_bisect_34d3ac9_0.08toks.png`
  — commit `34d3ac9` (one commit earlier, before the VNNI Q2_0 kernel existed): **0.08 tok/s**
  (first attempt: 0.12), still matching the historically-documented pre-VNNI baseline order of
  magnitude and still ~13x slower than `ce8e90d`'s same-run number.
  `benchmark_results/qwen35_ternary_bonsai_2026-07-16/screenshots/commit_bisect_HEAD_0.95toks.png`
  — third leg, current HEAD, same command, run immediately after the other two: **0.95 tok/s**
  (first attempt: 1.08). Confirms the same conclusion twice over with two different absolute
  number sets: old commit and new commit are indistinguishable from each other on this host,
  whichever day or hour you happen to measure them, while the pre-VNNI control reliably shows a
  large, real gap both times.
- Why this is conclusive, not just more of the same evidence: the pre-VNNI commit's result is a
  built-in control. If this rebuild-and-rerun methodology were incapable of detecting a real
  performance difference between commits, `34d3ac9` would have measured close to `ce8e90d`'s
  number instead of ~12x slower. It didn't — it reproduced the expected, historically-documented
  gap exactly. That proves the test setup *does* detect genuine code-driven differences when they
  exist. Between `ce8e90d`, HEAD, and the earlier same-day sweeps, no such gap exists (1.08-1.40
  across three separate binaries/builds run over several hours) — the absence of a gap there is
  therefore meaningful, not a failure to look hard enough.
- Affected files: none (still not a code bug) — two new screenshots added as durable evidence
  alongside the explanation below, since a "trust me, I diffed it" argument is weaker than
  literally rerunning the old commit and screenshotting the result.
- Detection: user's direct, specific request for a falsifiable test ("go back to the commit... and
  run using the same command") rather than accepting the diff-based reasoning alone.
- Prevention rule: when a `git diff`-based "this code path is unchanged" argument is available but
  contestable, and the actual old binary can still be built and run, do that instead of resting on
  the diff — a diff proves the code is the same, not that the *old binary, run today* produces the
  same result. Only an actual rerun of the old commit can rule out an environment confound that a
  diff alone cannot address. Screenshot real proof, don't just log-cite it, when the artifact
  format elsewhere in the same body of work is screenshots.

### 2026-07-17 — This host's memory subsystem (not just DRAM bandwidth) is unstable across sessions, and it fully explains the 2.74 → ~1.2 tok/s drop
- Summary: user asked why `auto`'s post-fix 1.19 tok/s was so far below the README's earlier
  2.74 tok/s figure for the identical default configuration (Ternary-Bonsai-27B, 4 threads, no
  `--classifier`). First checked whether my classifier fix regressed the default path — it
  doesn't: `git diff` from the commit behind the 2.74 number to HEAD shows `forward.c`'s only
  change is a branch that's skipped entirely when `classifier_explicit` is false, falling through
  to the identical `parallel_matmul_q2_0(...)` call as before. Code ruled out, so re-ran the exact
  original command (`--max-tokens 60 --threads 4`, no `--classifier`, same file) to get a live,
  apples-to-apples data point instead of trusting the earlier "hardware is noisy" framing again.
- What actually happened: the re-run hung 5+ minutes at "Opening model file" (`mapped_file_open`'s
  `mmap(..., MAP_POPULATE, ...)` on the 7.16 GB file) — a step that historically completes in
  seconds. `ps` showed RSS climbing toward the file size the whole time (not deadlocked, just very
  slow to fault pages in). A direct `dd ... iflag=direct` read moments later measured 1.8 GB/s —
  fine — ruling out "the disk itself is just slow." A second re-run got past file-open but then
  stalled 400+ seconds at "Preparing runtime" (a plain `calloc` for the KV-cache buffers) with RSS
  flat and CPU only partially used. `/proc/vmstat`'s `compact_stall`/`compact_success` were both 0
  and `/proc/buddyinfo` showed plenty of large free blocks, ruling out THP-compaction/fragmentation
  as the mechanism.
- Root cause (inferred from the pattern, not directly observable from inside this guest): both
  stalls are specifically **first-touch of a large fresh memory region** — mmap-populate of the
  model file, then calloc-zeroing of the KV cache — never steady-state compute or a small read of
  already-resident memory. That's the signature of the *underlying host* (not this guest) being
  memory-pressured: the hypervisor slow-paths new physical page allocation for a contended
  co-located host, which this guest's own `free -h`/`/proc/vmstat` can't see (they report this
  guest's own memory as healthy throughout). This extends the already-documented VM-recycling
  finding (`/proc/uptime` resetting mid-session) from "DRAM bandwidth/CPU vary" to "first-touch
  memory allocation of any kind can stall arbitrarily" — a strictly worse and more general
  instability than previously characterized.
- The eventual completed re-run measured **1.24 tok/s (61 tokens)**, DRAM bandwidth 12.5 GB/s,
  calibrated ceiling 10.7 tok/s — consistent with the classifier sweep's `auto` = 1.19 tok/s from
  the same session, and nowhere near the original 2.74 tok/s / 16.0 GB/s / ceiling 17.1 tok/s
  screenshot from 2026-07-16. Achieved-vs-ceiling efficiency is similar both times (~12-16%), so
  most (not all) of the gap is explained by the ceiling itself dropping — the calibrated DRAM
  bandwidth reading is itself a symptom of the same host instability, not an independent variable.
- Affected files: none — this is not a code bug, no fix applies. Documented so this number isn't
  mistaken for a regression in future sessions.
- Detection: user directly questioned an inconsistency between two numbers from different points in
  the session rather than accepting them both at face value.
- Prevention rule: on this specific virtualized host, absolute tok/s is not comparable across
  separate sessions/benchmark runs, even for the identical command against the identical file —
  only back-to-back, same-session comparisons (like the classifier sweep's auto/bf16/int8/int4
  numbers, all measured within minutes of each other) should be treated as relatively trustworthy.
  When a user questions a cross-session number discrepancy, don't default to "explained by prior
  noise documentation" — rule out the code with a real diff, then get a live, current data point
  before concluding it's environmental again.

### 2026-07-16 — `--classifier` silently no-op'd on Q2_0-native models: root-caused, then actually fixed (not just warned about)
- Summary: a classifier-precision benchmark showed BF16, INT8, and INT4 all measuring ~1.07-1.09
  tok/s on Ternary-Bonsai-27B — identical within noise. My first explanation blamed hardware
  measurement noise alone; user pushback ("in the same hardware still does not make sense for bf16
  and int4 to be together") correctly rejected that. Root cause: `forward.c`'s classifier dispatch
  had two branches — `w->q35_is_q2_0_model` (true for this model) took an **unconditional**
  `parallel_matmul_q2_0(...)` path regardless of `--classifier`; only the non-Q2_0 `else` branch
  read `hp->classifier_fmt`. My first fix attempt only added a warning explaining the no-op rather
  than implementing real per-format support, reasoning that materializing a separate BF16/INT8/INT4
  copy of a 248320×5120 vocab was too large an architectural change to take on unprompted. User
  explicitly rejected that as insufficient ("Fix the no-op... No shortcuts, no honest explanations,
  no fooling around") — correctly: a warning documents a broken feature, it doesn't fix one.
- Real fix: `gguf_loader.c` now materializes the classifier for Q2_0-native models — but **only**
  when the user explicitly passes `--classifier` (new `TnHardwareProfile.classifier_explicit` flag,
  set only in `tn_hardware_profile_set_classifier()`), so the default zero-copy path is unaffected
  and the multi-GB cost is opt-in, not forced on every load. When explicit, it dequantizes the raw
  Q2_0 output tensor to F32 (`gguf_dequant_q2_0`), rounds to BF16 (new `f32_to_bf16_round`,
  round-to-nearest-even — not a naive truncation, which would bias the whole tensor one direction),
  and reuses the existing `weights_build_classifier_quant()` (previously only called from the
  non-Q2_0 path) to derive INT8/INT4 from that BF16 base. `forward.c`'s Q2_0 branch now checks
  `classifier_explicit` and dispatches to `parallel_matmul_i4`/`_i8`/`_bf16` against the
  materialized buffers, falling back to the original zero-copy `parallel_matmul_q2_0` only when no
  explicit format was requested. The materialized `w->wcls` is registered via the existing
  `GGUFWeightStore` (`store_add`) — confirmed no double-free risk since `weights_free_pointers`
  never frees `w->wcls` directly (only `wcls_i8`/`wcls_i4`/their scales, which `weights_build_
  classifier_quant` itself owns).
- Verified real, differentiated results (strictly sequential runs, freshly recalibrated each time,
  idle host, 4 threads, Ternary-Bonsai-27B, 40-token generations):
  `auto` (default zero-copy Q2_0) = **1.19 tok/s**, `--classifier bf16` = **1.13 tok/s**,
  `--classifier int8` = **2.60 tok/s**, `--classifier int4` = **2.62 tok/s**. Three genuinely
  different, ordered numbers this time — not three measurements of the same code path.
- Unexpected finding worth recording: INT8/INT4 are ~2.2x *faster* than the zero-copy default, even
  though raw Q2_0 (2.125 bits/weight) is smaller than materialized INT4 (4 bits) or INT8 (8 bits) —
  the opposite of what "smaller footprint = faster" would predict. The general-purpose VNNI
  int8/int4 dot-product kernel (`parallel_matmul_i4`/`_i8`) is apparently more compute-efficient per
  element for this matmul shape than the specialized Q2_0 decode-and-FMA kernel, so here the extra
  bytes read are outweighed by cheaper per-element math. Don't assume a smaller quantization format
  is always faster without measuring — bandwidth and compute-efficiency can trade off either way
  depending on the kernel, not just the byte count.
- Affected files: `include/core/hardware_profile.h` (`classifier_explicit` field),
  `src/core/hardware_profile.c` (sets it), `src/core/gguf_loader.c` (materialization +
  `f32_to_bf16_round`), `src/transformer/forward.c` (dispatch), `src/cli/main.c` (removed the
  now-obsolete no-op warning).
- Detection: user explicitly rejected both the "noise floor" explanation and the warning-only fix,
  in two separate rounds of pushback.
- Prevention rule (unchanged, still holds): when multiple configurations of a flag measure
  *identically*, check whether the flag reaches the code path being measured before blaming
  environment noise. New rule from this round: when a bug is found and a full fix is judged "too
  large" to take on unprompted, flagging it explicitly (as this session did) is the right call *only
  as a proposal* — it is not a substitute for doing the fix once asked, and the flagged concern
  itself may be smaller than estimated (this fix touched 4 files, not a full architecture change).

### 2026-07-16 — Underlying virtualized host was recycled mid-session, invalidating a same-host performance comparison
- Summary: while investigating the classifier-tok/s question above, `/proc/uptime` showed this
  Firecracker microVM had been running only ~5 minutes, despite the conversation's own benchmark
  timeline spanning hours. The thread-sweep numbers (2.74 tok/s @ t=4) and the classifier-sweep
  numbers (1.07-1.09 tok/s) were measured on what the engine's own hardware profiler confirms were
  *different* machines in practice: L2 cache 2048→1024 KiB/core, L3 260→33 MiB, DRAM bandwidth
  14.0-17.3→9.9-12.3 GB/s between the two sweeps. This is real, verifiable hardware drift, not
  measurement error — but (see the entry above) it was NOT the primary explanation for
  BF16≈INT4≈INT8; that was the no-op dispatch bug. Both things are true at once: the classifier
  flag never took effect for this model, *and* the underlying host changed between sweeps.
- Detection: `cat /proc/uptime` compared against the session's own wall-clock timeline.
- Prevention rule: on sandboxed/cloud dev environments, a same-session "before/after" hardware
  comparison is not automatically apples-to-apples — check `/proc/uptime` (or equivalent) when a
  performance number looks surprising, especially after a long gap of unrelated heavy work
  (multiple full compiler rebuilds, ASan test suites, etc.) between the two measurements being
  compared, since that gap is exactly when environment recycling is likely to have happened.

### 2026-07-16 — Startup banner now matches llama.cpp: always shown in a real TTY, not just interactively
- Summary: project-zero's animated ASCII banner was gated on `stdout_is_tty && (server_mode ||
  !prompt)` — shown for the interactive REPL and `--server`, suppressed for one-shot `--prompt`
  runs (deliberately modeled on Claude Code's own CLI convention, per the removed comment). User
  asked why llama.cpp's benchmark screenshots showed its banner even in one-shot mode. Read
  llama.cpp's actual source (`tools/cli/cli.cpp:429`, `console::log("%s\n", LLAMA_ASCII_LOGO)`) —
  it has no such gate at all; the banner is unconditional regardless of `-p`/`--single-turn`.
- Correction: changed the condition to just `stdout_is_tty` (`src/cli/main.c`) — the banner now
  shows for any real-terminal invocation, one-shot or not, matching llama.cpp's actual behavior and
  keeping benchmark screenshots self-identifying. Piped/redirected output (not a TTY) still gets
  plain text, so scripted/automated usage is unaffected.
- Verification: confirmed via a real pty capture (not just reading the source) that (1) the old
  code's interactive-mode banner display actually worked before this change, and (2) the new code
  shows the banner with `--prompt` set too, both by directly running the binary through `script`
  and inspecting the captured raw output.
- Affected files: `src/cli/main.c`.

### 2026-07-16 — Pre-existing compiler warnings across the codebase, fixed on explicit reminder of the bug-fix policy
- Summary: while doing the two fixes above, `make clean` + full gcc/clang rebuilds surfaced a batch
  of pre-existing warnings unrelated to either fix — initially noted as "pre-existing, not a
  regression" and left alone. User explicitly invoked the project's own bug-fix policy ("even if
  something is preexisting, you are not allowed to leave it as it is"), so all were fixed in the
  same pass rather than deferred:
  - `src/cli/main.c`: unused `simd_backend`/`free_ram` locals (the real RAM-aware sizing already
    happens later via a fresh post-model-load `tn_get_free_ram()` call — this local was dead, not a
    missing wire-up); `void *` pointer arithmetic on `mf.data` (cast to `char *` first).
  - `src/core/weights.c`: three `if (a) x=b; if (c) x=d;` pairs on one line (misleading-indentation
    warning) — correct logic, just reformatted onto separate lines.
  - `src/core/unpack_avx2.c`: two dead scratch variables (`shift_amounts`, `shift32`) explicitly
    marked "dummy" / superseded in their own comments, left over from writing the function.
  - `src/math/matmul_q4k.c`: `hsum8_epi32` fully dead (superseded by inline hsum code elsewhere,
    removed); `q4k_decode_scales_raw` only used by the scalar (non-AVX2) fallback, now compiled
    only under `#if !TN_HAS_AVX2` instead of unconditionally.
  - `tests/test_harness.h`: the three test-counter statics aren't used by every test file that
    includes the header (e.g. audit-style files with their own pass/fail output) — marked
    `__attribute__((unused))` since the header provides them unconditionally by design.
  - `tests/test_simd_vnni.c`: a tautological `q[i] > 127` check on an `int8_t` (its own max value —
    can never be true), removed.
  - `tests/test_forward.c`: dead helper `fill_pattern_i8`, never called, removed.
  - `tests/forensic_audit_suite.c` (10), `tests/test_vision_components.c` (5),
    `tests/test_redbox.c` (1): K&R-style `foo()` no-prototype declarations → explicit `foo(void)`.
  - `tests/test_vision_e2e.c`: implicit `int`→`float` narrowing of `RAND_MAX` in `rand() /
    RAND_MAX` → explicit `(float)RAND_MAX` cast (same rounding, no behavior change, just no longer
    silent).
  - `src/multimodal/image_load.c`: one warning from the vendored `stb_image_resize2.h` (third-party
    code) — suppressed via `#pragma GCC diagnostic push/ignore/pop` around its include rather than
    patching the vendor file, to avoid merge friction on future vendor updates.
- Verification: `make clean` + full gcc and clang release/test/debug, plus a from-scratch
  ASan/UBSan run with `$(LIB_OBJS)` genuinely instrumented (not just test files) — all green, zero
  warnings, zero failures, for both compilers.
- Prevention rule: "pre-existing and unrelated to the current task" is never sufficient reason on
  its own to leave a warning or bug in place — the project's own rule requires fixing it in the
  same pass unless it's a genuinely large architectural change (and even then, only after flagging
  it explicitly, not silently skipping).

### 2026-07-16 — CPUID lied about AVX-512VBMI on this virtualized host: SIGILL crash on every first-time calibration (and any `--classifier` use)
- Summary: while running a `--classifier` sweep for benchmark documentation, every invocation
  crashed with `SIGILL` ("illegal instruction"), reproducibly, inside `tn_calibrate()`. Root-caused
  under `gdb` (backtrace + disassembly at the exact faulting `$rip`) to a `vpermi2b`-family
  AVX-512VBMI byte-permute instruction. Both this build's compile-time detection (`-march=native`
  → `__AVX512VBMI__` → `TN_HAS_AVX512VBMI=1`) **and** the engine's own runtime CPUID probe
  (`cpu_features.c`: `f->avx512vbmi = (ecx>>1)&1`, printed "AVX-512 VBMI : YES" in every prior run
  this session) agreed VBMI was available — but actually *executing* a VBMI instruction faults on
  this host. This is a Firecracker microVM (confirmed via `dmesg`); the hypervisor's CPUID leaf
  advertises a feature bit the underlying execution unit cannot actually retire — a known class of
  virtualization CPUID-passthrough bug, not something either compile-time or CPUID-only runtime
  detection can catch.
- Why it wasn't caught earlier: this session's Q2_0/tokenizer work (and the `bitunpack2_vnni.h`
  file this same session added the VBMI fast path to) never happened to exercise the VBMI code
  path — Q2_0 inference apparently hit the SSE fallback path in practice, or got lucky with
  dead-code-adjacent scheduling. The crash only surfaced via `tn_calibrate()`'s Phase-2 classifier
  benchmarking (which profiles bf16/int8/int4 unconditionally, regardless of what `--classifier`
  the user actually requested) and via `parallel_ternary_matmul_packed`'s VNNI pre-quantization
  fast path (itself only reachable once `TN_FORCE_BACKEND=scalar`-style calibration testing forces
  a code path real inference doesn't normally take) — both call chains ultimately reach VBMI-gated
  unpack code with no runtime safety net. Two independent call sites hit the identical class of bug:
  `include/math/bitunpack2_vnni.h` (Q2_0/ternary-packed 2-bit unpack, this session's own new file)
  and `src/math/parallel_matmul.c`'s `matmul_i4_task` (pre-existing INT4 classifier unpack).
- Root cause: both call sites gated their VBMI-vs-fallback code selection with `#if
  TN_HAS_AVX512VBMI` alone — a **compile-time-only** macro — with no accompanying runtime check,
  so there was no way to fall back to the safe SSE/AVX2 path even though the codebase already has
  a proper runtime CPU-feature-detection module (`cpu_features.c`) that could have been consulted.
- Fix: added a real **execution-verified** runtime check in `cpu_features.c`
  (`verify_avx512vbmi_executable()`) — installs a `SIGILL` handler via `sigaction`, executes one
  real `_mm512_permutexvar_epi8` under `sigsetjmp`/`siglongjmp`, and downgrades
  `f->avx512vbmi` to `false` if it faults (or produces a wrong result) — run once, at startup, only
  when the raw CPUID probe already said VBMI was present. Converted both consumer call sites from
  compile-time-only branching to compiling **both** implementations always (whenever baseline
  AVX-512VNNI is available) and dispatching between them via this verified runtime flag: renamed
  `bitunpack2_vnni.h`'s two variants to `tn_unpack64_to_wenc_u8_vbmi`/`_sse` behind a small runtime-
  dispatching wrapper (cached per-TU `static int`, same pattern as `tn_simd_init()`'s one-time
  probe); `matmul_i4_task` now hoists `bool use_vbmi_i4 = tn_cpu_features_detect()->avx512vbmi;`
  once per task and branches on it inside the per-row loop instead of `#if/#else`.
- Detection: `gdb -batch -ex run -ex bt -ex "disassemble $rip-100,$rip+30"` on the crashing binary,
  after confirming reproducibility with `dmesg | grep "trap invalid opcode"` (deterministic fault
  offset across multiple runs, ruling out a rare/racy heisenbug).
- Correction: see fix above; verified the exact crash scenario (`--classifier int4/int8/bf16` with
  a cleared calibration cache, forcing fresh calibration) no longer crashes — calibration now
  completes both phases cleanly end to end.
- Prevention rule: on x86, a CPUID-reported feature bit is a *claim*, not a *guarantee*, especially
  inside a hypervisor/microVM — any code path gated on an advanced ISA extension (VBMI, AMX, etc.)
  that could plausibly run inside a VM should verify real execution once at startup (SIGILL-trapped
  self-test) rather than trusting CPUID alone, and that verified flag — not the raw compile-time
  macro — is what every consumer must branch on. A `#if COMPILE_TIME_MACRO` with no runtime
  fallback is only safe for ISA tiers guaranteed by the OS/ABI baseline; anything gated by dynamic
  CPUID needs a dynamic (and, for advanced extensions, execution-verified) escape hatch.

### 2026-07-16 — Both previously-flagged items fixed on user pushback; `make test` alone never actually ran ASan/UBSan over library code, which hid 2 more real bugs
- Summary: user directly challenged the earlier "flag, don't fix" calls on the Q2_0 batch/MoE VNNI
  path and the byte-level-BPE detokenizer ("Why did u not fix the remaining 2?"). Both are now
  fixed (see below). While re-verifying with a genuinely ASan/UBSan-instrumented full test suite
  (see the build-methodology finding below), 2 more real, independent, pre-existing memory-safety
  bugs surfaced and were fixed in the same pass, per the bug-fix policy.
- **Fix 1 — Q2_0 batch/MoE VNNI path**: added `parallel_matmul_q2_0_batch_vnni()` to
  `src/math/matmul_q2_0_vnni.c` (same w_enc bias trick as the single-matrix path, per-expert
  quantization buffers heap-allocated since expert count `k` is a runtime value), wired into
  `src/math/matmul_q2_0.c`'s `parallel_matmul_q2_0_batch()` with the same VNNI-first/portable-
  fallback dispatch as the single-matrix function. Turned out to be **dead/unreachable code
  today** — `grep` confirmed `parallel_matmul_q2_0_batch` has no real caller anywhere in the
  engine (`moe_ffn.c` only dispatches q4k/q5_1/q5_0/q8_0 batch variants; no Q2_0-MoE model is
  wired up yet) — so the earlier "not on the measured hot path, so left slow" justification was
  true but not actually a reason to defer: there was no real tradeoff being avoided, just
  unfinished work. Verified via direct synthetic unit tests in `tests/test_q2_0_matmul.c`
  (`test_batch_matches_single_matrix_path`, `test_batch_mixed_zero_activation` — batch output
  compared against the already-verified single-matrix path called once per expert, since there's
  no real end-to-end caller to test through).
- **Fix 2 — byte-level BPE detokenizer**: rewrote `src/tokenizer/tokenizer_decode.c` with the
  full 256-entry GPT-2 byte<->unicode reverse table (`g_bpe_cp_to_byte[324]`, codepoints
  0x000-0x143) and a UTF-8 codepoint decoder, replacing the old 2-case `clean_bpe_string()`. The
  originally-assumed blocker ("needs a stateful multi-byte-UTF-8 accumulator across calls") turned
  out to be **wrong** on closer inspection: since the function reverse-maps codepoints back to raw
  *bytes* (not characters) and callers already concatenate each call's output byte-for-byte, a
  multi-byte UTF-8 character's raw bytes reassemble correctly purely from concatenation — no
  cross-call state needed. The real complexity was smaller than the original deferral assumed.
  Also fixed the BOS-leading-space-strip check while in this code: it checked for a literal `' '`
  byte, which only matches this project's native/legacy binary tokenizer format (literal text) —
  GGUF byte-level-BPE vocabs (`tokenizer_gguf.c`) store the same leading space as the 2-byte `Ġ`
  marker (0xC4 0xA0), which the literal check never matched, so BOS-adjacent leading spaces were
  never stripped for GGUF-loaded models. Fixed to check both forms (native format's test coverage
  in `test_tokenizer.c` proves the literal-space path still works unchanged). New test coverage:
  `test_tokenizer_decode_byte_level_space`, `_latin1`, `_multibyte_emoji` (the exact ✅ mojibake
  case, split across 3 synthetic single-byte tokens the way a real tokenizer would), `_after_bos`.
- **Build-methodology finding**: this Makefile's generic `build/%.o: src/%.c` rule uses
  `$(CFLAGS)` (make-variable, not hardcoded), so `debug:`/`release:` targets recursively invoke
  `$(MAKE)` with explicit `CFLAGS="..."` overrides — but `test:` does **not**; it uses whatever
  `CFLAGS` is already in effect (default: `CFLAGS_RELEASE`). Meanwhile the *test-binary* pattern
  rule (`build/tests/%: ... ; $(CC) $(CFLAGS_DEBUG) ...`) is hardcoded to always use debug/ASan
  flags for the test `.c` file itself, regardless of what built `$(LIB_OBJS)`. Net effect: a plain
  `make test` (including the documented canonical sequence `make release && make test && make
  debug`) compiles every test file with ASan/UBSan, but links against whatever `$(LIB_OBJS)`
  already exist on disk — which, after a preceding `make release`, are **release-mode, not
  instrumented**. ASan's malloc/free interposition is process-wide once *anything* links libasan,
  so heap corruption in release-compiled library code is still often caught, but this is weaker
  coverage than it looks and is NOT what `.claude/rules/tests.md` describes ("`make test` ...
  under ASan/UBSan" — true for the test file, not for `$(LIB_OBJS)` in this ordering). Separately,
  because make's staleness check is mtime-based (not flag-aware), running `make debug` right after
  `make release && make test` is **frequently a silent no-op** — the `.o` files are already
  "up to date" relative to unchanged `.c` sources, so the debug/sanitizer flags never actually get
  applied, and `make debug` reports success while leaving the release-mode binary untouched. This
  is not a regression from anything in this session — it's a pre-existing structural gap in the
  Makefile, discovered while trying to get *real* ASan/UBSan coverage of the code touched by this
  entry's two fixes. Verified real coverage instead via `make clean` followed by a single `make`
  invocation with `CFLAGS`/`CXXFLAGS`/`LDFLAGS` all explicitly overridden to the debug/sanitizer
  values before `test`, forcing every `$(LIB_OBJS)` and test binary to be freshly compiled and
  linked with instrumentation in one consistent invocation.
- **Bug found via the above (1) — heap-buffer-overflow in the AVX-512BW LUT ternary kernel**:
  `lookup_and_acc()` in `src/math/ternary_matmul_lut_avx512bw.c` loaded a full 64-byte
  (`_mm512_loadu_si512`) vector of packed weight bytes per 32-column block, but only ever used the
  low 32 bytes (`_mm512_extracti32x8_epi32(abs_v, 0)`) — the upper half was dead computation, not
  just wasted bandwidth. For interior column blocks this silently over-read into the next K-group's
  row of the same buffer (wrong data used nowhere, since only the low 32 bytes are consumed, so
  numerically harmless); for the **last** column block of the **last** K-group, it read 32 bytes
  past the actual end of the packed-weight allocation (`P`, sized exactly `(K/5)*N` bytes, no
  padding) — a real heap-buffer-overflow. Confirmed via ASan on `test_lut_matches_scalar_full_blocks`
  (K5=8, N=64, P=512B exactly — the read window `[480,544)` exceeds the 512-byte allocation by
  32 bytes). Fixed by loading exactly the needed 32 bytes via `_mm256_loadu_si256` +
  `_mm256_abs_epi8` + `_mm256_movepi8_mask` instead of the 512-bit load, removing the dead upper
  half entirely rather than just masking it off.
- **Bug found via the above (2) — test harness under-allocation in `test_moe.c`**: `moe_gate_w[l]`
  is stored as a `tn_i8*` pointer but `moe_ffn.c` casts it to `const float*` before calling
  `moe_router_forward()` (gate weights are raw F32, unlike the ternary-quantized expert FFN
  weights — see that file's own comment: "Gate weight is w->moe_gate_w[layer] — F32
  [num_experts × dim]"). `test_moe.c`'s `test_moe_ffn_output_finite` allocated this buffer with
  `calloc(dim*ne, sizeof(tn_i8))` (1 byte/element) instead of `sizeof(float)` (4 bytes/element) —
  a 4x under-allocation that the router's AVX-512 F32 SIMD load read past. This is a test-harness
  bug, not a source bug; fixed the allocation size in the test.
- Detection: user pushback on the original deferral decision, prompting genuine implementation
  rather than continued justification; the 2 new bugs surfaced only once library object files
  were actually sanitizer-instrumented during a test run (see build-methodology finding above).
- Correction: see each fix above. `make release`/`make test`(release-mode)/full ASan+UBSan test
  run with genuinely instrumented `$(LIB_OBJS)`/`make debug` (from clean) all green for gcc and
  clang.
- Prevention rule: when a deferral decision rests on "this isn't on the hot path" or "this needs
  a bigger rewrite than it's worth right now," verify both claims concretely (grep for real
  callers; sketch the actual minimal fix) before accepting them — both turned out to be wrong
  here in ways that would have been cheap to check upfront. Separately: a Makefile's `test` target
  claiming ASan/UBSan coverage is only as strong as its actual object-file provenance — verify
  what compiled `$(LIB_OBJS)` before trusting a "tests pass under sanitizers" claim, especially in
  a project with a shared `build/` directory across release/debug configurations and no flag-hash
  staleness tracking.

## Entry template (copy this)
```text
### YYYY-MM-DD — <short title>
- Summary: <what went wrong>
- Root cause: <why>
- Affected files/modules: <paths>
- Detection: <test / CI job / ASan / review>
- Correction: <the fix>
- Prevention rule: <durable rule; also added to engineering-rules.md / adapters if durable>
```

---

### 2026-07-16 — Q2_0 matmul was 1% of this host's own bandwidth ceiling; VNNI kernel closes it (~29x)
- Summary: project-zero measured ~0.11-0.12 tok/s on the real Ternary-Bonsai-27B model, against
  the engine's own hardware profiler's computed ceiling of ~17 tok/s (100% DRAM bandwidth) for
  this host/model — i.e. running at roughly 1% of what this host can actually do. The reference
  engine (PrismML-Eng's llama.cpp fork) was *also* far from that ceiling (~0.9-1.2 tok/s), which
  in hindsight was the tell: this is a genuinely fresh (2-day-old at the time) quantization
  format, so neither engine had a tuned kernel for it yet — not a hardware limit.
- Root cause: `matmul_q2_0.c`'s only kernel decoded each 128-element Q2_0 block into a stack
  float buffer, then ran an AVX2 FMA reduction — correct, but this project already has a proven,
  much faster pattern for exactly this situation (`ternary_matmul_packed_vnni.c`'s AVX-512 VNNI
  "w_enc bias trick": `dpbusds(w_enc_u8, q_x_i8) = dot(w,q_x) + sum(q_x)`, so
  `true_dot = result - sum_qx`) that was never applied to Q2_0, despite GGUF Q2_0's
  code-to-value mapping (0/1/2/(3) -> -1/0/+1/(+2), i.e. `w_enc = w+1`) being bit-for-bit
  identical to this project's own native packed-ternary format that pattern was written for.
- Affected files/modules: new `src/math/matmul_q2_0_vnni.c` (the fast path, guarded
  `#if TN_HAS_AVX512VNNI`), new `include/math/bitunpack2_vnni.h` (the 2-bit unpack primitive,
  extracted out of `ternary_matmul_packed_vnni.c` so both kernels share one implementation
  instead of two copies of the same bit-trick), `src/math/matmul_q2_0.c` (now the portable
  fallback: non-VNNI hosts, or any input shape the VNNI kernel declines), new
  `tests/test_q2_0_matmul.c` (17 cases; a first attempt at this test used *raw* float x as the
  reference, which produced false failures — see below), `Makefile`/`CMakeLists.txt` (new file's
  build rules, mirroring the sibling VNNI kernel's exactly).
- A meta-mistake caught while writing the test: the first test compared the VNNI kernel's output
  against a reference computed with the *raw, unquantized* float activations. VNNI hardware
  fundamentally requires int8 operands, so the kernel necessarily quantizes activations first —
  comparing against the un-quantized reference conflates that expected, by-design quantization
  error with a real kernel bug, and produced 3 "failures" that were actually just wide
  (non-realistic-magnitude) synthetic test inputs making the expected error visible. A one-hot
  activation probe (`x[j]=1, everything else 0`, sweeping every `j`) proved the bit-unpack/decode
  itself was bit-exact correct — the fix was rewriting the reference to quantize x the same way
  the kernel does (`quantize_row_to_i8`) and compare against *that*, isolating "is the VNNI math
  right" from "int8 quantization is lossy by design."
- Detection: `docs/ai/mistakes.md`'s own prior entry (this session's earlier Qwen 3.6 work)
  already flagged this as a known, deliberately-deferred performance limitation; fixed now on
  explicit user request, verified end-to-end on the real model (see decision-log.md for the
  before/after numbers and the exact-sampled-token-sequence correctness check).
- Correction: see Affected files above.
- Prevention rule: when a new SIMD kernel's correctness test uses int8/quantized intermediate
  representations, the reference must replicate that same quantization step — comparing against
  full float precision measures quantization error, not kernel correctness, and produces
  misleading test failures on wide-range synthetic inputs while passing on narrow ones (which is
  exactly backwards from what a test should do). A one-hot/basis-vector probe is a fast, precise
  way to distinguish "the decode is wrong" from "the accumulated numeric approximation is
  (expectedly) different" when a full-vector test fails ambiguously.

### 2026-07-16 — FLAGGED, NOT FIXED: byte-level BPE detokenizer only reverses 2 of ~256 GPT-2 byte remappings
- Summary: found incidentally while reviewing a real-model output screenshot — a single ✅ emoji
  in the model's own "thinking" trace rendered as mojibake (`âľħ`) instead of the correct
  character. `src/tokenizer/tokenizer_decode.c`'s `clean_bpe_string()` only reverses two of
  GPT-2's byte-level-BPE unicode remappings (`Ġ`->space, `Ċ`->newline). The real GPT-2 tokenizer
  scheme remaps *all* 256 possible raw bytes to printable-range unicode codepoints (a fixed,
  well-known permutation: printable ASCII/Latin-1 map to themselves, the ~68 unprintable byte
  values map to codepoints U+0100 upward) — any raw byte in that ~68-value hidden range,
  including every byte of a multi-byte UTF-8 character (emoji, CJK text, box-drawing, etc.) that
  happens to land in it, decodes wrong today.
- Root cause: `clean_bpe_string()` was written to handle the two remappings a plain-ASCII/Latin-1
  chat transcript actually exercises, not the full byte-decoder table — reasonable when only
  ASCII text had been verified, incomplete now that a real run produced non-ASCII output.
- Why flagged instead of fixed in this pass: this is a **pre-existing bug, unrelated to the
  Qwen 3.6 work** (the same `tokenizer_decode()` path is shared by every model this engine
  supports, so it already affects any model emitting emoji/CJK/other non-Latin-1 text — this
  session's testing just happened to be the first to produce a non-ASCII character and notice).
  Fixing it properly needs: (1) the full 256-entry GPT-2 byte<->unicode reverse table, and more
  importantly (2) a stateful multi-byte-UTF-8 accumulator across `tokenizer_decode()` calls,
  since a single multi-byte character's raw bytes can be split across multiple separate BPE
  tokens (multiple calls) — a genuinely stateful change to a `__thread`-buffer-based function
  that's on the hot path for *every token of every model*, not a contained, low-risk fix like the
  ones above. Per engineering-rules.md's bug-fix policy ("only defer for a genuinely large
  architectural change, and flag that to the user explicitly instead of silently skipping it") —
  this qualifies: rushing a stateful rewrite of a shared, heavily-exercised core path without
  dedicated test coverage risks a real regression across every existing model/test, which is a
  worse outcome than a narrow, understood, flagged cosmetic gap.
- Affected files/modules: `src/tokenizer/tokenizer_decode.c` (not yet modified).
- Detection: visual review of a real-model output screenshot (`project-zero-full.png`) — not
  caught by any existing test, since none exercise non-ASCII/emoji output.
- Correction: NOT APPLIED at the time this entry was written. **Superseded**: fixed the same day
  after user pushback — see the 2026-07-16 entry at the top of this file ("Both previously-flagged
  items fixed on user pushback...") for the actual fix and why the "stateful accumulator" blocker
  assumed here turned out not to be necessary.
- Prevention rule: a byte-level-BPE detokenizer needs the *complete* reverse byte table, not just
  the couple of remappings a given test corpus happens to touch — ASCII-only test coverage will
  never catch this class of gap. If/when this gets fixed, verify against real multi-byte UTF-8
  output (emoji, CJK) specifically, and add it as a permanent test case (something this engine's
  test suite currently has zero coverage for).

### 2026-07-16 — `loop.previtem`/`loop.nextitem` documented as supported, never implemented; 2 more real gaps
- Summary: this session's own earlier chat_template.h update (same day, during the Qwen 3.6 work)
  claimed `loop.previtem`/`loop.nextitem` were supported — they were never actually set anywhere
  in the `NT::For` exec() case. The real Qwen 3.6 template uses both
  (`loop.previtem.role != "tool"` / `loop.nextitem.role != "tool"`) to detect tool-response
  message boundaries in multi-turn tool-calling conversations. Found via explicit re-audit
  ("fix all shortcomings") rather than a failing test — nothing had exercised the tool-role path
  yet, so the gap between the doc comment and the code was silent.
- Root cause: documentation written aspirationally (matching real Jinja's `loop` object surface)
  without cross-checking every field was actually implemented.
- Also fixed in the same pass, found while auditing this file's other "not supported" list against
  what the real template's tool-calling section actually needs:
  1. Tuple-unpacking for-loops (`{% for k, v in dict|items %}`) previously discarded the second
     loop variable entirely (`parse_for` only ever captured one name) — no way to bind both.
  2. No `|items` filter existed at all (needed to turn a dict/namespace Object into `[k,v]` pairs
     for the above to iterate over).
  3. Method calls parsed correctly off a variable (`content.split(...)`) but desynced the parser
     when called directly on a literal (`'x'.upper()`) — `parse_primary`'s postfix-chain loop
     (`[key]`/`.attr`/`(args)`) only applied after the `Ident` case, not after string/int/bool/
     none literals. Not exercised by the real template (it only calls methods on variables), but
     a real, fixable gap — parse_primary now builds any primary first, then applies the postfix
     loop uniformly regardless of what kind of primary it was.
- Affected files/modules: `src/tokenizer/chat_template.cpp` (`parse_for`, `parse_primary`,
  `NT::For`'s exec() case, `items` filter in `NT::Filter`'s exec() case),
  `include/tokenizer/chat_template.h` (corrected the doc comment to match reality),
  `tests/test_chat_template.c` (3 new cases: items+tuple-unpacking, previtem/nextitem, method
  call off a variable still works post-refactor).
- Detection: explicit re-audit against the real template's tool-calling section, prompted by the
  user asking whether any shortcomings were still undocumented/pending.
- Correction: see Affected files above.
- Prevention rule: when a doc comment claims a feature is supported, that claim needs the same
  verification bar as the code itself — either a test proves it, or don't claim it. An
  undocumented gap is at least honest; a *mis*documented one is worse, because it looks resolved
  and won't get re-audited until something downstream silently breaks.

### 2026-07-16 — Qwen 3.6 (Ternary-Bonsai-27B) integration: 6 real bugs, found via a real model + a real reference engine
- Context: implementing Qwen 3.5/3.6 hybrid Gated-DeltaNet + Gated-Attention support end-to-end
  (new files: `src/transformer/qwen35_attention.c`, `src/core/qwen35_run_state.c`,
  `src/math/matmul_q2_0.c`) and running the actual downloaded `prism-ml/Ternary-Bonsai-27B-gguf`
  through it. Every bug below was found only because the *real* model was actually run to
  completion (not just compiled/unit-tested) and, for the last one, only because a second,
  independently-implemented reference engine (a from-source build of PrismML-Eng's `llama.cpp`
  fork, `prism` branch) was available to run the identical prompt side-by-side. This is a
  concrete case for the project's "verify with a real end-to-end run, not just tests" principle
  (see the 2026-07-15 API entry below) generalizing beyond the HTTP layer.

  1. **Chat-template parser: keyword-argument call syntax spun forever, allocating AST nodes,
     until OOM.** `namespace(value=0)` and `namespace(multi_step_tool=true, last_query_index=...)`
     (used by Qwen 3.6's real `chat_template.jinja` to seed loop state) hit the call/filter
     argument-list parser's `while (!Rparen) { push_back(parse_expr(p)); ... }` loop. `=` is not a
     valid expression-start token, so `parse_expr` fell through to `parse_primary`'s literal-none
     fallback *without consuming any token* — the loop never terminated, allocating a new AST node
     every iteration: a real, reproducible multi-GB-in-seconds OOM on the actual downloaded GGUF's
     template (confirmed via a standalone test harness against `chat_template.cpp` directly,
     bypassing the ~100s full-engine cycle — RSS grew ~140MB/s with a fixed stack depth, proving a
     non-advancing loop, not runaway recursion). Fixed by wrapping call/filter arguments in an
     `NT::Kwarg` node (`parse_call_arg()`) that consumes `name =` before parsing the value — this
     is also what actually stops the OOM, since it guarantees forward progress — plus a
     forward-progress assertion (`p.pos == before` → throw) in both argument loops as defense in
     depth against the next unanticipated non-advancing construct.
  2. **Chat-template parser: `{% macro %}` bodies were skipped entirely (never executed), so every
     message's content — routed through Qwen 3.6's `render_content` macro — rendered as empty
     string.** This silently produced a syntactically-valid but content-free prompt (`<|im_start|>
     user\n<|im_end|>`) with no crash, which would have made any inference benchmark meaningless.
     Fixed by actually parsing (`parse_macro()`, new `NT::MacroDef`/`NT::Param` node types) and
     invoking macros (positional/default/keyword parameter binding, executed in the macro's
     *definition* scope per real Jinja semantics, output captured into a local string and returned
     as the call's value) instead of skipping them.
  3. **Chat-template parser: `{% set ns.attr = expr %}` (dotted target) overwrote the *whole* `ns`
     namespace object with the RHS value instead of mutating one field**, because `parse_set` only
     ever parsed a single bare identifier as the assignment target. Real chat templates mutate a
     `namespace()` object's fields in exactly this way (`ns.multi_step_tool = false`). Fixed by
     parsing a dotted path into `Node.sval` (`"ns.attr"`) and, in `NT::Set`'s exec() case, walking
     to the target var via a new `Scope::get_ref()` and mutating `target->obj[attr]` in place.
  4. **Chat-template lexer: `-%}`/`-}}` whitespace-control used a single `strip_next` flag
     consumed by whatever the *next* lexed Text token happened to be** — correct only when a tag
     is immediately followed by literal text. When two tags are source-adjacent with nothing
     between them (`{%- endmacro -%}{{- foo }}`), the flag survived past the empty gap and
     stripped leading whitespace off a *later, unrelated* text run instead of the (empty)
     whitespace actually following the first tag. Found via a test comparing exact rendered
     output (`Hello World! Hello Zig?` came out as `Hello World!Hello Zig?`, a real, silent
     one-space corruption). Fixed by consuming the stripped whitespace directly from the source
     cursor at the point the tag closes, instead of deferring to the next Text token.
  5. **`q35_run_state_alloc()`'s own 600MB RAM-budget clamp on `max_seq_len` never propagated back
     to `s->max_seq_len`.** `run_state_alloc_ex()` sets `s->max_seq_len` to the *original,
     unclamped* seq_len earlier in `main.c`; `q35_run_state_alloc()` then computes a *smaller*
     local `max_seq_len` to fit its fixed budget and allocates `q35_key_cache`/`q35_value_cache`
     at that smaller size — but never updated `s->max_seq_len`. `qwen35_attention.c`'s cache-offset
     arithmetic (`(kh * s->max_seq_len + pos) * head_dim`) trusted the stale, larger value as the
     buffer's stride, writing out of bounds for any `kh>0` on literally the first full-attention
     layer of the first generated token. Manifested two different ways depending on what the wild
     write landed on: a reproducible SIGSEGV inside `qwen35_attention_forward`'s `memcpy` (caught
     via `gdb -batch -ex run -ex bt`), and, in one run, a genuine kernel OOM-kill (`anon-rss:
     15.9GB`) when the same out-of-bounds writes happened to fault in a large span of fresh
     anonymous pages before hitting a truly unmapped one. Fixed by assigning
     `s->max_seq_len = max_seq_len;` right after the budget-clamp block, so every consumer sees
     the same (correctly-allocated-against) value.
  6. **Gated DeltaNet's depthwise causal conv1d read `ssm_conv1d.weight` with a transposed
     layout**, indexing it as `[conv_k][conv_dim]` (tap-major: `kernel[i*conv_dim+c]`) when the
     tensor's actual GGUF shape is `[conv_k, conv_dim]` in `ne[]` order — i.e. `ne0=conv_k` is the
     *fast/contiguous* axis, so the real physical layout is channel-major:
     `kernel[c*conv_k+i]`. Confirmed from the real file's own tensor dims
     (`blk.0.ssm_conv1d.weight [4, 10240]`) and cross-checked against llama.cpp's
     `create_tensor(..., {ssm_d_conv, conv_dim}, ...)`, which declares dims in the same `ne0`-first
     order. This silently read the wrong tap weight for every (tap, channel) pair outside the
     accidental overlap on every one of the 48 linear-attention layers, corrupting every
     DeltaNet layer's q/k/v inputs while still producing finite, plausible-looking activations
     (no NaN, no explosion, "max_abs" growing across layers the way transformer residual streams
     normally do) — the *only* externally visible symptom was that greedy decoding immediately
     picked EOS as the very first generated token for every prompt tried. This is the one bug in
     this list that pure code review against the reference source did not catch on its own: the
     reference's math (decay/delta-rule/readout/gates) all matched exactly on inspection: it took
     actually building and running PrismML-Eng's `llama.cpp` fork on the *identical* file and
     prompt, getting coherent output ("Here's a thinking process: 1. **Identify the User's
     Question**...") where project-zero got instant EOS, to prove there *was* a remaining bug
     worth hunting for, and confirming the tensor's physical `ne[]` layout (not just its logical
     shape) was the final, decisive check.
- Affected files/modules: `src/tokenizer/chat_template.cpp` (parser/lexer, items 1-4),
  `src/core/qwen35_run_state.c` (item 5), `src/transformer/qwen35_attention.c` (item 6),
  new test `tests/test_chat_template.c` (18 cases covering items 1-4 and pre-existing behavior).
- Detection: a standalone C++ test harness linking only `chat_template.cpp` (bypassing the ~100s
  full-engine load cycle) for items 1-4; `gdb -batch -ex run -ex bt` plus `dmesg` OOM-kill records
  for item 5; a second, independently-built reference engine run on the identical GGUF file and
  prompt for item 6.
- Correction: see per-bug descriptions above.
- Prevention rule: (a) any recursive-descent parser loop of the shape
  `while (!terminator) { consume_one(); }` needs an explicit forward-progress check
  (`pos == before → throw`), not just trust that every sub-parser advances — cheap insurance
  against the exact non-terminating-fallback class of bug in item 1; (b) a local budget/clamp
  computed against one field (here, a `max_seq_len` parameter) must be written back to every
  struct field other code trusts as ground truth for that same quantity — a clamp that only
  narrows the *allocation* and not the *indexing arithmetic* is worse than no clamp, because it
  turns a would-be large-but-valid allocation into a guaranteed out-of-bounds write; (c) for a
  novel from-scratch architecture port, matching the reference math/control-flow via careful code
  reading is necessary but *not sufficient* — GGUF tensor shapes are declared in `ne[]` order
  (`ne0` = fastest/contiguous), and an easy-to-miss class of bug is indexing a *correctly-shaped*
  tensor with the *wrong axis as the fast dimension*; the only way this was actually caught was
  building a second, independent reference implementation and running the identical input through
  both, then, once a divergence was proven real, checking every weight tensor's actual `ne[]`
  order (via a small `gguf_dump.py`) against every place this code indexes into it — do this
  systematically for *every* new tensor a novel architecture introduces, not just the ones that
  happen to look suspicious on a first pass.

### 2026-07-16 — --server mode's Ctrl+C never ran cleanup; fixing it exposed 2 more real bugs
- Summary: `--server` mode's shutdown path (`api_server_stop()` and all of `main()`'s later
  cleanup — `tokenizer_free`, `gguf_header_free`, `mapped_file_close`, etc.) had been dead code
  since forever: `main.c` called a bare `pause()` with no signal handler installed, so
  SIGINT/SIGTERM used the default disposition (immediate process termination) — `pause()` never
  actually returns under default disposition. Fixed by installing a `sigaction` handler
  (SIGINT + SIGTERM) that sets a `volatile sig_atomic_t` flag, and replacing the bare `pause()`
  with `while (!g_shutdown_requested) pause();`, scoped to only the `--server` block so
  REPL/one-shot Ctrl+C behavior (immediate kill) is unchanged. Verified: server now exits 0 and
  prints "Shutting down..." on Ctrl+C, under gcc release, gcc debug (ASan/UBSan), and clang debug
  (ASan/UBSan) alike.
- **Making that dead code reachable for the first time immediately exposed two more real,
  previously-latent bugs** (this is exactly why "add the missing handler" isn't a one-line
  change — code that's never executed can hide anything):
  1. `api_server_stop()`'s `close(ctx->server_fd)` alone does not reliably wake the listener
     thread's blocking `accept()` call on Linux (POSIX explicitly leaves this unspecified; in
     practice it just hangs). Confirmed directly: sending SIGINT hung the process indefinitely
     (still running per `ps` well past any reasonable timeout) until fixed by calling
     `shutdown(ctx->server_fd, SHUT_RDWR)` *before* `close()` — the standard, reliable way to
     unblock a concurrent `accept()`.
  2. Testing the debug/ASan/UBSan build's server path (never previously done, since there was
     no reachable clean-shutdown path to test through) surfaced a genuine, unrelated UBSan
     finding: `src/tokenizer/tokenizer_gguf.c` read GGUF metadata numeric arrays (`scores`,
     `token_type`) via a raw `(const float *)`/`(const int32_t *)` pointer cast into the mmap'd
     file and direct array indexing — an unaligned load, since GGUF packs metadata byte-tight
     with no alignment guarantee for array start offsets. UBSan: "misaligned address ... requires
     4 byte alignment". Fixed both sites with `memcpy` into a local before use — the exact same
     idiom `gguf_reader.c`'s own `read_u32`/`read_u64` already use for scalar header fields, and
     that `str_cursor_next` already uses for string arrays; only these two numeric-array reads
     had skipped it.
- Affected files/modules: `src/cli/main.c`, `src/api/http_server.c`,
  `src/tokenizer/tokenizer_gguf.c`.
- Detection: (1) manual `kill -INT` test against a running `--server` instance — exit code and
  log output. (2) direct observation via `ps` that the process hung after SIGINT despite the
  signal handler firing. (3) UBSan output during a debug-build server test.
- Correction: see summary above for each of the three fixes.
- Prevention rule: **exercising a previously-dead code path for the first time is a real test,
  not a formality** — budget for finding and fixing whatever it turns up, not just confirming the
  originally-requested change compiles. This is a direct instance of the bug-fix policy: don't
  stop at the first fix found: keep testing until the whole newly-reachable path is clean.

### 2026-07-16 — Tokenizer + GGUF header cleanup skipped on the common code path (real leaks)
- Summary: a ~1.2MB ASan leak (49,186 allocations) appeared during Phase 22.5 verification.
  Initially, incorrectly, treated as "pre-existing and unrelated to this change" and merely
  documented rather than fixed — corrected after the user pushed back that pre-existing bugs
  found during any task must be fixed, not just logged (see decision-log.md, same date). Tracing
  it surfaced two distinct real bugs, both present since long before this session:
  1. `src/cli/main.c`'s final cleanup called `tokenizer_free(&t)` only `if
     (args.tokenizer_path)` — but `args.tokenizer_path` is only set when an external
     `--tokenizer <file>` is passed. The far more common path, `tokenizer_load_from_gguf()`
     auto-loading the tokenizer straight from the model's own GGUF metadata (used by every run
     in this session with no `--tokenizer` flag), populated the exact same `Tokenizer` fields
     but the guard skipped freeing them — leaking the entire vocab (49,152 strings), scores,
     sorted index, chat template, and special-token list on every single invocation.
  2. `GGUFHeader` (`src/core/gguf_reader.c`) heap-allocates a NUL-terminated copy for every
     `GGUF_VAL_STRING` metadata entry (`parse_meta_entry`, since on-disk GGUF strings aren't
     NUL-terminated) — but no free function for `GGUFHeader` existed anywhere in the codebase,
     so every string-typed metadata value (11 of them for this model) leaked too.
- Root cause (both): cleanup code was written for one loading path and not audited against the
  other; a data structure gained a heap-allocating field without a matching destructor ever
  being added.
- Affected files/modules: `src/cli/main.c`, `src/core/gguf_reader.c`,
  `include/core/gguf_reader.h`.
- Detection: `make debug` (ASan/UBSan) on a real model load — LeakSanitizer's exit-time report;
  confirmed both were present on the prior commit too (identical byte/allocation counts with and
  without the Phase 22.5 changes), so genuinely pre-existing, not introduced by this session.
- Correction: (1) call `tokenizer_free(&t)` unconditionally in the cleanup section — safe
  because `t` is `memset` to zero before either load path, and `tokenizer_free` already no-ops
  cleanly on a zeroed/already-freed struct (`free(NULL)`, `vocab_size == 0` loop). (2) added
  `gguf_header_free(GGUFHeader *hdr)` (frees only the `GGUF_VAL_STRING` entries' heap copies;
  array/tensor data are zero-copy mmap pointers, untouched), called from `main.c`'s cleanup path
  and both early-return GGUF-parse-failure branches.
- Prevention rule: when a struct gains a heap-allocating field, its free function must be
  added/updated in the same change, and audited against **every** code path that populates the
  struct, not just the one path being actively tested. See the new "Bug-fix policy" in
  `engineering-rules.md`: a leak found while working on something else still gets fixed, not
  just logged as a known issue.

### 2026-07-16 — Banner glyph separator rendered as a solid block, not a gap
- Summary: the new CLI startup banner (`src/cli/banner.c`, "PROJECT ZERO" block-font splash)
  rendered as an unreadable wall of `#` characters instead of legible letters when first
  captured via a raw `script(1)` terminal session.
- Root cause: `compose_banner()` joined each letter's glyph rows with a literal `' '` (space)
  separator character, but `print_glyph_row()` only treats the glyph data's `'.'` character as
  blank — any other character, including that literal space, is rendered as `'#'`. Every
  inter-letter gap therefore printed as filled instead of blank.
- Affected files/modules: `src/cli/banner.c` (`compose_banner`, `print_glyph_row`).
- Detection: manual raw `script(1)` capture + hand-tracing the composed row string against the
  expected per-letter glyph layout (not caught by compilation or any automated test, since the
  file has no dedicated unit test — this is terminal-rendering-only code, same class as
  `live_stats.c`).
- Correction: changed the separator from `' '` to `'.'` so it's treated as blank consistently
  with the rest of the glyph data.
- Prevention rule: when a rendering function has a single "this character means blank" rule,
  every code path that builds input for it (including separators/padding, not just the "real"
  content) must emit that same blank sentinel — never a different character that happens to look
  blank in source but isn't recognized by the renderer.

### 2026-07-15 — Live tok/s indicator overwrote the streamed response text
- Summary: the REPL's live tok/s status line (`\r` + overwrite + `\x1b[K`) clobbered the actual
  response text every single token, because both were written to the same terminal row with no
  forced newline between them — a screenshot taken for design QA showed the response reduced to
  a couple of stray characters, with the stats line sitting where the reply should have been.
- Root cause: `\r` moves the cursor to the start of whatever line it currently occupies; since
  streamed response tokens don't force their own line, the live-stats update and the response
  text shared a cursor position, so each stats redraw erased the response printed so far on that
  row.
- Affected files/modules: `src/cli/live_stats.c` (`tn_live_stats_render`).
- Detection: a real terminal screenshot taken for the Phase 22.4 design-QA pass — not caught by
  `tests/test_progress.c`/`test_color.c`/`test_md_render.c`, which test formatting logic in
  isolation, not interaction between two features writing to the same terminal row. A second,
  smaller mistake compounded this while fixing it: the first attempt used `"\x1b7"` as a single
  string-literal escape, which C parses greedily as one (invalid, out-of-range) hex escape
  because `7` is a valid hex digit — had to split it into `"\x1b" "7"`.
- Correction: save the cursor (`\x1b7`), jump to the terminal's last row (`\x1b[999;1H` —
  terminals clamp an out-of-range row to their actual height, no need to query real size), print
  the stats there, restore the cursor (`\x1b8`) — the standard "status line" technique, and it
  never touches the response's own cursor position.
- Prevention rule: two features that both write control sequences to the same stream/terminal
  must be verified together with a real render (screenshot or manual terminal check), not just
  unit-tested independently — formatting-logic tests cannot catch cross-feature terminal-state
  interaction. Also: never write a bare `\xNN` immediately followed by another hex digit in a C
  string literal — split into separate literal segments.

### 2026-07-15 — "Untested socket layer" hid four real HTTP protocol bugs
- Summary: `docs/ai/project-overview.md` had long flagged the Phase 21 HTTP server's "socket
  layer" as untested/not-in-CI — taken at face value rather than verified. Doing the first real
  end-to-end `curl` testing (Phase 22 API hardening) surfaced four separate, real bugs, none of
  which any existing test caught because `tests/test_api_server.c` only exercises pure-logic
  units (JSON parse, chat compile, SSE format) via pipes — never a real socket:
  1. `handle_connection`'s receive loop never broke out when a request had no `Content-Length`
     (the normal case for `GET`/`HEAD`/`OPTIONS`) — it kept calling `recv()` forever waiting for
     a body that would never arrive, hanging indefinitely on every plain `GET /health`.
  2. The non-streaming chat-completion path sent `Content-Length: 0` (from a `NULL` body) and
     only *then* wrote the real JSON via a second `write()` — compliant HTTP clients stop reading
     at 0 bytes and never see the actual response.
  3. Streaming responses claimed `Transfer-Encoding: chunked` but the SSE writer emitted raw,
     unframed bytes (no hex chunk-size prefixes) — a real protocol violation that curl tolerated
     by accident but a strict client (browser `fetch`/`EventSource`) would not.
  4. The server never called `signal(SIGPIPE, SIG_IGN)`, so any client disconnecting mid-response
     delivered `SIGPIPE` to `write()`, whose default disposition kills the *entire* process, not
     just that connection — trivially triggered by any short `curl --max-time`.
- Root cause: all four are consequences of never having driven the server with a real HTTP
  client. Logic-level pipe tests validate formatting functions in isolation but cannot catch bugs
  in the receive-loop state machine, header/body sequencing, or process-wide signal disposition.
- Affected files/modules: `src/api/http_server.c` (recv loop, `send_response_ex`, `SIGPIPE`),
  `src/api/sse_stream.c`/`include/api/sse_stream.h` (new `sse_format_full_response()` so the
  caller can compute `Content-Length` before sending headers).
- Detection: manual `curl`/`curl --raw` end-to-end smoke testing against a real running server
  with a real model — not caught by `make test`, ASan, UBSan, or code review of the diff alone.
- Correction: stop reading once headers are complete and no `Content-Length` is present; build
  the JSON body before sending headers so `Content-Length` is correct; drop the false
  `Transfer-Encoding: chunked` claim (the response already closes the connection, so EOF
  delimits the body per RFC 7230 §3.3.3 case 7); ignore `SIGPIPE` at server start.
- Prevention rule: a component documented as "untested" is not verified — before extending or
  hardening it, exercise it for real (a live server + `curl`/`curl --raw`, not just unit tests)
  rather than trusting the label. Any new HTTP/socket work in this codebase must include a real
  end-to-end request/response check, not only logic-level tests.

### 2026-06-07 — `make debug` never linked the sanitizer runtime / lacked `-march=native`
- Summary: After tests passed, `make debug` failed for both compilers (undefined `__asan_*`,
  then undefined `ternary_matmul_packed_avx2/avx512`).
- Root cause: `debug` compiled objects with `-fsanitize` but the `$(TARGET)` link omitted it;
  and debug had no `-march=native`, so feature-gated fallback TUs compiled empty while VNNI
  dispatch TUs (built with explicit `-mavx512vnni`) referenced them.
- Affected files/modules: `Makefile` (`debug` target, `$(TARGET)` link, `CFLAGS/CXXFLAGS_DEBUG`).
- Detection: GitHub CI `make debug` step (newly reached after `make test` was fixed).
- Correction: debug `LDFLAGS += -fsanitize=address -fsanitize=undefined`; add `-march=native`
  to `CFLAGS_DEBUG`/`CXXFLAGS_DEBUG`; add `-mavx512vl` to the 256-bit VNNI rule.
- Prevention rule: a CI step only validates what it reaches; verify the **full** sequence
  (release+test+debug) for gcc **and** clang locally before declaring CI fixed.

### 2026-06-07 — Uninitialized struct field → nondeterministic ASan stack-overflow
- Summary: `test_vision_projector` crashed (read 64B past `patches`) only on the non-AVX512
  clang runner; passed elsewhere.
- Root cause: `VisionProjector proj;` left `scale_factor` uninitialized; garbage `>1` selected
  the pixel-shuffle path that over-reads.
- Affected files/modules: `tests/test_vision_components.c`, `src/multimodal/vision_projector.c`.
- Detection: GitHub CI ubuntu-22.04 clang ASan.
- Correction: `memset(&proj,0,sizeof(proj))` before use.
- Prevention rule: zero every struct before partial init (same class as the weights bug below).

### 2026-06-07 — Reliance on platform malloc behavior for OOM trapping
- Summary: `rb_mem_02_oom_resistance` (INT_MAX context) got OS `Killed:9` on macOS though it
  returned `TN_ERR_OOM` on Linux.
- Root cause: `run_state_alloc` depended on `calloc` returning NULL for absurd sizes; macOS
  over-commits then the OOM killer fires.
- Affected files/modules: `src/core/run_state.c`, `tests/test_redbox.c`.
- Detection: GitHub CI macOS job.
- Correction: deterministic guard `tn_alloc_too_large()` (overflow check + reject >32× free RAM
  via `tn_get_free_ram`) before the big allocations.
- Prevention rule: trap pathological sizes explicitly; never depend on allocator failure modes.

### 2026-06-07 — Missing `memset` before `weights_alloc_pointers` (caller contract)
- Summary: `test_blackbox` and `audit_sliding_window_crash` aborted under ASan (invalid free /
  wild-pointer memcpy).
- Root cause: tests declared `TransformerWeights` on the stack without zeroing; the documented
  contract requires the caller to `memset` first, else `weights_free_pointers` frees garbage and
  uninitialized `layers_are_ternary`/`layer_weight_type` misroute the forward pass.
- Affected files/modules: `tests/test_blackbox.c`, `tests/audit_sliding_window_crash.c`
  (contract in `src/core/weights.c`).
- Detection: GitHub CI ubuntu-22.04 + macOS ASan.
- Correction: add `memset(...)` (+ `#include <string.h>`) before `weights_alloc_pointers`.
- Prevention rule: honor documented zero-first caller contracts; codified in engineering-rules.md.

### 2026-06-07 — Initial parity confusion: filtered diff hid the real branch delta
- Summary: A `git diff -- src/ include/` suggested only 4 files differed between `master` and the
  unrelated `docs` branch; a full diff showed many more (tests, Makefile, docs, junk logs).
- Root cause: over-narrow diff path filter.
- Affected files/modules: branch-comparison process.
- Detection: cross-checking with `git diff --name-status` (no path filter).
- Correction: always run an unfiltered name-status diff first, then drill down.
- Prevention rule: verify branch parity with a full diff before concluding; recorded in decision-log.

### 2026-11-19 — Fifteen private copies of the fp16 converter; most flushed subnormals
- Summary: `matmul_q8_0.c`, `matmul_f16.c`, `batched_matmul_f16.c`, `matmul_q5_0.c`, `matmul_q5_1.c`, `matmul_q5k.c`, `matmul_q2_0*.c`, `lora_load.c`, `gguf_loader.c` and `matmul_q4k_x8.c` converted an fp16 subnormal (exponent 0, non-zero mantissa) to a value near zero instead of `mant * 2^-24`; `q4k`, `q2k`, `q6k`, `gguf_quant.c` and `q8_0_act.c` converted it correctly, so the same weight decoded differently depending on the kernel.
- Root cause: each kernel TU carried its own "small static copy" and they were never compared.
- Affected files/modules: the files above; fixed by one shared `include/core/fp16.h` (`tn_fp16_to_f32`).
- Detection: code review of the duplicated helpers; `tests/test_fp16.c` checks all 65536 bit patterns.
- Correction: every copy now calls the shared helper. Normal values, infinities and NaNs convert exactly as before; subnormals are now exact.
- Prevention rule: shared numeric helpers live in one header with an exhaustive test; do not copy a conversion into a kernel.

### 2026-11-19 — Web UI markdown applied bold/inline code inside fenced code blocks
- Summary: `renderMarkdown()` replaced fenced blocks first and then ran the bold and inline-code replacements over the whole string, including the new `<pre>` content, so `**x**` inside a code block became `<strong>`. A comment claimed the opposite.
- Root cause: the transforms ran sequentially on one string with no notion of where the code blocks were.
- Affected files/modules: `webui/src/lib/markdown.js` (and the embedded bundle).
- Detection: writing the XSS/equivalence tests for the renderer showed the comment and the behaviour disagreed.
- Correction: code blocks are split out first; only the text between them gets inline transforms.
- Prevention rule: renderer tests (`webui/tests/markdown.test.mjs`) cover code-block content; a comment that states a guarantee needs a test.

### 2026-11-19 — Qwen3-MoE attention scratch was a function-local static shared by every caller
- Summary: `qwen3moe_attention_forward()` kept its Q/K/V and concat buffers as `static float` arrays, so two forward passes running at once (separate RunStates, two threads) wrote the same memory; widths above the fixed 16384/8192 caps would also have overflowed them.
- Root cause: the buffers were sized "generously" at compile time to avoid a runtime allocation, and nothing tested two callers at once.
- Affected files/modules: `src/transformer/qwen3moe_attention.c`, `src/core/qwen3moe_run_state.c`, `include/core/run_state.h`.
- Detection: the mutable-statics inventory; `tests/test_qwen3moe_concurrent.c` runs two threads and TSan reports 4 data races on the old code, none on the new.
- Correction: the scratch lives in the RunState (`qwen3moe_scratch`, sized `2*q_width + 2*kv_width`); logits are bit-identical before and after (hash of the sequential test run).
- Prevention rule: per-call scratch belongs to the caller's state, not a function-local static; a function that could run on two threads gets a two-thread test in the TSan set.

### 2026-11-19 — Matmul kernels shared one reallocated activation buffer across threads
- Summary: `parallel_matmul_q4k()` (and the Q5_0/Q5_1/Q8_0 integer paths in `q8_0_act.c`) quantised the activation into a file-scope buffer that was freed and re-malloc'd whenever a larger input arrived; two threads calling at once could free the buffer the other was reading (use-after-free) or interleave their quantised data, and the buffer was never freed.
- Root cause: "static scratch, grow on demand" was written for a single caller; nothing tested two callers.
- Affected files/modules: `src/math/matmul_q4k.c`, `src/math/q8_0_act.c`; fixed with the new `memory/tls_scratch.h` (per-thread buffer, freed at thread exit).
- Detection: the mutable-statics inventory; `tests/test_tls_scratch.c` runs the Q4_K matmul from two threads with alternating sizes: it fails and TSan reports 6 races on the old code, none on the new.
- Correction: each use site has a `TnTlsScratch`; results are unchanged (same quantisation, all existing kernel tests pass).
- Prevention rule: do not write "static buffer, realloc if too small" in code a server thread can reach; use `tn_tls_scratch()` or caller-owned scratch.

### 2026-11-19 — MoE expert kernels and the router shared file-scope scratch between threads
- Summary: `moe_experts.c` (7 buffers), `moe_ffn.c` (dequant, batched gate/up/down and Q8K activation buffers) and `moe_router.c` (`static int visited[512]` in the top-k selection, whose own comment called it a stack array) kept their scratch in statics. Two concurrent callers corrupted each other's expert selection and outputs. `moe_ffn.c` also used a stale, possibly unquantised Q8K buffer for the shared expert when `has_expert_quant` was false (a read of garbage or of the previous layer's activation).
- Root cause: "the function is not re-entrant" was written in a comment instead of enforced; the pool workers read some of the statics directly, which made them look unavoidable.
- Affected files/modules: `src/transformer/moe_experts.c`, `moe_ffn.c`, `moe_router.c`, `include/transformer/moe_experts.h`.
- Detection: TSan on the new two-thread tests: 23 races (experts), 15 (ffn + router) on the old code, none on the new.
- Correction: per-thread scratch via `memory/tls_scratch.h`, handed to pool workers through the task argument struct (they run on other threads); the router array is per call; the Q8K pointer is NULL unless this call quantised the activation, so the shared expert falls back to the float path instead of reading stale data. `moe_experts_free()` now releases the calling thread's scratch. Single-thread outputs are bit-identical (hash of the batched path before and after).
- Prevention rule: a "not re-entrant" comment is a defect to fix, not a contract; scratch that pool workers read must be passed to them, not looked up.

### 2026-11-19 — Qwen3.5 attention scratch was function-local statics shared by every caller
- Summary: `q35_full_attn_forward()` (4 buffers) and `q35_linear_attn_forward()` (7 buffers) kept their scratch in `static float` arrays with fixed caps, so concurrent forward passes on separate RunStates overwrote each other.
- Root cause: same as the Qwen3-MoE and matmul cases; and there was no model-less test, so the layer code was never exercised by a test at all.
- Affected files/modules: `src/transformer/qwen35_attention.c`, `src/runtime/qwen35_run_state.c`, `include/runtime/run_state.h`.
- Detection: the mutable-statics inventory; the new `tests/test_qwen35_attention.c` (synthetic Q2_0 model with one DeltaNet and one full-attention layer) fails on the old code and TSan reports 36 races.
- Correction: `RunState.q35_scratch` (sized from the model, allocated and freed with the other Qwen3.5 state); the single-thread output is bit-identical before and after (hash of the six-step run).
- Prevention rule: every architecture's attention path gets a synthetic-model test (tests/synth_models.h pattern) and a two-thread case in the TSan set.
