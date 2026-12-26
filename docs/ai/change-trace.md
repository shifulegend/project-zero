# Change Trace — project-zero

> Notable changes: what, why, affected areas, related commit/PR. Newest first.
> Update after each meaningful sub-step. Last updated: 2026-12-25.

### 2026-12-26 — Four more tests split into helpers (24 -> 20)
- What: `test_packed_matmul_per_group` (`tests/test_packed_weights.c`) takes its reference from
  `ref_row_per_group`; `run_size` (`tests/test_vnni_vbmi_parity.c`) uses `fill_case` and
  `free_all`; `run_case` (`tests/test_classifier_quant.c`) uses `check_block_scales` and
  `check_rows`; `test_save` (`tests/test_config_endpoint.c`) uses `save_values`,
  `save_rejections` and `flag_overrides_save`. Every assertion and message is kept; the
  packed-weights file stays within its recorded size.
- Proof: `make test` is green with gcc and clang (ASan/UBSan, no warnings); clang-format is
  clean and the gate passes. Tests only.

### 2026-12-26 — Four more tests split into helpers (28 -> 24)
- What: `tests/test_top_p.c::main` runs `test_random_draws`, `test_non_finite_logits`,
  `test_flat_and_huge_vocab` and `test_tiny_vocab_and_threads`; `tests/test_prompt_injection.c`
  finds its model through `find_model`; `tests/test_qwen35_attention.c::main` uses
  `check_layers_change_state` and `print_hash_if_asked`; `test_i4_layout_and_roundtrip`
  (`tests/test_kv_quant.c`) uses `i4_within_half_step` and `i4_constant_group_exact`. Every
  assertion, message and the order of the checks are kept.
- Proof: `make test` is green with gcc and clang (ASan/UBSan, no warnings); clang-format is
  clean and the gate passes. Tests only.

### 2026-12-26 — Three tests: environment checks, header cases and dot checks split into helpers (31 -> 28)
- What: `test_child_env_is_minimal` (`tests/test_cmd_exec_adversarial.c`) uses `env_has` and
  `env_leaks`; `main` of `tests/test_http_headers.c` runs `test_content_length_values` and
  `test_framing_scan`; `test_q8_0_act_dots` (`tests/test_moe_experts.c`) uses `act_quant_ok`
  and `row_dot`. Every assertion and message is kept.
- Proof: `make test` is green with gcc and clang (ASan/UBSan, no warnings); clang-format is
  clean and the gate passes. Tests only.

### 2026-12-26 — JSON grammar fuzz harness: base64 decoding and verdict logic split out (33 -> 31)
- What: `tools/grammar_json_verdict.c` — `b64_decode` uses `trim_eol` and `b64_padding`, and
  `main` hands each decoded candidate to the new `judge` (first INVALID offset, finalize,
  DONE / INCOMPLETE); the output lines are unchanged. The tool is built by the fuzz driver,
  not by `make test`.
- Proof: old and new harness built with gcc and clang plus ASan/UBSan against the real
  `src/sampling/grammar_json.c`, fed 414 + 600 inputs (valid and invalid JSON, empty lines,
  bad base64, missing or extra padding, CR line ends, over-long lines), give byte-identical
  output with no sanitizer report; both compile warning-free with `-Wall -Wextra -Wpedantic
  -Werror`, clang-format is clean and the gate passes.

### 2026-12-26 — Benchmark report: regression sweep tables moved into their own module (34 -> 33; one file back under 500 lines)
- What: the nested `sweep_tables` of `tools/deepseek_bench_report.py` becomes
  `render_sweep_tables` with `sweep_axes`, `simd_table` and `classifier_table` in the new
  `tools/bench_report_sweep.py` (its unused `label` argument is gone). The report text is
  unchanged. `deepseek_bench_report.py` drops from 547 to under 500 lines, so its entry leaves
  `tools/file_size_baseline.txt`.
- Proof: old and new `generate_regression_section`, with the CSV reader stubbed, produce
  identical report lines for 500 random data sets (empty, partly empty and full sweeps and
  thread scaling files, zero, text and numeric tok/s, all-zero runs); the gate, ruff and
  strict mypy pass. Tool only.

### 2026-12-26 — Sequential thread sweep: options, resume, commands, runs and meta merge split out of `main` (35 -> 34)
- What: `tools/bench_sweep_seq.py::main` (181 lines, complexity 32, nesting 5) uses
  `parse_args`, `read_done`, `parse_jobs`, `build_cmd`, `run_one`, `run_thread` and
  `merge_meta`; the files written, the console output, the cooldowns and the order of each
  step (the summary file is created before the "give at least one suite" check) are unchanged.
- Proof: old and new `main` run against a temporary output folder with the engine run, the
  tok/s parsers, the clock and the sleeps stubbed give identical console output, command lines,
  sleep calls and output folder contents (summary.csv, run files, meta.json) for 300 random
  invocations (Project Zero, reference and CLI suites, fixed length, resume with an existing
  summary or none, an existing meta.json to merge, failed and signalled runs, missing tok/s,
  no suite at all); the gate, ruff and strict mypy pass. Tool only.

### 2026-12-26 — Head-to-head bench: profile capture, rounds and run record split out of `main` (36 -> 35)
- What: `tools/bench/h2h_bench.py::main` (69 lines, complexity 18) uses `capture_pz_profile`,
  `run_rounds` and `h2h_meta`; the checks, their order and the meta.json content are
  unchanged.
- Proof: old and new `main`, with the option parser, variant and model choice, gate, profile
  capture, matrix run, screenshots and report stubbed to record their calls, return the same
  value, print the same text and make the same calls for 800 random runs (dry run, gate-only,
  resumed with and without a saved profile, pz and other variants, no variants or models, a
  missing small model, strict and relaxed gate); the 29 bench tests, ruff, strict mypy and the
  gate pass. Tool only.

### 2026-12-26 — Calibration test: model choice, plan, header and profile rule split out of `main` (37 -> 36)
- What: `tools/bench/calibration_test.py::main` (82 lines, complexity 25) uses `select_models`,
  `print_plan`, `report_header` and `wants_profile`; the printed plan, the summary text and the
  order of steps are unchanged.
- Proof: old and new `main`, with the option parser, model lookups, run folder, profile
  capture, sweeps, unit and variant tests stubbed to record their calls, return the same exit
  code, print the same text and make the same calls for 600 random runs (any mix of the five
  tests, auto or named models present or missing, isolated or shared calibration, dry run, no
  small model); the 29 bench tests, ruff, strict mypy and the gate pass. Tool only.

### 2026-12-26 — Build comparison: input checks, binary preparation, profiles, gate and rounds split out of `main` (38 -> 37)
- What: `tools/bench/build_compare.py::main` (60 lines, complexity 19) uses
  `binaries_and_kinds`, `prepare_binaries`, `capture_profiles`, `make_gate` and `run_rounds`;
  the order of every step and the error messages are unchanged.
- Proof: old and new `main`, with the option parser, model choice, builds, profile capture,
  gate, matrix run and report writer stubbed to record their arguments, return the same value
  and make the same calls with the same arguments for 500 random runs (given and built
  binaries, missing inputs, no models, dry run, gate-only, valid and invalid reference); the
  29 bench tests, ruff, strict mypy and the gate pass. Tool only.

### 2026-12-26 — Engine setup: build message, revision choice and source-tree clearing split out of `ensure_engine` (39 -> 38)
- What: `tools/bench/setup_engines.py::ensure_engine` uses `_want_revision`, `_build_message`
  and `_clear_build_dir`; the log lines, the order of fetch, build and record, and the missing
  binary error are unchanged.
- Proof: old and new `ensure_engine`, with the source fetch, build, record, perplexity and
  commit lookup stubbed over a real temporary folder, return the same result, log the same lines,
  make the same calls and leave the same files for 600 random runs (fetch missing / always /
  never, pinned / latest / given ref, dry run, binary and folder present or absent, fetch
  failing, build leaving no binary); the 29 bench tests, ruff, strict mypy and the gate pass.
  Tool only.

### 2026-12-26 — Bench library: screenshot resume, command choice and result row split out of `take_screenshots` (40 -> 39)
- What: `tools/bench/benchlib.py::take_screenshots` uses `_shot_cmd` (variant command or skip),
  `_resumed_shot` (keep a screenshot taken before a resume and re-read its text) and
  `_shot_record` (parse tok/s, log, build the result row). The file stays within its recorded
  size (674 lines counted, as recorded). The size baseline of `gguf_quant_iq.c` is also
  lowered to its current 1,536 lines (earlier work had already shortened it).
- Proof: old and new `take_screenshots`, with the screenshot taker, text parser and variant
  commands stubbed, return the same rows, write the same log lines and make the same command
  and screenshot calls for 400 random runs (mode none or summary, commandless and skipped
  variants, resumed screenshots with and without their text, failed screenshots, default and
  given tokens, row override, note callback); the 29 bench tests, ruff, strict mypy and the
  gate pass. Tool only.

### 2026-12-26 — Bench chart: row selection, grouping, subtitle and output split out of `make_chart` (41 -> 40)
- What: `tools/bench/chart.py::make_chart` (87 lines) uses `_gate_hides_invalid`, `_chart_rows`,
  `_best_and_order`, `_panels`, `_default_subtitle` and `_write_chart`; the order of the
  library calls (rows, then models, then render) and the printed notes are unchanged.
- Proof: old and new `make_chart`, with the row loader, model list, renderer and PNG export
  stubbed, return the same paths and write the same SVG, make the same render and PNG calls and
  print the same notes for 500 random runs (missing, INVALID and failed rows, strict / relaxed /
  unreadable gate files, hosted panels, default and given subtitles, no browser, PNG failures);
  the 29 bench tests, ruff, strict mypy and the gate pass. Tool only.

### 2026-12-26 — Phase 34 bench: options, banner, suites and summary split out of `main` (42 -> 41)
- What: `tools/bench_phase34.py::main` (82 lines) calls `parse_args`, `print_banner`,
  `run_suites` and `print_summary`; the checks, the cooldown setting and the CSV step stay in
  `main`.
- Proof: old and new `main`, with the suite runs, tables, background load, CSV writer and
  clock stubbed (and `psutil`, which is not installed here), return the same results and make
  the same calls and print the same output for 5 option sets x 3 engine/model availability
  cases (15 runs); the gate, ruff and strict mypy pass. Tool only.

### 2026-12-26 — Agent PTY runner: output pump split out of `main` (43 -> 42)
- What: `tests/agent_pty_runner.py::main` runs the engine through the new `pump`, which uses
  `read_chunk` and `drain`; the prompt, the 0.1 s poll, the timeout kill and the pass/fail
  verdict are unchanged (nesting 6 -> 2).
- Proof: old and new runner, with the engine replaced by five scripted shell commands (success
  text, no success text, delayed output, a hang that hits the timeout, 3,000 lines of output),
  give identical console output, log contents and exit codes (only the temporary log path
  differs); the gate, ruff and strict mypy pass. Test tool only.

### 2026-12-26 — Parallel-slots bench: client driving, server stop and summary split out of `run_config` (44 -> 43)
- What: `tools/bench_parallel.py::run_config` calls `run_clients` (warm-up request, concurrent
  clients), `stop_server` (terminate, kill after 60 s, close the log) and `summarise` (the
  figures); the server command line, errors and the returned figures are unchanged.
- Proof: old and new `run_config`, with the server process, readiness check, config fetch,
  request and clock stubbed, return the same figures or the same error and make the same
  process calls (start, terminate, wait, kill) for 300 random runs (1-4 clients, 1 or 4 slots,
  server ready or not, hung shutdown, shown or logged server output); the gate, ruff and strict
  mypy pass. Tool only.

### 2026-12-26 — Quality gate: per-result judging and the approximate-variant rule split out of `judge` (45 -> 44)
- What: `tools/bench/gate.py::judge` calls `_judge_one` (smoke failure, reference, tolerance
  verdict) and `_apply_approx` (WARN/INVALID of a listed lossy variant becomes APPROX within its
  bound); verdict logic is unchanged.
- Proof: old and new `judge` produce identical results for 3,000 random result sets (missing
  or null perplexities, failed smoke runs, reference rows, lossy variants with and without a
  hard bound, no `approximate` section); the 29 bench tests, ruff, strict mypy and the gate
  pass. Tool only.

### 2026-12-26 — Bench tools: model download and one calibration run split out (47 -> 45)
- What: `setup_engines.ensure_model` downloads through the new `download_model`;
  `calibration_test.test_sweeps` runs each forced calibration through the new
  `run_calibration`. Messages, files and call order are unchanged.
- Proof: old and new `ensure_model` agree (result, log lines and the curl / derive calls) for
  400 random situations (present, wrong size, missing, `--model-fetch never` / `always`, dry
  run, derived, size mismatch after download); old and new `test_sweeps` agree (return value,
  log, saved raw output, screenshot, command and CSV calls) for 300 random runs; the 29 bench
  tests, ruff, strict mypy and the gate pass. Tools only.

### 2026-12-26 — Engine setup: smoke-check model choice split out of `smoke_engines` (48 -> 47)
- What: `tools/bench/setup_engines.py::smoke_engines` picks the smallest supported model on disk
  through the new `smallest_models`; the skip and result messages are unchanged.
- Proof: old and new `smoke_engines`, with the model list, binary lookup and the gate's smoke
  run stubbed, return the same status, print the same output and call the smoke run with the
  same arguments for 300 random situations (models on disk or not, binaries present or not,
  smoke ok, wrong answer or no result); the 29 bench tests, ruff, strict mypy and the gate
  pass. Tool only.

### 2026-12-26 — Head-to-head bench: pz variants and reference binary lookup split out (49 -> 48)
- What: `tools/bench/h2h_bench.py::build_variants` builds the pz variants in `pz_variants` and
  resolves each reference engine's binary in `ref_binary`; the option parsing (classifier list,
  extra flags) still happens before the loop so bad values fail as before.
- Proof: old and new `build_variants`, with the bench library and the engine setup stubbed,
  return the same variants and missing list and make the same parse and fetch calls in the
  same order for 600 random option sets; the 29 bench tests, ruff, strict mypy and the gate
  pass. Tool only.

### 2026-12-26 — Bench summary table: row building split out of `summary_md` (50 -> 49)
- What: `tools/bench/benchlib.py::summary_md` builds each row with the new `_summary_row`
  (the three stat cells in one comprehension); header, hiding of INVALID cells, ratio and gate
  columns are unchanged. The file is shorter, not longer.
- Proof: old and new `summary_md` return identical tables for 12,000 random inputs (0-5
  variants, with and without ratio, gate verdicts, hidden INVALID cells); the 29 bench tests,
  ruff, strict mypy and the gate pass. Tool only.

### 2026-12-26 — HF converter, MoE path: config, header, layer and expert writing split out (51 -> 50)
- What: `tools/convert_hf.py::convert_moe` (128 lines) uses `MoeHParams` / `read_moe_hparams`,
  `write_moe_header`, `write_moe_layer` and `write_moe_experts`; the byte layout, tensor read
  order on the success path and console output are unchanged.
- Proof: old and new `convert_moe`, with tensor reads stubbed to deterministic arrays, write
  identical files and print identical output for three configs (dense first layer with a shared
  expert; no first-dense, `num_experts`/`ffn_dim`, relu2 and a capped sequence length; MLA
  with two shared experts); ruff, strict mypy and the gate pass. Tool only. Error paths
  (missing tensors) stop with the same message but may leave a different partial file.

### 2026-12-26 — LoRA converter: options, adapter config and file writing split out of `main` (52 -> 51)
- What: `tools/convert_lora.py::main` (109 lines) calls `parse_args`, `read_adapter_config`
  (kv/q dims, rank, alpha, module mask, with the same warnings), `write_lora_bin` and
  `write_targets`; the file layout and messages are unchanged.
- Proof: old and new script, with `safe_open` stubbed, give identical console output, exit
  status and `.lora.bin` bytes (including the partial file left by a missing-layer error) for
  six adapters: attention pair, `--q-dim`, `--kv-dim` with `--zero-missing-layers`, a missing
  layer without it, only unsupported modules, supported plus unsupported; ruff, strict mypy
  and the gate pass. Tool only.

### 2026-12-26 — Parallel-slots bench: option parsing, runs and summary split out of `main` (53 -> 52)
- What: `tools/bench_parallel.py::main` calls `parse_args`, `run_all` and `write_summary`
  (flow with `--summary-only` and `--show-server` unchanged).
- Proof: old and new script, with `run_config` stubbed, produce identical console output and
  identical result and summary files (dates masked) for the default run, a custom grid,
  `--show-server` and `--summary-only` over saved results; ruff, strict mypy and the gate
  pass. Tool only.

### 2026-12-26 — Two more test helpers split: registry capacity checks and classifier row errors (55 -> 53)
- What: `tests/test_cancel.c::test_concurrent_generations` gets its checks from the new
  `concurrent_failure` / `begin_all` (a failure reason or NULL, then one PASS or FAIL as
  before); `tests/test_cls_kernels.c::run_case` takes its error scan from `rows_error`.
- Proof: the gate; full gcc and clang `make test` (test-only change, no TSan).

### 2026-12-26 — Two test helpers split: logit comparison and duplicate-content check (57 -> 55)
- What: `tests/test_forward.c` compares consecutive logit rows with the new `logits_differ`
  (same assertions and count); `tests/test_api_server.c` checks each duplicate-`content` case
  through the new `check_dup_content`. Both files stay at or under their recorded sizes.
- Proof: the gate; full gcc and clang `make test` (test-only change, no TSan).

### 2026-12-26 — Sweep chart: panel, grid, series and end labels split out of `render` (58 -> 57)
- What: `tools/plot_sweep_svg.py::render` draws each panel through `render_panel`, which uses
  `render_grid`, `render_series` and `render_end_labels`; `Series` and `Geometry` type aliases
  were added. The element order and the numbers are unchanged.
- Proof: old and new `render` return the same SVG string for 1,500 random charts (1-3 panels,
  1-4 series, missing data, long engine names, 1-4 subtitle lines); ruff, strict mypy and the
  gate pass. Tool only.

### 2026-12-26 — Monkey tester: binary lookup and per-run report split out (59 -> 58)
- What: `tests/monkey_tester.py::monkey_test_cli` uses the new `find_binary` and
  `report_iteration`; the garbage generation, the timeout and the output are unchanged.
- Proof: old and new function print identical output for five binary-lookup situations
  (`PZ_ENGINE_BIN` set, `./pz`, `./build/pz`, fallback target, nothing found) with the engine
  run stubbed to hang, exit 0, trip ASan and exit non-zero; ruff, strict mypy and the gate
  pass. Test tool only.

### 2026-12-26 — llama.cpp log parser: line reader and CSV writer split out of `main` (60 -> 59)
- What: `tools/compare_dump/parse_llama_log.py::main` calls `parse_log` (a small `_LogReader`
  consumes header, value and sum lines) and `write_csv` (summary row per tensor); the CSV and
  the final message are unchanged.
- Proof: old and new `main` write identical CSVs and print the same message for 1,500 random
  logs (kept and other tensors, layer suffixes, value and sum lines, garbage, files that end
  without a sum line); ruff, strict mypy and the gate pass. Tool only.

### 2026-12-26 — Tensor dump comparison: per-checkpoint report split out of `compare` (61 -> 60)
- What: `tools/compare_dump/compare_tensors.py::compare` reports each checkpoint through the new
  `compare_checkpoint` (status line, mismatch details, returns match / mismatch / missing) and
  keeps the counters and the summary.
- Proof: old and new `compare` print identical reports for 3,000 random pairs of dumps (keys
  missing on either side, random match verdicts) with no filter, a layer filter and a step
  filter; ruff, strict mypy and the gate pass. Tool only.

### 2026-12-26 — Changelog parser: heading and subsection checks split out of `parse` (62 -> 61)
- What: `tools/changelog.py::parse` reads a `## ` heading through the new `_heading` and a
  `### ` subsection through `_subsection_error` (unknown, repeated, out of order); same
  messages, same order.
- Proof: old and new `parse` return identical entries, bodies, links and errors for the real
  `CHANGELOG.md` and 20,000 random changelogs mixing good and bad headings, repeated and
  misordered subsections and links; `tools/test_changelog.py` (10 tests), ruff, strict mypy
  and the gate pass. Tool only.

### 2026-12-26 — Tokenizer converter: vocabulary extraction and binary writing split out (63 -> 62)
- What: `tools/convert_tokenizer.py::convert_hf_tokenizer` uses `extract_vocab`,
  `add_special_tokens` and `write_tokenizer_bin`; the merge-score step stays in place.
- Proof: old and new function give the same exit status, console output, stderr and
  byte-identical `.bin` for 500 random tokenizer files (full, added-tokens-only, both, empty,
  merges as strings and lists, non-ASCII tokens, colliding ids); ruff, strict mypy and the
  gate pass. Tool only.

### 2026-12-26 — Model importer: config and weight probes split out of `detect_model_class` (64 -> 63)
- What: `tools/import_model.py::detect_model_class` uses `_declared_model_class` (multimodal /
  BitNet hints in the config, with the multimodal list now a module constant) and
  `_weights_look_ternary` (the safetensors probe); the fallback and warning are unchanged.
- Proof: old and new function agree, including the stderr warning, over 42 cases (7 configs x
  6 checkpoint situations: none, norm only, packed values, out-of-range values, float weights,
  unreadable), with `safetensors` stubbed; ruff, strict mypy and the gate pass. Tool only.

### 2026-12-26 — Adapter sync: file comparison split out of `main` (65 -> 64)
- What: `tools/sync_ai_adapters.py::main` gets the stale-file list from the new `sync_files`
  and handles `--check` reporting separately from the rewrite path; messages and exit codes
  are unchanged.
- Proof: old and new script, run on temporary copies of the rule, agent and entry-point files
  in four situations (clean tree, a stale generated file, an entry point missing its durable
  rules, both), give identical output and exit codes for `--check`, the rewrite and `--check`
  again; ruff, strict mypy and the gate pass. Tool only.

### 2026-12-26 — Changelog checker: placement and release-order checks split out of `check` (66 -> 65)
- What: `tools/changelog.py::check` collects errors from the new `_unreleased_errors` and
  `_release_errors`, in the same order as before (parse errors, [Unreleased] placement,
  duplicates, order and dates, missing links).
- Proof: old and new `check` return identical error lists for the real `CHANGELOG.md` and for
  5,000 random changelogs, with and without `require_unreleased`; `tools/test_changelog.py`
  (10 tests), ruff, strict mypy and the gate pass. Tool only.

### 2026-12-26 — Screenshot colouring: rule predicates split out of `colour_line` (67 -> 66)
- What: `tools/make_screenshot.py::colour_line` keeps its rule order and delegates the grouped
  tests to `_is_cyan`, `_is_white`, `_is_dim` and a module-level compiled pattern.
- Proof: old and new `colour_line` agree on 200,000 random lines built from every keyword the
  rules test; ruff, strict mypy and the gate pass. Tool only.

### 2026-12-26 — ISA-guard checker and sweep screenshots: scan / per-suite speed helpers (69 -> 67)
- What: `tools/check_isa_guards.py::main` takes its findings from the new `scan`;
  `tools/make_sweep_screenshots.py::find_best_run` reads each log's speed through the new
  `gen_speed` (reference-engine, MSFT, llama and own log formats, in the same precedence).
- Proof: old and new `check_isa_guards.py` print the same line and exit 0 on this tree;
  old and new `find_best_run` agree on six suite kinds (plain, MSFT, llama, reference, and
  reference-flagged MSFT/llama) over five logs each, with `extract_perf_print` stubbed; ruff,
  strict mypy and the gate pass. Tools only.

### 2026-12-26 — Grammar fuzzer: per-generator and prefix reports split out of `main` (70 -> 69)
- What: `tools/fuzz_grammar_json.py::main` calls the new `report_generator` and
  `report_prefixes`, which print the same lines and return whether anything disagreed.
- Proof: old and new script, same seed and 300 candidates per generator against the real
  harness, print identical output and exit 0 (1157 candidates, 0 disagreements); ruff, strict
  mypy and the gate pass. Tool only; the failing path is the same code moved.

### 2026-12-26 — Thread sweep: per-thread-count runs and summary writing split out (71 -> 70)
- What: `tools/run_sweep.py::run_suite` calls the new `run_thread_count` (the runs for one
  thread count and their log files) and `write_summary` (`summary.txt`).
- Proof: old and new `run_suite`, with `run_one` stubbed and two thread counts of two runs
  each, return the same summary, write the same five files (dates masked) and print the same
  output; ruff, strict mypy and the gate pass. Tool only.

### 2026-12-26 — Include-layer graph and ternary packer: per-file / per-matrix helpers (73 -> 71)
- What: `check_include_layers.build_graph` takes each file's module edges from the new
  `file_edges`; `pack_ternary.write_packed_model` writes through `write_norm` and
  `write_matrix` (shape assertion and message unchanged).
- Proof: old and new `build_graph` give the same graph on this tree (22 modules, 125 edges);
  old and new `write_packed_model` write byte-identical files for a full model, one with
  missing entries and one without norms, in both scale modes, and fail with the same shape
  message; ruff, strict mypy and the gate pass. Tools only.

### 2026-12-26 — HF converter: shard tensor listing split out of `build_weight_map` (74 -> 73)
- What: `tools/convert_hf.py::build_weight_map` returns early for the indexed case and reads
  each shard through the new `shard_tensor_names`; nesting drops from 4 to 2.
- Proof: old and new `build_weight_map` return identical maps for an indexed model and for a
  directory of single-file shards (safetensors stubbed; the package is not installed here);
  ruff, strict mypy and the gate pass. Tool only.

### 2026-12-26 — Ternary packer: weight loading split out of `main` (75 -> 74)
- What: `tools/pack_ternary.py::main` calls the new `load_weights` (reads each `.npy` and its
  optional `.scale`); output and messages unchanged.
- Proof: packing two small weight files with the old and the new script gives byte-identical
  `.bin` output (41 bytes, `cmp` equal); ruff, strict mypy and the gate pass. Tool only.

### 2026-12-26 — Head-to-head bench: model lookup split out of `select_models` (76 -> 75)
- What: `tools/bench/h2h_bench.py` gets the path of one model (fetching it when allowed) from
  the new `_want_model`; the selection logic is unchanged.
- Proof: 29 bench tests, ruff, strict mypy, `--help` and the gate pass. Tool only.

### 2026-12-26 — Adapter sync: front-matter parsing split out of `parse` (77 -> 76)
- What: `tools/sync_ai_adapters.py::parse` hands the YAML `paths:` list to the new
  `front_matter_paths`; same regexes, same order.
- Proof: old and new `parse` return identical (paths, title, body) for all five
  `.claude/rules/*.md` files; `sync_ai_adapters.py --check`, ruff, strict mypy and the gate pass.

### 2026-12-26 — Header-guard checker: per-header check split out (listed complex functions 78 -> 77)
- What: `tools/check_header_guards.py::main` loops over the headers and calls the new
  `check_one` (check, optional rewrite with `--fix`, duplicate-guard detection). Output and
  exit code are unchanged.
- Proof: the checker prints `header guards ok` on the tree; `tools/test_check_header_guards.py`
  (4 tests), ruff, strict mypy and the gate pass. Tool only, so no C build needed.

### 2026-12-26 — Batched Q2_0 VNNI matmul: scratch allocation and activation quantisation split out (79 -> 78)
- What: `parallel_matmul_q2_0_batch_vnni` (`src/math/matmul_q2_0_vnni.c`) gets its scratch from
  `vnni_scratch_alloc` (one checked allocation, carved; the struct is zeroed first) and
  quantises the activation rows in `vnni_quantize_rows`; the dispatch is unchanged.
- Proof: `tests/test_q2_0_matmul.c` (batched VNNI path against the scalar reference) in the full
  gcc, clang and TSan `make test`; gate. No per-token work changes: the same calls in the
  same order, one extra struct on the stack.

### 2026-12-26 — Code point classes move to `pretok_unicode.c` (listed complex functions 80 -> 79)
- What: the range tables, `pretok_cp_class` and `pretok_cp_is_mark` leave
  `src/tokenizer/pretokenize.c` (now 431 lines) for the new `src/tokenizer/pretok_unicode.c`
  (listed in `CMakeLists.txt`; the Makefile finds it). `pretok_cp_class` is split into
  `ascii_class`, `ascii_other_class` and `is_invisible`; each is under the complexity limits.
- Proof: a throwaway program hashed `pretok_cp_class` over every code point from 0 to 0x10FFFF
  plus the out-of-range marker with the old and the new files: identical
  (`feebd89f96dc0022`); the split hash over 400,000 random strings, with and without invalid
  UTF-8, is unchanged (`13288318de5eef81`, `9dc4812076dc75df`); full gcc, clang and TSan
  `make test`; SmolLM2 greedy output.

### 2026-12-26 — IQ3_S and IQ1_M dequantisation: shared half / pair helpers (listed complex functions 82 -> 80)
- What: `iq3_s_block` repeated its 4-group loop for the two scale halves; both now call
  `iq3_s_half`. `iq1_m_block` writes its two scale pairs through `iq1_m_pair`
  (`src/core/gguf_quant_iq.c`). Same arithmetic in the same order.
- Proof: a throwaway program included the old and the new file and hashed the bits of 256
  floats from each block function over 20,000 random blocks: identical (`d79a41ec435a6583`);
  `make test` gcc and clang (dequant golden and registry tests); gate.

### 2026-12-26 — Four more test helpers split (listed complex functions 85 -> 82)
- What: `test_tiers_equal_oracle_bit_for_bit` runs `check_one_tier` per tier
  (`tests/test_quantize_i8_exact.c`); the top-p reference sampler uses `nucleus_size` and
  `pick_from_prefix` (`tests/test_top_p.c`); `run_case` takes each row's error from `row_error`
  (`tests/test_cls_kernels.c`); `test_commit_and_release` is two tests, the second named
  `test_release_refaults` and registered (`tests/test_startup_paths.c`). Same inputs, same
  assertions.
- Proof: `make test` gcc and clang; gate.

### 2026-12-26 — Three test helpers split (listed complex functions 88 -> 85)
- What: `check_kvq4_kernels` (`tests/test_kv_quant.c`) runs each random case through
  `kvq4_one_case`; `ref_dot` (`tests/test_moe_experts.c`) takes the Q5 block sum from
  `q5_block_isum`; `test_cache_key` (`tests/test_calibration_pick.c`) reads the CPU model with
  `read_cpu_model`. Test-only; same values checked, same seeds.
- Proof: `make test` gcc and clang (the kv-quant, MoE expert and calibration suites); gate.

### 2026-12-26 — `test_prompt_store.c`: KV fill and compare helpers (listed complex functions 90 -> 88)
- What: `fill` and `kv_matches` loop over positions and call `fill_pos`, `pos_matches` and
  `head_matches`, so no function nests more than three levels. Test-only change; same values
  written and compared.
- Proof: `make test` gcc and clang (the prompt-store suite compares every cell after a save,
  load and restore); gate.

### 2026-12-26 — Five tool functions flattened (listed complex functions 95 -> 90)
- What: `mime_for` (`tools/gen_webui_bundle.c`) looks the extension up in a table;
  `get_tensor_map`, `read_best_thread` and `build_weight_map` use early `continue` instead of
  nested `if`s; `cycle_edges` is one set comprehension; `duplicated_share` marks a window with a
  slice assignment. Also fixed on the way: two test classes without docstrings
  (`tools/test_check_md_links.py`) and the formatting of `tools/lora_bin_to_gguf.py` (syntax
  tree unchanged), so `ruff check` and `ruff format --check` are clean for `tools/`.
- Proof: `mime_for` old and new compiled and compared over 16 paths (identical); the Python
  functions compared old against new on random inputs / temporary directories (identical);
  `make webui-bundle` regenerates the bundle with no diff; tools tests, strict typing, gate.

### 2026-12-25 — Last ten long conditions removed (long boolean conditions 10 -> 0)
- What: `copy_header_value`, `copy_token` (`src/api/http_request.c`) and the number/bool/null
  skip in `src/api/json_scan.c` use `strcspn` for "up to one of these characters";
  `join_surrogates` and the Q2_0 VNNI argument and size checks test in two steps
  (`src/math/matmul_q2_0_vnni.c`); the head-parallel dispatch in `src/transformer/attention.c`
  names `can_parallel`; the text-filter and unsupported-block keyword lists in
  `src/tokenizer/chat_template_builtins.cpp` / `chat_template_parse.cpp` are loops over a
  list; `run_rounds` asks `round_fits` (`src/speculative/spec_decode.c`). The baseline file now
  records no condition.
- Proof: HTTP request, JSON, VNNI matmul, chat-template and speculative tests in the full gcc,
  clang and TSan `make test`; `e2e_stdout_contract`; SmolLM2 greedy output.

### 2026-12-25 — Six more long conditions split or named (penalties, required metadata, string metadata, wide heads, worker layers, lossy-head probe)
- What: `sampler_apply_penalties`, `gguf_meta_str_copy` and the required-metadata check in
  `src/runtime/gguf_config.c` test in two steps or through a named `complete`;
  `gguf_loader.c` names `qk_norm_dense`; `run_rpc_worker` (`src/cli/session_dist.c`) names
  `parsed` and `in_range`; `check_lossy_head` (`src/cli/session_checks.c`) names `wanted` and
  `other_mode`. `gguf_find_tensor` lost two brace lines to stay at 500. Long conditions 16 -> 10.
- Proof: GGUF, sampler, distributed-worker and self-check tests in the full gcc, clang and TSan
  `make test`; `e2e_cli_exit_status`; SmolLM2 greedy output.

### 2026-12-25 — Five more long conditions split or named (PRM, Qwen3 MoE run state, round buffers, batch args, chat stops)
- What: the argument guards of `prm_score_from_logits`, `qwen3moe_run_state` allocation,
  `multi_args_ok` (`src/transformer/forward.c`) and `tokenizer_chat_stops_new` are two shorter
  tests each with the same rejects; the round-buffer allocation check in
  `src/speculative/spec_decode.c` is a named `have_all`. Long conditions 21 -> 16.
- Proof: PRM, Qwen3 MoE, speculative, forward-batch and tokenizer tests in the full gcc, clang
  and TSan `make test`; SmolLM2 greedy output.

### 2026-12-25 — Four more long conditions named (scratch and run-state allocation, special-token match, update cache)
- What: `spec_batch_scratch_alloc` (`src/runtime/spec_scratch.c`) and `q35_alloc_layers`
  (`src/runtime/qwen35_run_state.c`) name the "everything allocated" test; the dynamic special
  token match in `src/tokenizer/tokenizer_encode.c` drops `slen > 0` (implied by
  `slen > best_len`, both unsigned, best_len >= 0) and keeps the bounds test before `memcmp`;
  the cache branch of `update_check_run` in `src/update/update_check.c` names `cache_loaded`
  with the same evaluation order. Long conditions 25 -> 21.
- Proof: tokenizer, run-state, scratch and update tests in the full gcc, clang and TSan
  `make test`; SmolLM2 greedy output.

### 2026-12-25 — Four more long conditions split (`--simd` names, starter catalogue, PRM score, perplexity delta)
- What: `parse_simd` asks `simd_tier_name` (a short table) instead of a four-way `strcmp` chain
  (`src/cli/args_flags_behavior.c`); `valid` in `src/cli/model_catalog.c`,
  `prm_score_from_logits` in `src/reasoning/prm.c` and the perplexity-delta guard in
  `src/eval/selfcheck.c` test their inputs in two steps with the same rejects. Long
  conditions 28 -> 25.
- Proof: the argument, catalogue, PRM and self-check tests in `make test` (gcc and clang);
  SmolLM2 greedy output.

### 2026-12-25 — Argument checks of `tn_i2s_repack` and `arg_to_double` split into two tests
- What: the guard of `tn_i2s_repack` (`src/core/gguf_i2s.c`) and the number check of
  `arg_to_double` (`src/cli/arg_values.c`) are two shorter conditions each, with the same
  rejects; long conditions 30 -> 28.
- Proof: `make test` on gcc and clang (I2_S repack golden and truncation tests, argument value
  tests); SmolLM2 greedy output.

### 2026-12-25 — Version parsing: `dot_num` replaces two repeated "dot then number" tests
- What: `parse_core` in `src/update/semver.c` reads `<major>` then two `.<number>` parts through
  `dot_num`; its condition no longer chains six tests (long conditions 31 -> 30). Failure still
  leaves the caller's pointer untouched, as before.
- Proof: the semver comparison and parse-equivalence tests in `make test` (gcc and clang).

### 2026-12-25 — Pre-tokenizer: UTF-8 decoding in one loop, argument check without a long chain
- What: `utf8_unit` in `src/tokenizer/pretokenize.c` decodes 2-, 3- and 4-byte sequences with
  one loop over the sequence length and a shared `conts` check, instead of three copies;
  the argument test of `pretokenize` is regrouped. Long boolean conditions 34 -> 31; the file
  stays at 500 lines.
- Proof: a throwaway program hashed the splits of 400,000 random strings under every
  pre-tokenizer type with the old and the new file, once over valid text and once with 4-byte
  sequences, stray continuation bytes and invalid lead bytes added: both hashes identical.
  Full gcc, clang and TSan `make test`; SmolLM2 greedy output.

### 2026-12-25 — Bench scripts: a few more prose lines wrapped (line width 368 -> 365)
- What: three more docstring / comment lines in `tools/bench/` wrapped now that the recorded
  functions around them are shorter. No code change.
- Proof: syntax trees (docstrings excluded) equal the previous ones; every script's `--help`
  runs; bench tests, `ruff`, strict typing and the gate pass.

### 2026-12-25 — `setup_engines.py`: `ensure_engine` and `ensure_model` split; dry-run crash fixed
- What: `_fetch_source` (clone, checkout or patched copy of the source tree), `model_file_ok`
  and `derive_model` leave `ensure_engine` (24 / 62 lines -> 17 / 38) and `ensure_model`
  (18 / 49 -> 11 / 32) in `tools/bench/setup_engines.py`. `_apply_patches` no longer probes a
  missing directory in a dry run (see `mistakes.md`).
- Proof: dry runs of all four engines and of the present, wrong-size, never-fetch and derived
  model paths give the same decisions and log lines as before (the variant engine crashed
  before); `--help`, `ruff`, strict typing, bench tests and the gate pass.

### 2026-12-25 — `calibration_test.main`: options and the variant test split out
- What: `parse_options` (the argument table) and `variant_test` (gate, time, report and
  screenshot one family of SIMD tiers or classifiers) leave `main` in
  `tools/bench/calibration_test.py`; `main` goes from complexity 29 / 149 lines to 25 / 82.
- Proof: a real run (tiers default and scalar on SmolLM2, 1 round, 8 tokens) produced the
  profile, the tier table and exited 0; `--help`, `ruff`, strict typing, bench tests and the
  gate pass.

### 2026-12-25 — `build_compare.main`: the report and run record move to `write_report`
- What: the tail of `main` (the summary.md assembly and the run record) is `write_report`
  in `tools/bench/build_compare.py`; `main` goes from complexity 26 / 98 lines to 19 / 60.
- Proof: a real two-binary run (SmolLM2, 1 round, 8 tokens) wrote summary.md, meta.json, the
  hardware profile, step timing and screenshots and exited 0; `--help`, `ruff`, strict
  typing, the 29 bench tests and the gate pass.

### 2026-12-25 — Bench scripts: wrap over-wide prose lines outside the recorded functions
- What: docstrings, comments and long string literals in `tools/bench/` scripts wrapped to 100
  columns where that does not lengthen a function whose size is recorded (`build_compare.main`,
  `calibration_test.main`, `setup_engines.ensure_engine` / `ensure_model` are left as they were).
  Line width 374 -> 368. No code change.
- Proof: syntax trees (docstrings excluded) equal the previous ones; every script's `--help`
  runs; bench tests, `ruff`, strict typing and the gate pass.

### 2026-12-25 — `benchlib.py` split: table and host helpers move out, long lines wrapped
- What: the pure table helpers (`stats`, `write_csv`, `read_csv_dicts`, `md_table`, `fnum`) are
  `tools/bench/benchlib_tables.py`; the host and build identity helpers (`cpu_model`,
  `host_info`, `git_info`, `bin_info`) are `benchlib_host.py`. Both are re-exported by
  `benchlib`, so scripts and tests keep using `bl.<name>`. `benchlib.py` goes from 772 to 669
  counted lines, which made room to wrap its over-wide docstrings, comments and strings (the
  string splits are adjacent literals with the same text). Line width 383 -> 374.
- Proof: all 42 functions compared by syntax tree, docstrings excluded, equal except `RunDir`,
  whose f-string pieces were split without changing the text; `--help` of every bench script
  runs; the 29 bench tests and the tools tests pass; `ruff format` and `ruff check` are clean.

### 2026-12-25 — `split_gpt2`: the three run loops share `run_kind` / `in_run`
- What: the letter, number and other-symbol runs of the GPT-2 split in
  `src/tokenizer/pretokenize.c` were three copies of one loop; they are one loop driven by
  `run_kind` (which run a character starts) and `in_run`. The whitespace handling after them is
  untouched. The file shrinks by a line.
- Proof: a throwaway program hashed the splits of 400,000 random strings under every
  pre-tokenizer type with the old and the new file: identical. Tokenizer suites in the full
  gcc, clang and TSan `make test`; SmolLM2 greedy output.

### 2026-12-25 — `contraction`: pair check moves to `contraction_pair`
- What: `src/tokenizer/pretokenize.c` tests the one-letter endings with `strchr` (guarded to
  ASCII: a code point above 255 must not alias a low byte) and the two-letter endings with
  `contraction_pair`. Same matches for every input; the function leaves the complexity baseline.
- Proof: a throwaway program hashed the splits of 400,000 random strings (apostrophes, letters,
  spaces, non-ASCII) under every pre-tokenizer type with the old and the new file: identical.
  The first draft without the ASCII guard differed, which the same program caught. Tokenizer
  suites in the full gcc, clang and TSan `make test`; SmolLM2 greedy output.

### 2026-12-25 — `cpts_decode`: UTF-8 unit decoding moves to `utf8_unit`
- What: `src/tokenizer/pretokenize.c` decodes one code point and its length in a helper; the
  loop only stores them. Stray and truncated bytes are still single units.
- Proof: a throwaway program hashed the code points and offsets of 3,000,000 random and
  malformed byte strings with the old and the new file: identical hash. Tokenizer and
  pre-tokenizer suites in the full gcc, clang and TSan `make test`; SmolLM2 greedy output.

### 2026-12-25 — `transformer_forward_multi_ex`: argument check and layer loop split out
- What: `multi_args_ok` and `multi_layers` in `src/transformer/forward.c`; same checks in the
  same order with the same error codes, same layer order. Leaves the complexity baseline
  (99 -> 98).
- Proof: forward, batch-scheduler and speculative suites in the full gcc, clang and TSan
  `make test`; SmolLM2 greedy output.

### 2026-12-25 — `alloc_run_state`: per-architecture state allocation moves to `arch_state_alloc`
- What: the MLA, Mamba, Qwen3.5 hybrid and Qwen3-MoE state allocations in
  `src/runtime/model_load.c` are one helper that returns what failed; same order, same
  messages. Leaves the complexity baseline.
- Proof: model-load and run-state suites in the full gcc, clang and TSan `make test`;
  SmolLM2 greedy output.

### 2026-12-25 — web UI dev dependencies: group bump plus eslint-plugin-svelte 3
- What: `webui/package.json` and the lockfile take the grouped npm updates (prettier 3.10.3,
  typescript 5.9.3, typescript-eslint 8.77.0 and the rest of that group) and
  eslint-plugin-svelte 3.24.1. The new plugin rules flagged two real template issues, fixed:
  a useless string mustache in `MessageBubble.svelte` and an unkeyed `{#each}` in
  `ServerDefaultsSection.svelte` (keyed by source name). Prettier 3.10 would collapse one union type
  in `api.ts`; it keeps its layout with `// prettier-ignore` so the duplication ratio is
  unchanged. `webui_bundle_generated.c` regenerated. eslint 10 (PR 116) is not taken:
  typescript-eslint 8.77 still needs eslint 8 or 9, so `npm ci` fails.
- Proof: `npm run lint`, `check`, `typecheck`, `format:check`, `test` and `build` all pass;
  full gcc, clang and TSan `make test`; web UI loads and answers in the server e2e.

### 2026-12-25 — `encode_prompt` (speculative decoding): templated and plain paths split
- What: `src/speculative/spec_decode.c` encodes the prompt through `encode_prompt_templated`
  or `encode_prompt_plain`; the caller keeps the "no tokens means -1" rule. Same results for
  every input. Leaves the complexity baseline (101 -> 100).
- Proof: speculative decoding suites in the full gcc, clang and TSan `make test` runs;
  SmolLM2 greedy output.

### 2026-12-25 — `accept_reject_round`: the reject path moves to `resample_residual`
- What: the residual resampling (max(0, p_verifier - p_draft), renormalise, argmax fallback) in
  `src/speculative/accept_reject.c` is a helper; the random-number draws happen in the same
  order. Leaves the complexity baseline (102 -> 101).
- Proof: `test_accept_reject`, speculative and golden suites in the full gcc, clang and TSan
  `make test` runs; SmolLM2 greedy output.

### 2026-12-25 — `batch_down_proj`: the quant-type chain becomes a switch
- What: `src/transformer/moe_ffn_legacy.c` selects the down-projection kernel with a `switch`
  on the weight type (Q5_1, Q5_0, Q8_0, Q4_K, else dequantise); same kernels per type.
  Leaves the complexity baseline (103 -> 102).
- Proof: MoE suites (`test_moe_ffn_batched`, `test_moe_experts`) in the full gcc, clang and
  TSan `make test` runs.

### 2026-12-25 — `session_execute`: the mode chain uses early returns
- What: `src/cli/session_run.c` dispatches self-check, perplexity, watermark detect, server,
  one-shot and REPL with early returns instead of a long else-if chain; same order, same
  calls. Leaves the complexity baseline (104 -> 103).
- Proof: CLI e2e scripts (stdout contract, exit status, one-shot), full gcc, clang and TSan
  `make test`, SmolLM2 greedy output.

### 2026-12-25 — `bb_fwd_02_generator`: logits comparison moves to `logits_differ`
- What: the nested comparison loop in `tests/test_blackbox.c` is a small helper; same check,
  same assertion text. Test function leaves the complexity baseline (105 -> 104).
- Proof: `test_blackbox` in the full gcc, clang and TSan `make test` runs.

### 2026-12-25 — `ffn_forward_batch`: gate/up and down projections move to helpers
- What: `ffn_gate_up_batch` and `ffn_down_batch` in `src/transformer/ffn.c` hold the batched
  matmuls and LoRA deltas; order, timing calls and arithmetic unchanged. `ffn_forward_batch`
  leaves the complexity baseline (106 -> 105).
- Proof: full gcc, clang and TSan `make test` (batch, speculative suites); SmolLM2 output.

### 2026-12-25 — `ffn_forward`: gate/up projections move to `ffn_gate_up`
- What: the gate and up projection block of the dense FFN (ternary, Q4_K family and generic
  dispatch, plus the LoRA correction) is a static helper in `src/transformer/ffn.c`; the
  call order, step timing and arithmetic are unchanged. `ffn_forward` leaves the
  complexity baseline (107 -> 106 listed functions).
- Proof: full gcc, clang and TSan `make test`; SmolLM2 greedy output.

### 2026-12-25 — `attention.c` split: the batched multi-token path moves to `attention_batch.c`
- What: the Phase 18 batched attention (`attention_forward_rows`, `attention_forward_batch`,
  `attention_forward_multi` and their per-head helpers) is its own file; the pieces both paths
  use are in `include/transformer/attn_internal.h` (`HeadScan`, `attn_scan_head`,
  `attn_qk_norm`, `store_kv_row`) and `attn_bias.h`. `attention.c` goes from 616 to 344 lines
  (file-size baseline entry gone). In the new file `attention_forward_batch` hands the
  special architectures to `attention_batch_special`, and two four-operand conditions became two
  steps. Code is moved, not changed.
- Proof: full gcc, clang and TSan `make test` (attention, batch scheduler, speculative and
  Qwen suites), SmolLM2 greedy output and a speculative run.

### 2026-12-25 — `pretok_cp_class`: the Unicode range lists become tables (long conditions 40 -> 36)
- What: the whitespace, number, punctuation and symbol range conditions in
  `src/tokenizer/pretokenize.c` are `{lo, hi}` tables scanned by `in_ranges`; the ASCII block and
  the order of the checks are unchanged. The function's complexity entry (92) is gone.
- Proof: a throwaway program hashed the class of every code point 0..0x10FFFF plus the
  out-of-range marker with the old and the new file: identical hash. Tokenizer golden and
  pretokenizer suites in the full gcc, clang and TSan runs; SmolLM2 greedy output.

### 2026-12-25 — GGUF required-size checks use `all_positive` (long conditions 43 -> 40)
- What: the mamba, qwen35 and qwen3moe metadata checks in `src/runtime/gguf_config.c` list their
  required sizes in an array checked by `all_positive`; same values, same error messages and
  return codes. Baseline lowered.
- Proof: the GGUF config golden and loader tests, plus the full gcc, clang and TSan runs.

### 2026-12-25 — 15 four-operand guard conditions split into two ifs (long conditions 58 -> 43)
- What: argument and NULL guards of the form `if (a || b || c || d) return X;` in 14 files
  (`batch_scheduler.c`, `arg_values.c`, `prefix_cache.c`, `q8_0_act.c`, `file_backed.c`,
  `image_load.c`, `calibration.c`, `prompt_store.c`, `run_state.c`, `watermark*.c`,
  `tokenizer_decode.c`, `moe_experts.c`, `output_inject.c`) become two `if`s with the same
  return; evaluation order and results are identical. Files whose recorded size or complexity
  would have grown (`gguf_reader.c`, `matmul_q2_0_vnni.c`, `pretokenize.c`) were left alone.
- Proof: full gcc, clang and TSan `make test`, SmolLM2 greedy output.

### 2026-12-25 — Long comment lines in Python and shell tooling wrapped (392 -> 383)
- What: 11 full-line `#` comments over 100 columns wrapped in 9 tool and test scripts; no code
  touched. Baseline lowered.
- Proof: `bash -n` / `py_compile` on every changed file, ruff clean, gate green.

### 2026-12-25 — Long one-line Python docstrings wrapped (line-width baseline 438 -> 392)
- What: 106 one-line docstrings over 100 columns in `tools/` and `tests/*.py` rewritten as
  wrapped docstrings, then `ruff format`; no code touched. Baseline lowered.
- Proof: ruff check and format clean, every changed file compiles, `unittest discover` on
  `tools` and `tools/bench` passes.

### 2026-12-25 — `q35_run_state_free` and `read_model_info` simplified
- What: `q35_run_state_free` frees through `free_layer_buffers` / `free_aligned_ptr` (same six
  buffers, same order, pointers cleared); `read_model_info` asks `moe_config_is_special` for its
  five-flag condition. Two complexity baseline entries removed (110 -> 108).
- Proof: full gcc, clang and TSan `make test` (Qwen3.5 run-state and model-load suites run under
  ASan/UBSan, so a double free would fail) and the SmolLM2 greedy output.

### 2026-12-25 — `chat_run_generation`: the last-user-question search is its own function
- What: `last_user_question` in `src/api/http_chat.c` replaces the nested loop before the tree
  search; same message picked ("" when none). Complexity baseline entry removed (111 -> 110).
- Proof: full gcc, clang and TSan `make test`, `e2e_openai_shape.sh --tiny` and the SmolLM2
  greedy output.

### 2026-12-25 — `session_accuracy_checks` and `session_distributed` split into steps
- What: `session_checks.c` gets `classifier_label` and `int8_verdict` (cached verdict or a fresh
  self-check), so `session_accuracy_checks` is a short guard chain; `session_dist.c` gets
  `run_rpc_worker` and `connect_remote_layers`. Same messages, exit codes and order. Two
  complexity baseline entries removed (113 -> 111).
- Proof: full gcc, clang and TSan `make test`, `e2e_cli_exit_status.sh` (covers `--rpc-worker`,
  `--remote-layers` argument errors) and the SmolLM2 greedy output.

### 2026-12-25 — `run_state_kv_reserve`: the per-row commit is its own function
- What: `kv_commit_row` in `src/runtime/run_state.c` commits one (layer, head) row for the
  F32 and the quantized cache; `run_state_kv_reserve` keeps the loop and the early return when
  a cache is missing. Same calls in the same order. Complexity baseline entry removed (114 -> 113).
- Proof: full gcc, clang and TSan `make test`; SmolLM2 greedy output identical.

### 2026-12-25 — `test_args_golden`: `digest_bytes` and `read_flags` split
- What: the pointer-word handling moves into `digest_word`, the per-line flag scan into
  `add_line_flags`; both functions drop below nesting 4. Digests unchanged: the golden table
  (5027 cases) still matches on gcc and clang. Complexity baseline entries removed.

### 2026-12-25 — `extract_patches` split: the per-patch copy is its own function
- What: `copy_patch` in `src/multimodal/patch_extract.c` holds the pixel loops, so
  `extract_patches` is no longer nested four deep; same arithmetic and output.
  Complexity baseline entry removed (117 -> 116).
- Proof: `test_vision_components`, `test_vision_e2e`, `test_mmproj_gguf` and the full gcc
  and clang runs; `e2e_vision_chat.sh` answers as before.

### 2026-12-25 — Unused tuple-unpack names in 7 Python tools prefixed with an underscore
- What: the 12 unpacked names that `ruff --select RUF059` reports as never used
  (`tools/extract_multimodal.py`, `tools/bench/*`, `tests/monkey_tester.py`) are renamed
  `_name`; no logic change. This was the remaining part of the dead-local cleanup.
- Proof: ruff clean on the files, `py_compile`, `python3 -m unittest discover` on `tools`
  (148 tests) and `tools/bench` (29 tests).

### 2026-12-25 — Four long conditions split into named steps (62 -> 58)
- What: `update_api_base_valid` (new `api_base_shape_ok`), `update_env_opt_out`,
  `parse_entry` and `tn_bw_cache_save` check their guards in two short steps instead of one
  4-operand condition; same order of evaluation and results. Baseline lowered.
- Proof: the existing `test_update_check` and `test_bw_cache` suites, plus the full gcc, clang
  and TSan runs.

### 2026-12-25 — Complexity, duplication and file-size baselines lowered to the current code
- What: `--update` of `check_complexity.py`, `check_duplication.py` and
  `check_file_sizes.py`: entries for functions and files that the recent splits already
  fixed are removed or lowered (duplication src 3.75 -> 3.72). Nothing rose.
  No source change; the ratchets now protect the lower numbers.

### 2026-12-25 — Boolean-chain baseline lowered to what the code now has (114 -> 62)
- What: `tools/bool_chains_baseline.txt` re-recorded with `--update`; the complexity
  splits since the baseline was written removed 52 long conditions, the file still said 114.
  No source change. The ratchet can only fall, so it now protects the lower number.

### 2026-12-25 — Wrap over-wide lines in four e2e shell scripts
- What: comment and command lines wrapped in `e2e_cli_exit_status.sh`,
  `e2e_cross_site_post.sh`, `e2e_vision_long_prompt.sh`, `e2e_max_prompt_bytes.sh`;
  line-width baseline lowered.
- Proof: `bash -n` on all four; `e2e_max_prompt_bytes` (all cases ok),
  `e2e_cross_site_post` (7/7) and `e2e_cli_exit_status` (8/8) re-run against a real
  server and model with the same results as before.

### 2026-12-25 — Wrap 14 more over-wide source lines (line-width baseline 457 -> 443)
- What: comments, string literals and one call wrapped in `moe_config.h`, `metrics.c`,
  `gguf_quant_iq.c`, `matmul_q4k_x8.c`, `pretokenize.c`, `test_chat_template.c`;
  `tools/line_width_baseline.txt` lowered.
- Proof: the disassembly of the four changed `.c` files compiled at -O2 is
  identical before and after; the test suites pass.

### 2026-12-25 — Image input through the chat template (CLI `--image` and HTTP `image_url`)
- What: `gen_prompt_split_image` / `PromptSplit` (`gen_prompt.c`), `gen_parts.c` (typed content parts
  and the probe), `GenerationParams.image_at` / `continue_prompt`, `vision_pipeline_run_after` and a
  length-safe `feed_text` (`vision_pipeline.c`), `chat_image_newest/prepare/prefill`
  (`api/chat_image.c`), `chat_prefill_image` in `http_chat.c` (the image is applied after the prompt
  is rendered, not at engine take-over), `cli/session_image.c` + `run_one_shot`, Jinja `capitalize`
  and `title` filters. Docs: README, WEBUI_GUIDE, CHANGELOG, `.claude/.github/.agents` api rules.
- Why: with a template the model's turn marker was written again after the injected image, so the
  answer ignored it (decision-log 2026-12-25, parked item).
- Verified: SmolVLM-256M red square: CLI `The square is red.`; HTTP non-stream / stream red, blue
  square blue; follow-up, two-image, image-after-text, bad image 400, text-only reply identical
  before and after (`tests/e2e_vision_chat.sh`); `tests/test_gen_prompt_split.c`; smollm2 md5
  `8df3190965f9b7971384a65605eddf3a`; e2e_openai_shape (tiny and smollm2), e2e_completions_embeddings,
  e2e_tools (tiny), e2e_parallel, e2e_prompt_cache, e2e_chat_template_error, e2e_kv_context,
  e2e_webui_stop.js all pass.

### 2026-12-25 — mmproj GGUF loading for `--vision` / `--proj` (issue #132)
- What: new `include/multimodal/mmproj_gguf.h`, `src/multimodal/mmproj_gguf.c`; encoder variants
  (`VisionConfig.layer_norm/gelu_ffn/norm_eps`, bias tables in `VisionWeights`) in
  `vision_encoder.c`; `VisionModel` owns an F32 arena for the GGUF path and the prompt frame
  tokens; `vision_pipeline.c` sniffs a GGUF, frames the image with Idefics3's tokens when the vocab
  has them and pre-feeds `User:` without the space; MLP projector GELU fix (mistakes.md).
  `tools/mmproj_ref.py` (numpy reference, tiny fixture generator),
  `tests/test_mmproj_gguf.c`, `tests/fixtures/mmproj/`.
- Why: standard community mmproj files needed `tools/extract_multimodal.py` (Python); issue #132.
- Verified: numpy vs C, SmolVLM-256M: max |diff| 1.17e-4 (tolerance 1e-3 + 1e-3 |ref|); tiny
  fixture 1.3e-6 (F32, F16, Q8_0 tensors, swapped fc names); refusals (missing, non-GGUF, other
  projector type, truncated). Transcript, `./pz --model SmolVLM-256M-Instruct-Q8_0.gguf --vision
  mmproj-smolvlm256.gguf --proj mmproj-smolvlm256.gguf --image red_square.png --raw-prompt
  --prompt "What color is the square?<end_of_utterance>\nAssistant:" --temperature 0`:
  `Vision Model: Encoder: 12 layers, embed=768, hidden=3072, heads=12, patches=1024 /
  Projector: 768 -> 576 (hidden 0) / Projector done: 64 tokens x 576-dim (scale_factor=4)`, reply
  ` The square is red.`; "Describe this image." gives "The image depicts a rectangular object
  ..." . HTTP `image_url` loads and injects the image but the templated prompt hides it (parked,
  decision-log 2026-12-25).
- Suite: gcc `make release/test/debug` green (ASan/UBSan); clang `make test` green but built without
  sanitizers, because this container has no clang ASan/UBSan runtime (the CI clang job still
  covers it). `test_vision_forward_golden` hash re-recorded: the old hash came back with the old
  projector, so only the GELU fix moved it. `--vision` help text left as is (cli/args owned by open PRs).
- Tests: `tests/test_mmproj_gguf.c` (real file with `PZ_TEST_MMPROJ_REAL=1`).

### 2026-12-25 — Windows port phase 3: remaining POSIX calls behind the platform layer (issue #92)
- What: new `include/platform/{tn_fs,tn_os,tn_strings}.h`, `src/platform/{posix,win32}/tn_fs.c`,
  `src/platform/win32/tn_compat.c`; additions to `tn_thread.h`, `tn_sys.h`, `tn_socket.h`,
  `tn_process.h`. Migrated: pthread -> `tn_thread` in `include/api/*`, `src/api/*`,
  `src/update/*`, `core/log.c`, `runtime/bw_probe.c`, `memory/tls_scratch.c` (thread-local
  keys); `clock_gettime` users -> `tn_monotonic_ns` / `tn_realtime_ns`; `sysconf` ->
  `tn_logical_cores` / `tn_page_size` / `tn_total_ram_bytes`; file, directory and rename calls in
  `config/pz_config.c`, `rag/*`, `cli/model_{list,ref,pull,catalog}.c`, `cli/preflight.c`,
  `cli/config_wizard.c`, `cli/http_fetch.c`, `core/{fs_util,bw_cache}.c`, `eval/selfcheck.c`,
  `runtime/calibration.c`, `update/update_check.c`, `agent/cmd_exec.c`, `api/chat_image.c`;
  `$HOME` -> `tn_home_dir`. `CMakeLists.txt`: Windows path and 13 unregistered sources.
  `tools/check_win32_cross.sh`: compiles every unit, six wine tests.
- Why: issue #92; the tree should build for Windows without changing Linux/macOS behaviour.
- Verified: gcc and clang `make test` (254 groups), `make test-tsan CC=clang`, e2e_api_auth,
  e2e_openai_shape, e2e_completions_embeddings, e2e_tools (`--tiny`), identical greedy md5 old vs
  new, `pz.exe` under wine, all `tools/check_*.py`. Deferred: see decision-log 2026-12-25.
- Tests: `tests/test_tn_fs.c` (fs, clocks, thread extras; runs natively and under wine).

### 2026-12-24 — tool_choice "required" with several tools; response_format edge cases
- What: `tool_choice: "required"` with 2..32 tools compiles one call grammar,
  `{"name": <enum of the names>, "arguments": <schema picked by the name>}`
  (`json_schema_compile_calls`, `SchemaNode.dispatch`, `SchemaGrammar.pick`), so the sampler can only
  write one call to one offered tool; one tool and a named choice keep the old single-tool schema.
  Streaming and non-streaming share the buffered reply path, unchanged. Edge cases of
  `response_format` json_schema reviewed: `$ref` (nested too), `$defs`, `anyOf` name the keyword;
  17+ levels, 65 enum values / properties and a 9000-byte enum value are bounded 400s. Two bugs
  fixed: a request nested past 256 levels answered a bare "Invalid JSON" (now says why), and a
  `\u0000` in an enum value or property name was matched cut short at the NUL (now refused).
- Tests: `tests/test_chat_tools.c` (`test_required_any_of_several`),
  `tests/test_response_format_edges.c`, `tests/e2e_tools.sh --tiny` (required among two tools, 6
  seeds + streaming, refused-schema 400s).
- Docs: `docs/WEBUI_GUIDE.md`, `src/api/openapi.c`, `CHANGELOG.md`; README needed no change.

### 2026-12-24 — Windows port phase 2: sockets, child processes, misc helpers (issue #92)
- What: new `include/platform/{tn_socket,tn_process}.h` with POSIX forwards
  (`src/platform/posix/`) and Windows implementations (`src/platform/win32/`: Winsock2,
  CreateProcess + pipes + job object); `tn_sys.h` gains `tn_isatty`, `tn_sleep_ms`, `tn_pause`,
  `tn_page_size`, `tn_total_ram_bytes`, `tn_prefetch_pages`. Migrated: `api/http_server.c`
  (listen/accept/timeouts/shutdown/close, SIGPIPE, `shutdown_nap`), `distributed/tensor_rpc.c`
  (every socket call), `agent/cmd_exec.c` (spawn/read/wait/kill), `cli/config_cmd.c` (detached
  opener and exec-self, `isatty`), `cli/repl.c` (`isatty`), `transformer/moe_ffn.c` and
  `memory/file_backed.c` (paging hint), `memory/safe_alloc.c` and `runtime/hardware_profile.c`
  (installed RAM). `net_format_peer_masked` takes the IPv4 address as `uint32_t` (network order)
  instead of `struct in_addr`; same text. CMake lists the new files and links `ws2_32` on Windows.
- Bug fixed on the way: `moe_ffn.c` called `madvise(MADV_WILLNEED)` on an unaligned start address,
  which Linux refuses (EINVAL), so the expert read-ahead never ran; `tn_prefetch_pages` rounds the
  start down to a page. Measured 2026-12-25 on DeepSeek-V2-Lite-Chat Q2_K (a real MoE model, 64
  experts), `--threads 4 --temperature 0 --max-tokens 32`, 3 interleaved runs each: old 1.86 / 2.07 /
  2.02 tok/s, new 1.89 / 2.16 / 1.98 tok/s (mean 1.98 vs 2.01, noise-level); generated text
  byte-identical. Recorded in `mistakes.md`.
- Tests: `test_cmd_exec_golden` (hash from the old code on gcc and clang), `test_tn_socket`
  (loopback echo of 256 KiB, peer address, bind conflict, refused connect, shutdown wakes accept,
  send to a vanished peer, receive timeout), `test_tn_process` (self re-exec: exit code, both
  streams, awkward arguments, exact environment, 300 KiB output, kill, missing executable),
  `test_tn_sys`; `test_net_io` adapted to the new peer-format argument.
- Verify: see the commit message. `tools/check_win32_cross.sh` (MinGW-w64 + wine 9.0) builds and
  runs the five Windows test programs and compiles `tensor_rpc.c`: all pass. Windows files are
  UNVERIFIED on native Windows and MSVC. Does NOT cover: see the decision-log "Parked" list; the
  whole tree still does not build for Windows.
### 2026-12-24 — Windows port phase 1: thread layer and thread pool (issue #92)
- What: new platform layer `include/platform/{tn_thread,tn_sys}.h` with `src/platform/posix/*`
  (each function is the one pthread / sysconf call it is named after) and `src/platform/win32/*`
  (SRWLOCK, CONDITION_VARIABLE, `_beginthreadex`, GetSystemInfo, GetLogicalProcessorInformation).
  `thread_pool.{h,c}` now use `tn_mutex_t` / `tn_cond_t` / `tn_thread_t`; on POSIX these are the
  pthread types, so the struct layout is unchanged. The `#else` Windows stub that made
  `threadpool_create` return NULL is gone: one portable file. `/proc/cpuinfo` parsing stays in
  the pool (a `platform -> threading` include would be a cycle), behind `tn_physical_cores_os()`.
  CMake: `PLATFORM_SOURCES` picks win32 or posix, `m` is dropped on Windows. The Makefile is
  untouched (its `find src` picks the new files up; each TU is guarded and not empty).
- Tests: `tests/test_tn_thread.c` (mutex exclusion, condvar signal/broadcast, thread argument,
  core counts) and the existing `test_thread_pool_golden` (hash recorded on POSIX).
  `tools/check_win32_cross.sh` cross-builds both with MinGW-w64 (`-Wall -Wextra -Wpedantic
  -Werror`) and runs them under wine 9.0: 32/32 and 15/15, the pool's golden hash matches.
- Verify (Linux): outputs byte-identical to the previous binary (SmolLM2-135M Q8_0, 32 tokens,
  temperature 0, 4 threads); A/B, 6 interleaved runs, 64 tokens: old mean 61.9 tok/s, new 65.1
  (noise on a shared 4-core VM). gcc and clang `make test`, TSan and the checkers: see the
  commit message.
- Windows covers: threads, mutex, condvar, processor counts. Does NOT cover yet: sockets, process
  spawning, `tn_sys` helpers (isatty, sleep, prefetch, page size), the other `<pthread.h>` users
  (`api/*`, `memory/tls_scratch`, `runtime/bw_probe`, `update/*`), `<unistd.h>` users, and
  MSVC (the test harness uses `__attribute__`). Only the files above were cross-built; the whole
  tree does not build for Windows yet. Logical cores are limited to the calling thread's
  processor group (64) until a later phase.
- Environment note: wine 9.0 aborts at start-up (`free(): invalid pointer`) with this sandbox's
  inherited environment; `env -i` fixes it, which the script does.
### 2026-12-24 — complexity tail, batch 6b (loaders, run states, kernels)
- What: each function below split into single-purpose helpers, its baseline line deleted, and a
  golden recorded from the old code on gcc and clang first. `ds_letter` (range table),
  `tn_calib_pick_simd` / `tn_calibration_act_timing`, `mla_run_state_alloc`,
  `qwen3moe_run_state_alloc`, `weights_map` (now `src/runtime/weights_map.c`, a cursor with a
  sticky error), `mamba_block_forward`, `matvec_q2k_task` (accumulators returned by value: a
  pointer accumulator cost 7-17%), `tn_dot_q6k_row_q8k_scalar`, `gguf_ld_proj_typed` /
  `gguf_ld_bf16_embedding_and_output` / `gguf_ld_dense_projection`, `weights_from_gguf_qwen3moe`,
  `weights_from_gguf_deepseek2`, and both `gemv8_q4k_x8_q8k` bodies (AVX2 and scalar).
- Goldens: `test_pretok_ds_letter`, `calibration_tail`, `mla_run_state`, `qwen3moe_run_state`,
  `weights_map`, `mamba_block`, `q2k_exact`, `q6k_scalar`, `gguf_load_proj`, `gguf_moe_loaders`,
  `q4k_x8_gemv` (all `_golden` files under `tests/`). Kernel goldens use exact arithmetic or
  intrinsics-only paths and match on gcc, clang and the scalar build.
- Verify: Q2_K / Q6_K micro A/B parity (Q6_K scalar ~20% faster on gcc); Q4_K x8 A/B on
  SmolLM2-135M Q4_K_M, `--threads 4 --temperature 0`, 6 interleaved runs each: 90.7 -> 94.8 tok/s
  mean (noise-level), generated text byte-identical.
- Not done: nothing parked in this batch.
### 2026-12-24 — complexity tail, batch 6a: multimodal
- What: `vision_attention` through `qkv_project` / `attend_patch`; `vision_encoder_forward`
  through `embed_patches`, `norm_rows`, `add_residual`, `encoder_layer`;
  `vision_projector_forward_batch` through `forward_shuffle`, `pixel_shuffle`, `copy_block`;
  `vision_model_load_projector` through `parse_proj_header`, `take_shuffle_tensors`,
  `take_mlp_tensors` (the PROJ_PTR macro and `fptr` are gone). Four baseline entries removed.
- Bug fixed on the way: the projector loader multiplied header dimensions as `int` and checked
  `off + nbytes > size` unguarded, so a hostile header (e.g. scale factor 46341) was undefined
  behaviour and could be accepted with tensors past the end of the file; it now uses the encoder
  loader's overflow-checked cursor. CHANGELOG `Fixed`.
- Verify: `test_vision_proj_load_golden` (all shapes x three file lengths, offsets of the four
  tensors, bad files; hostile sizes must fail) and `test_vision_forward_golden` (encoder on six
  shapes, projector in MLP and shuffle modes; inputs are multiples of 1/16 so FMA fusion cannot
  change a sum, outputs rounded to 1/100); hashes recorded from the old code on both compilers;
  five mutants killed.
### 2026-12-24 — complexity tail, batch 6a: request parsing
- What: `parse_stop` and `parse_watermark` (chat_request_parse.c) go through `add_stop`,
  `parse_stop_string`, `parse_stop_list`, `parse_wm_enabled/_key/_member`; `json_too_deep` through
  `string_end` and `bracket_step`; `chat_request_parse` through `parse_member`;
  `find_top_level` (json_parse.c) through `read_member_name`, `json_field_string_list` through
  `free_list`; `request_mcts_resolve` through `apply_mcts_overrides`. Seven baseline entries
  removed.
- Verify: `test_api_parse_tail_golden` (6000 generated request bodies mixing stop / watermark
  values with other fields and cut at random points, json_too_deep against a copy of the old
  function, the json_field_* readers over 22 objects x 7 keys, request_mcts_resolve over a grid),
  hashed field by field, recorded from the old code on both compilers; `test_chat_request_golden`
  unchanged; five mutants killed.
### 2026-12-24 — complexity tail, batch 6a: model catalog
- What: `pz_model_catalog` reads through `read_catalog` / `parse_line` / `split_fields`, `valid`
  through `sha_ok` and `id_ok`; `pz_model_download` through `fetch_to`, `has_fingerprint` and
  `install_part`. Three baseline entries removed.
- Verify: `test_model_catalog_golden` (generated catalog files incl. short and over-long lines; a
  fake curl / wget alone on PATH for success, wrong bytes, failure, wget only, a verified file, a
  directory in the way); hash recorded from the original on both compilers; two mutants killed
  (field count, `.part` left behind after a failed rename). The first draft of the test passed
  `rnd()` calls as arguments of one `fprintf`, whose evaluation order differs between gcc and
  clang (hashes differed): picks are now sequenced statements.
### 2026-12-24 — complexity tail, batch 6a: start_value, file_backed_alloc
- What: `start_value` (grammar_json.c) looks the opening byte up in a `VALUE_START` table;
  `file_backed_alloc` creates and reserves the file in `open_reserved` and maps it. Two baseline
  entries removed.
- Verify: `test_json_start_value_golden` (every one- and two-byte input, bytes after openers; hash
  recorded from the if-chain) and `test_file_backed_golden` (argument checks, open failures, an
  unholdable size, zeroed writable mappings; hash recorded from the original); both compilers;
  one mutant each killed (table entry for '0', the open-failure code).
### 2026-12-24 — complexity tail, batch 6a: threading
- What: `tn_get_optimal_thread_count` split into `logical_cpus`, `half_of` and the pure decision
  `tn_thread_count_pick(logical, physical, avx512)`; `count_physical_cores_linux` now calls
  `tn_cpuinfo_block_core_count` (new, `cpuinfo_cores.c`); `probe_sysfs` is
  `tn_cache_probe_sysfs(ci, dir)` over `read_index`, `probe_cpuid` loops over the pure
  `tn_cache_apply_leaf4(ci, eax, ebx, ecx)`; `threadpool_create` / `threadpool_dispatch` use
  `sync_init`, `spawn_workers`, `publish_task`, `wait_workers` (the caller slice reuses
  `slice_range`). Six baseline entries removed.
- Verify: goldens `test_cpu_probe_golden`, `test_cache_probe_golden`, `test_thread_pool_golden`
  (old code copied verbatim, hashes recorded from it on gcc and clang; fake sysfs trees, fake
  CPUID tables, a grid of thread counts). `make test` gcc and clang, `make test-tsan CC=clang`
  (the pool golden joined `TSAN_TESTS`).
- Also: `src/threading/cpuinfo_cores.c` was missing from CMakeLists.txt (a CMake build could not
  link the thread pool); added.
### 2026-12-24 — --help lists pull, list and run (#132)
- What: the usage header names `pz pull`, `pz list` and `pz run <model>` next to `pz config`; args
  golden re-recorded (output hashes only; exit codes and stderr hashes unchanged).
- Verify: `./pz --help`, `pz pull --help`; `test_args_golden` 4982 cases.

### 2026-12-24 — `pz pull`, `pz list`, `pz run` (issue #132, first half)
- What: `src/cli/http_fetch.c` (one curl download, scheme pinned, token via a 0600 config file),
  `model_ref.c` (`owner/repo[:quant]` syntax, file selection, name whitelist), `model_pull.c`
  (listing, resume, SHA-256 check, `pz run` argv rewrite), `model_list.c` (table with GGUF
  architecture); dispatched from `main.c`. No setting added, so the `pz config` schema and
  `install.sh` are unchanged; README quick start and `docs/INSTALL.md` describe the commands.
- Also: `tools/test_check_md_links.py` no longer needs a `noqa` (suppression gate was red).
- Verify: `tests/test_model_pull.c` (file:// hub, fake curl for the token); gcc and clang.
- Parked: `--help` lines for the new commands (`args_usage.c`, touched by PR #113) and
  `--model owner/repo` (args); the multimodal / LoRA half of the issue.
### 2026-12-24 — native GGUF LoRA adapter loading (issue #132, first half)
- What: `--lora` accepts a standard GGUF adapter next to `.lora.bin`. New files:
  `src/runtime/lora_gguf.c`, `include/runtime/lora_gguf.h` (`lora_file_is_gguf`,
  `lora_load_gguf`, `lora_load_auto`), `tools/lora_bin_to_gguf.py` (stdlib-only fixture writer),
  `tests/test_lora_gguf.c`. Edits to existing files: `src/cli/session_extras.c` (calls
  `lora_load_auto` instead of `lora_load_ex`, one include), `src/cli/args_usage.c` (`--lora`
  help), `tests/fixtures/args_golden.txt` (only the printed-output hash column of 1651 usage-
  printing cases changed; case names and struct digests did not), `README.md`, `CHANGELOG.md`,
  `tools/test_check_md_links.py` (see below). `lora_load.c`, `model_load.c` and `gguf_load_*` are
  untouched. mmproj is parked, see `decision-log.md`.
- Verify: the same values written as `.lora.bin`, as GGUF F16 / F32 / BF16 and through the Python
  script give bit-identical modules and bit-identical logits over four tokens on a 2-layer GQA
  model with all seven targets active; eleven refusal cases; the `.lora.bin` tests unchanged.
- Notes: `check_suppressions` was failing before this work (`tools/test_check_md_links.py` carried
  a seventh `noqa` against a baseline of six); the import is now `importlib.import_module`, no
  suppression. `tools/check_complexity.py` needs `pip install lizard`.
### 2026-12-24 — complexity tail, batch 5 (scheduler, server, cpu features, config)
- What: split into helpers, output unchanged: `batch_scheduler_generate`, `kv_make_room`, `admit`,
  `batch_scheduler_create`; `start_parallel`, `api_server_stop`; `api_selfcheck`; `prm_load`;
  `tn_cpu_features_detect/report` (pure decoders `tn_cpu_decode_x86_leaf7`, `_leaf7_1`,
  `tn_cpu_decode_arm_hwcap` take synthetic values); `tn_bw_cache_key/save`; `tn_i2s_repack`;
  `pz_config_save`, `pz_config_merge_argv`, `append_quoted`. `generate_with_reasoning` deleted (no
  caller). `src/api/batch_kv.c` holds the scheduler's KV budget (file size limit); the golden
  fixture is shared in `tests/batch_scheduler_fixture.h`. Baseline entries deleted (156 left).
- Bugs fixed: `kv_make_room` spun forever, scheduler lock held, when an idle slot's KV could not be
  released; `api_server_stop` wrote `server_fd` while the listener could still read it (TSan);
  `HTTP_INTERNAL_ERROR` was used as a millisecond slack (now `CONN_DRAIN_SLACK_MS`, same 500).
- Verify: a golden test per function recorded from the old code on gcc and clang, equal after the
  split; foreground mutation checks (survivors are equivalent or need fault injection).
  `make test CC=gcc`, `make release`/`debug` on gcc and clang, `make test-tsan CC=clang` (the
  scheduler and server goldens added to `TSAN_TESTS`), every `tools/check_*.py` run.
  Clang `make test` cannot link ASan here (runtime missing): new goldens linked unsanitized.
- Parked: `gemv8_q4k_x8_q8k` (CC 9, 199 lines, nesting 4): a split needs a tokens/sec A/B on a real
  model and none exists in the container; left as is. ARM report/HWCAP paths are unverified on ARM.

### 2026-12-24 — complexity tail, batch 2 (api, sampling, reasoning, rag, agent, update)
- What: 33 functions over CC 10 / 100 lines / nesting 3 split into helpers, output unchanged:
  `sampler_settings_sanitize`, `sampler_apply_penalties`, `sampler_apply_truncation`,
  `sample_top_k`, `watermark_detect`; update validators, web base and cache loader;
  `rag_find_top_k`, `auto_save_memory`, `copy_file_synced`, `vector_db_open`; `generate_mcts`,
  `mcts_options_clamp`, `prm_score`; agent exec policy, tag parser, approval prompt; the small
  api helpers (`mime_for_path`, `hex4`, `http_parse_content_length`, `extract_id_field`); the
  `/v1/models`, `/v1/config`, prompt-cache and `/v1/update` builders; `chat_template_detect`, the
  DeepSeek and Mistral compilers, the watermark endpoint. Two files kept under the 500-line limit by
  moving code out: `src/api/config_runtime_json.c` (the `runtime` member of `/v1/config`) and
  `src/rag/file_copy.c` (`rag_copy_file_synced`). `src/api/json_scan.c` (`hex_digit`) was touched.
  Baseline entries for the 33 functions deleted.
- Verify: one golden hash test per area (`test_sampling_golden`, `test_update_tail_golden`,
  `test_rag_tail_golden`, `test_mcts_options_golden`, `test_prm_score_golden`,
  `test_agent_tail_golden`, `test_api_small_golden`, `test_api_json_golden`,
  `test_api_text_golden`), each hash recorded from the code before the split and unchanged after.
  Mutation checks one mutant at a time; the survivors are equivalent or need fault injection
  (listed in the commit messages). `tests/e2e_search_tiny_diff.sh`: 36 `--mcts`, `--reasoning`
  and best-of runs on the tiny native model, old and new binaries byte-identical. gcc `make test`
  green; clang built with `make release CC=clang` and the new goldens linked unsanitized (the
  clang sanitizer runtime is missing in this container).
- Notes: the commit "Split the /v1/models, /v1/config, prompt-cache and /v1/update builders" says
  old and new output were dumped and compared as text; that holds for the update and `api_info`
  code, while for the rest the equal golden hash is the evidence. The `update` hash in
  `test_api_json_golden` raced a background fetch under clang; every JSON read now holds the fetch
  in flight and the hash was re-recorded from the old code (three runs, stable).
- Parked: `batch_scheduler.c` (4 functions), `http_server.c` (2), `api_selfcheck`, `prm_load`
  (needs a GGUF file), `generate_with_reasoning` (no caller: delete instead of split).
### 2026-12-24 — complexity tail batch 3: verification and what is left
- Verify (gcc): `make release`, `make test` (ASan/UBSan, 224 test binaries) and `make debug` green on
  the finished tree; every `tools/check_*.py` green except the PR-only ones (`check_pr_size`,
  `check_size_override`) and `check_coverage` (needs `make coverage`); `tools/changelog.py check`,
  `check_md_width.py origin/master` and `check_md_links.py` green. Old-vs-new `pz` (base 53b14d2 and
  this branch) on `tests/make_tiny_native.py`'s random model give identical stdout for five prompts
  (special-token strings, non-ASCII, a long prompt); `tests/e2e_native_load.sh` passes.
- Verify (clang): this host has no `libclang_rt.asan` / `ubsan`, so a sanitised clang link fails; all
  224 test binaries were built and run with clang 18 `-Wall -Wextra -Wpedantic` without sanitisers
  and pass. The sanitised clang run is NOT verified here.
- Not done (parked, none are architectural): `tn_cpu_features_detect` / `_report` (host CPUID cannot
  be faked without a seam), `tn_bw_cache_key` / `_save`, `tn_i2s_repack`, `iq1_m_block` / `iq3_s_block`
  (`core/gguf_quant*` is in an open PR), `ds_letter`, the config, cli, threading and runtime loaders
  in the batch list.

### 2026-12-24 — prompt_store_restore split into best-entry search and row copy (complexity 15 -> under 10)
- What: `best_prefix_entry` (longest shared prefix, the live match as the floor) and `restore_kv_rows`
  (the packed per-layer, per-head copy) leave `prompt_store_restore` as guards, the miss count and
  the bookkeeping.
- Verify: `test_prompt_store_golden` (40 stores of 600 random operations; hash re-recorded from the old
  function after it also began to cover the live prefix tokens, `hits` and `misses`) and
  `test_prompt_store` (20). 9 mutants caught (tie-break, the floor, row stride, K/V mix-up, last-use
  stamp, the miss count, the live tokens copied). Survivors are equivalent: the two guards against a
  match longer than the run state's or the live cache's capacity (`prompt_store_save` never stores
  an entry longer than either).

### 2026-12-24 — tokenizer_chat_stops_new: per-token test extracted (complexity 14 -> under 10)
- What: `special_ends_turn` (CONTROL, id in range, BOS written through the template variable, or not
  named in the template) leaves `tokenizer_chat_stops_new` as argument checks, allocation and a loop.
- Verify: `test_chat_stops_golden` (hash recorded from the old function: 0-6 specials with every
  CONTROL pattern, BOS and EOS present, equal or absent, four vocabulary sizes, id shifts that put
  ids below zero and past the end, eight templates, a missing control array) and `test_chat_stops`
  (15). 8 mutants caught; the two id-range tests (a negative or too-large id would write outside the
  mask) are invisible in the hash and were caught by compiling the test with the loader under ASan.

### 2026-12-24 — tokenizer_encode.c: match_special_token and tokenizer_encode_segment split; BPE segment moved to bpe_segment.c
- What: `match_special_token` is a choice between `match_dynamic_special` (the GGUF token_type list)
  and `match_fallback_special` (the static `.bin` list). The segment encoder is `bytes_to_tokens`
  (GPT-2 byte map, `<unk>` and token-0 fallbacks), `best_merge` and `bpe_merge`. The byte table,
  `tokenizer_vocab_lookup` (was the static `tokenizer_lookup`) and the segment encoder
  (`tokenizer_encode_bpe_segment`, was static) moved to the new `tokenizer/bpe_segment.c` and
  `include/tokenizer/bpe_segment.h`, because the split grew `tokenizer_encode.c` past its recorded
  592 lines; it is now 228 lines, off the file-size baseline, and `bpe_segment.c` is 389. CMake lists
  the new file (the Makefile finds sources itself).
- Verify: `test_tokenizer_gguf_golden` (hash recorded from the old encoder: twelve strings per image,
  the special-token strings alone, adjacent, truncated and with an unknown byte, a 72-byte string
  that overflows 64 slots, each also with a length three bytes short of the string, a sentinel past
  the output array; 240 images with the dynamic list and the fallback list), `test_tokenizer_encode_golden`
  and `test_tokenizer` (54). 17 mutants over both files caught, including merge tie-break, the
  `-1e10` floor, token-0 fallback, the `max_tokens` bound (needed the sentinel), list choice and the
  `text_len` bound (needed the short length). Survivors are equivalent: `max_token_len * 2` against
  `max_token_len` (a longer concatenation is never in the vocabulary) and `slen > 0` for the dynamic
  list (empty entries are never collected).

### 2026-12-24 — tokenizer_gguf.c: collect_special_tokens and find_vocab_token split (complexity 16/11 -> under 10)
- What: `sorted_find` (the binary search) and `find_vocab_token` (lowest id among equal strings);
  `alloc_special_arrays` and `add_special` (grow, copy, record the CONTROL flag) leave
  `collect_special_tokens` as the metadata read and the per-token filter.
- Verify: `test_tokenizer_gguf_golden` (hash recorded from the old loader: 240 generated GGUF images,
  BPE and SentencePiece vocabularies of 1-400 tokens with duplicate and empty strings, token types
  0-6 and all-special arrays that pass the 128-entry first capacity, a token_type array of 32-bit,
  floating-point or half length or absent, merges naming present, missing and repeated tokens, scores
  of the right and wrong length, BOS/EOS/EOT ids, `add_bos_token`, `pre` names, a chat template; the
  hash covers every Tokenizer field and the encoding of five strings) and `test_tokenizer` (54). 7
  mutants caught. Survivors are equivalent or need ASan: `c <= 0` in the binary search (the `== 0`
  return comes first), the initial capacity 128 (only when the array grows), and `i <= tt_count`
  (reads one element past a short token_type array, which only the sanitised build reports).

### 2026-12-24 — chat template: Value::equals and Parser::at_block_end simplified (complexity 11 -> under 10)
- What: `equals` compares as strings when either side is a string, otherwise requires equal types and
  switches on the type; `at_block_end` looks the keyword up in a table of the nine block terminators.
- Verify: `test_template_equals_golden` (hash recorded from the old header: `==` and `!=` over every
  pair of 16 values and `{% KW %}` inside an if, a macro and a for body for 22 keywords including near
  misses and string literals spelled like terminators; 325 templates render) plus
  `test_chat_template` (40) and `test_template_stmt_golden`. 6 mutants caught, including the `None`
  and `Undef` rows, the int comparison, the type test, a dropped terminator and a renamed one. The
  `is(TK::Ident, 1)` guard in `at_block_end` survived until a string literal spelled `'endif'` was added.

### 2026-12-24 — chat template parser: parse_stmt, parse_macro and parse_filter split (complexity 16/12/9 -> under 10)
- What: `parse_stmt` is text / `{{ }}` / `{% %}` dispatch over `parse_expr_out`, `parse_stmt_tag` and
  `parse_keyword_stmt` (supported keywords, the skipped block-like constructs, an unknown keyword);
  `parse_macro` over `parse_macro_params` and `parse_macro_param`; `parse_filter` over
  `parse_filter_args`. The forward-progress guards and their messages are unchanged.
- Verify: `test_template_stmt_golden` (hash recorded from the old parser: 6000 random concatenations of
  50 fragments plus each fragment alone: macros with no parentheses, defaults, a missing close, a stray
  token, with and without `endmacro`; block / call / filter / raw with bodies, nested and unclosed;
  filter chains with arguments, a missing name, a missing close; 5230 render) and the existing
  `test_template_parse_golden` and `test_chat_template` (40). 12 mutants caught. Removing either
  forward-progress guard makes the parser loop forever, which the test cannot report as a failure
  (those two runs were stopped by hand). Survivors, equivalent: the `)` skip after macro parameters
  and the `endmacro` keyword test (`skip_to_stmt_close` consumes the same tokens), and the
  `at_block_end` test in `parse_stmt_tag` (`parse_block` has already tested it).

### 2026-12-24 — chat template: eval_getslice, eval_call and chat_template_apply split (complexity 16/11/11 -> under 10)
- What: `clamp_index` and `slice_part` for the slice bounds; `empty_container` and `eval_named_call`
  (builtin, then macro) for calls, `eval_call` keeps the method-call and name lookup; `bind_globals`
  for the names every template sees (`bos_token`, `eos_token`, `add_generation_prompt`, `messages`).
- Verify: `test_template_slice_golden` (hash recorded from the old code: `messages[a:b:c]` for 11 x 11 x
  9 bounds and steps in both colon spellings over six messages, `range` with 1-3 arguments,
  `namespace`, `dict`, `list`, `raise_exception`, macros with positional, default and keyword
  arguments, unknown and non-name calls, `is mapping` on the empty containers, the special tokens and
  the generation-prompt flag; 1240 templates render) and the existing `test_chat_template` (40),
  `test_template_{eval,exec,parse}_golden`. 14 mutants caught (slice clamps and defaults, step 0, the
  omitted-stop case, each builtin, macro dispatch, the generation-prompt flag, the role); the one
  survivor is equivalent (`stop` clamped to `len` instead of `len - 1` for a negative step can never
  change the loop, since `start <= len - 1`). Two mutants (`dict` / `list` type, flag) first survived
  and the corpus gained the `is mapping` and flag rows, re-recorded from the old code.

### 2026-12-24 — gguf_reader.c: skip_meta_value split into string and array steps (complexity 13 -> under 10)
- What: `skip_string_value` and `skip_array_value` (fixed-size elements by one bounds check, others
  by recursion) leave `skip_meta_value` as the scalar case plus a dispatch on the type.
- Verify: `test_gguf_skip_golden` (hash recorded from the old function: images with an array of
  every element type 0-13 and counts 0-3, arrays of arrays up to three deep with mixed inner types,
  arrays of strings and absurd counts, each followed by a u32 entry that proves the cursor landed
  right, plus every truncation read from an exact-size buffer; 54 intact images parse) next to the
  existing `test_gguf_header_golden` (83) and `test_gguf_meta_str`. Mutants caught: array dispatch,
  string advance, element advance, and the 12-byte array header check (under ASan: the local test
  binary links release library objects, so that one was run with the reader compiled in under
  ASan). Survivors are equivalent: `*p >= end` as `>` (every type then fails its own `have`) and the
  fixed-element bound off by one (the cursor lands past the end and the next read fails the same way).

### 2026-12-24 — tn_read_text_file split into growth and read loop (complexity 15 -> under 10)
- What: `grow_buffer` (double, capped at max_bytes + 2, free on failure) and `read_all` (the chunked
  read with the limit check) leave `tn_read_text_file` as open, read, check error and empty, terminate.
- Verify: `test_text_file_golden` (hash recorded from the old function: 14 file sizes around 4096 and
  8192 against 11 limits from 0 to 100000, with and without a length out-parameter, a missing path,
  NULL and a directory) and `test_startup_paths` (39). 5 mutants caught (cap `+ 2`, `len > max`,
  `len + 1 >= cap`, `len == 0`, the NUL terminator). Survivors, all equivalent for any input a file can
  give: the initial 4096 capacity (only the first allocation size), `ncap > cap` as `>=` (the grown
  capacity equals the old one only past the limit, which has returned already) and dropping the
  `ferror` test (needs a read error after data). `rd == 0 && len > 0` loops forever on an empty file,
  so it was stopped rather than run to a verdict.

### 2026-12-24 — block_font.c: glyph_for and tn_block_font_render split (complexity 12/13 -> under 10)
- What: `glyph_for` reads a `k_glyphs` table (letter -> glyph, the three gap characters share the blank
  glyph) instead of an eleven-case switch; `tn_block_font_render` is the row loop over `put_text_row`
  (letters and the gap column), `put_glyph_row` and `put_col` (the one bounds check, which empties the
  buffer on overflow). Output is byte-identical.
- Verify: `test_block_font_golden` (hash recorded from the old code over every 1-3 character string
  from the font's letters, lower case, gap characters and unsupported characters, plain and raw, every
  buffer capacity up to the output size + 3, NULL arguments) and the existing `test_block_font` (13).
  6 mutants caught: the overflow bound, upper-casing, a table row, the gap column in raw mode, the
  last-letter gap, the plain-mode `#` test.

### 2026-12-24 — log.c: put_escaped, span_api_key, tn_log_parse_level split (complexity 14/13/6 -> under 10)
- What: `put_json_escaped` (switch over the JSON escapes) and a flat `put_escaped`; `api_key_keyword_len`
  (which spelling of the keyword) so `span_api_key` only scans the value; `tn_log_parse_level` reads
  a `k_levels` table instead of an `else if` chain. Output is byte-identical.
- Verify: `test_log_golden` (hash recorded from the old file: `tn_log_render` in text and JSON for
  every byte 1-255 inside a message with and without a trailing newline, 29 credential shapes
  (api_key / api-key / apikey with quotes, `=` or `:`, Authorization, Bearer), a 7-byte buffer, and
  `tn_log_parse_level` / `tn_log_parse_format` for every name, a near miss and NULL). 5 mutants
  caught: apikey keyword length, JSON 0x7f escape, a level row, the `\r` case, the single-quote skip
  after the keyword (the last one survived until two corpus rows were added and the hash re-recorded
  from the old code).
### 2026-12-24 — complexity tail, batch 4: math, transformer, kv_cache, eval, distributed
- What: split ~45 functions over CC 10 / 100 lines / nesting 3 into `static inline` helpers (the
  packed ternary kernels for every ISA, `quantize_to_q8k`, `dot_q5k_row`, f16/bf16/i4/i8 task
  kernels, `gemm8_q4k_x8_q8k_tokens`, `moe_ffn_forward`, `moe_router_forward_opts`,
  `moe_experts_forward`, the legacy MoE dequant paths, `attn_head_tiled`, `stop_matcher_feed`,
  `gen_session_start/end`, `kv_compress_to_4bit`, `selfcheck_cache_find`, `dist_plan_connect`
  and others); baseline entries deleted, none added. The per-group scales test moved to
  `tests/test_packed_group_scales.c` so no baselined file grew.
- Why: complexity ratchet; the long kernels were the largest remaining entries.
- Verify: old tree (base `53b14d2`) vs new tree, same inputs, bit-exact output on every ISA tier
  this CPU runs (generic, AVX2, AVX-512, VNNI, VBMI, AVX-VNNI, vnni256); paired old/new timing
  loops level within the +-5% noise of this VM; tiny-model CLI and a loopback
  `--rpc-worker`/`--remote-layers` run print the same text. NEON and dotprod files only pass an
  aarch64 `-fsyntax-only` compile (not run).
- Parked: `gemv8_q4k_x8_q8k` (CC 9, 199 lines): rewriting it on the shared helpers measured
  +3.6..5.6% slower at 16 blocks (563 -> 594, 550 -> 581, 566 -> 587 us), so it stays as is.
- Bug found and fixed: the AVX-512 per-group ternary kernel read `scales[g]` instead of
  `scales[i * n_groups + g]` (see mistakes.md).
- Not covered: no differential test for `inject_text_into_kv` or the ternary MoE expert path.
### 2026-12-24 — OpenAI tools / tool_choice on chat completions (issue #131 part 3, #91 tools)
- What: `tools`, `tool_choice`, assistant `tool_calls` and `role: tool` messages on
  `/v1/chat/completions`, streaming and not. `api/chat_tools_parse.c` validates tools (names,
  uniqueness, 32 max) into `ChatRequest.tools` (canonical compact JSON) and normalises history
  `tool_calls`; `chat_tools_force.c` checks the combination and turns a named / sole-tool
  `required` choice into a `{"name","arguments"}` schema for the json_schema automaton (a
  `parameters` object without `properties` takes no arguments); `chat_tools_prompt.c` hands a chat
  template that mentions `tools` the messages and tools as JSON (`chat_template_apply_ex`,
  `GenerationParams.messages_json/tools_json`, control tokens neutralised on the JSON text) and
  gives every other template, and legacy tokenizers, a Hermes `<tools>` block, `<tool_call>` text for
  earlier calls and `<tool_response>` user turns; `chat_tools_output.c` reads `<tool_call>` blocks or
  a single `{"name","arguments"|"parameters"}` object (offered names only); `chat_tools_reply.c`
  buffers the generation while tools are offered and answers with `tool_calls` / `finish_reason`
  `"tool_calls"` or the text. `json_dom.c` is the bounded JSON tree they share; the C++ template
  engine gained `tojson` as real JSON and a JSON-to-`Value` reader. Removed `tools` and
  `tool_choice` from the unsupported table (`functions`, `function_call` stay 400); tools on
  `/v1/completions`, next to `response_format`/`best_of`/`mcts`, and `required` with several tools
  are 400.
- Why: clients that speak OpenAI tools (agent frameworks) could not use the server.
- Affected: `src/api/chat_tools_*.c`, `json_dom.c`, `json_parse.c`, `chat_request_parse.c`,
  `chat_unsupported.c`, `http_chat.c`, `http_completions.c`, `sse_stream.c`, `request_params.c`,
  `src/tokenizer/chat_template*.cpp`, `gen_prompt.c`, `tests/make_tiny_native.py` (optional context
  length), openapi, README, WEBUI_GUIDE, CHANGELOG.
- Verify: `tests/test_chat_tools.c`, `test_json_dom.c`, `test_chat_template_tools.c`,
  `tests/e2e_tools.sh --tiny` (text layout and template path), `e2e_unsupported_params.sh --tiny`.

### 2026-12-24 — response_format json_schema (issue #131 part 2)
- What: `response_format: {"type":"json_schema","json_schema":{"schema":{...}}}` on
  `/v1/chat/completions` and `/v1/completions`. `api/json_schema_compile.c` compiles a JSON Schema
  subset (type name or list, properties, required, enum, const, items, additionalProperties true or
  false, nesting; annotations ignored) into a `JsonSchema` (`sampling/schema_grammar.h`); any other
  keyword is a 400 naming it. `sampling/schema_grammar.c` is a byte-level pushdown automaton over
  it (strings, numbers and literals reuse the `grammar_json.c` states); `fsm.c` dispatches to it
  when `FSMState.schema` is set, so the token mask, EOS rule and every generation path (batched,
  best-of, CLI) use it. `GenerationParams.json_schema` is borrowed from `ChatRequest.output.schema`.
  `response_format` parsing moved to `api/chat_response_format.c`.
- Why: structured extraction with a guarantee, not a hope: the mask can only produce documents that
  validate. Properties come in schema order and only listed ones, which keeps both
  `additionalProperties` values valid and the automaton a plain stack machine.
- Verify: `test_schema_grammar` (280 checks: accepted and refused documents per schema, prefixes,
  every refused keyword named, limits, the token mask, random walks that end in valid JSON),
  `test_response_format`, `test_chat_request_golden`, `tests/e2e_json_schema.sh --tiny` (24 random
  model runs validated by an independent Python checker, a negative control, streaming equals
  non-streaming, `/v1/completions`, 400s naming keywords).
- Not covered: `pattern`, `minimum`, `minLength`, `anyOf`, `$ref` and the other keywords (400);
  `minItems`/`maxItems`; free-form objects (no `properties`); a property order other than the
  schema's.

### 2026-12-24 — complexity tail, batch 2 (api, sampling, reasoning, rag, agent, update)
- What: 33 functions over CC 10 / 100 lines / nesting 3 split into helpers, output unchanged:
  `sampler_settings_sanitize`, `sampler_apply_penalties`, `sampler_apply_truncation`,
  `sample_top_k`, `watermark_detect`; update validators, web base and cache loader;
  `rag_find_top_k`, `auto_save_memory`, `copy_file_synced`, `vector_db_open`; `generate_mcts`,
  `mcts_options_clamp`, `prm_score`; agent exec policy, tag parser, approval prompt; the small
  api helpers (`mime_for_path`, `hex4`, `http_parse_content_length`, `extract_id_field`); the
  `/v1/models`, `/v1/config`, prompt-cache and `/v1/update` builders; `chat_template_detect`, the
  DeepSeek and Mistral compilers, the watermark endpoint. Two files kept under the 500-line limit by
  moving code out: `src/api/config_runtime_json.c` (the `runtime` member of `/v1/config`) and
  `src/rag/file_copy.c` (`rag_copy_file_synced`). `src/api/json_scan.c` (`hex_digit`) was touched.
  Baseline entries for the 33 functions deleted.
- Verify: one golden hash test per area (`test_sampling_golden`, `test_update_tail_golden`,
  `test_rag_tail_golden`, `test_mcts_options_golden`, `test_prm_score_golden`,
  `test_agent_tail_golden`, `test_api_small_golden`, `test_api_json_golden`,
  `test_api_text_golden`), each hash recorded from the code before the split and unchanged after.
  Mutation checks one mutant at a time; the survivors are equivalent or need fault injection
  (listed in the commit messages). `tests/e2e_search_tiny_diff.sh`: 36 `--mcts`, `--reasoning`
  and best-of runs on the tiny native model, old and new binaries byte-identical. gcc `make test`
  green; clang built with `make release CC=clang` and the new goldens linked unsanitized (the
  clang sanitizer runtime is missing in this container).
- Notes: the commit "Split the /v1/models, /v1/config, prompt-cache and /v1/update builders" says
  old and new output were dumped and compared as text; that holds for the update and `api_info`
  code, while for the rest the equal golden hash is the evidence. The `update` hash in
  `test_api_json_golden` raced a background fetch under clang; every JSON read now holds the fetch
  in flight and the hash was re-recorded from the old code (three runs, stable).
- Parked: `batch_scheduler.c` (4 functions), `http_server.c` (2), `api_selfcheck`, `prm_load`
  (needs a GGUF file), `generate_with_reasoning` (no caller: delete instead of split).

### 2026-12-24 — POST /v1/completions and POST /v1/embeddings (issues #131 part 1, #91)
- What: `/v1/completions` (raw `prompt`, non-streaming and SSE, `text_completion` objects, `cmpl-`
  ids) runs the chat pipeline: `http_chat.c` `gen_route(completion)`, `ChatRequest.prompt`,
  `SseIdent.completion`, `completion_build_prompt()` (`GenerationParams.raw_prompt`); `echo`,
  `suffix`, `logprobs` > 0 and several prompts are 400s like the other unsupported parameters.
  `/v1/embeddings` (`http_embeddings.c`, `embeddings_request.c`, `embeddings_response.c`) runs the
  `--memory-db` embedder on the whole engine, created on first use (`ApiContext.embed`), float or
  base64 vectors, 501 when `embedder_supported()` is false. Queue admission moved to
  `http_admit.c` (shared by the three routes); both new routes are exempt from `--rate-limit`.
- Why: OpenAI clients (LangChain, llama-index, openai-python) call these two routes before chat.
- Verify: `test_completions_api` (38 checks: prompt field, unsupported params, wire format, request
  and response of embeddings, `embedder_supported`), `test_openapi`, `tests/e2e_completions_embeddings.sh
  --tiny` (completions and streaming equal, refusals, API key, CORS, base64 round trip, an
  embedding between two completions leaves the text unchanged), `e2e_openai_shape.sh --tiny`,
  `e2e_unsupported_params.sh --tiny`; gcc and clang `make test`.
- Not covered: `tools`/`json_schema` (separate work); `n`, `logprobs`, `echo`, `suffix`, prompt
  batches and `dimensions` stay refused. The 501 path is a unit test: no tiny MoE model exists.

### 2026-12-24 — docs, --help and link drift (issue #129)
- What: `--json` help lines moved under `--json`; `kv_type_parse` accepts `int8`/`int4`; WEBUI_GUIDE
  vision example uses `vision.bin`/`projector.bin` and names `tools/extract_multimodal.py`; CI
  badge, `README.md#ui-ux`, `#build` and `#qwen3-8b` anchors fixed, RELEASING.md no longer links a
  workflow that #118 removed. New `tools/check_md_links.py` (+ unit test): relative links, heading
  anchors (GitHub slugs) and workflow badges in README, CONTRIBUTING, SECURITY and docs/*.md.
- Verify: `tools/test_check_md_links.py` (the anchor check first passed everything because of a
  bug the unit test caught); the checker found all four dead links before they were fixed;
  `test_kv_quant` alias cases; args golden re-recorded (help text hashes, and `--kv-type int8|int4`
  now accepted).
- Not done here: generating the CLI tables from the schema (a larger change, left open).

### 2026-12-24 — REPL command namespace, [gen] ordering, /agent and /context (#127, #137)
- What: `repl_is_command_line` / `repl_prompt_text` (unknown `/x` refused, `//x` is a prompt);
  `GenerationParams.defer_summary` + `gen_log_throughput` so the REPL prints `[gen]` after
  `md_render_flush` + `fflush(stdout)`; `run_agent_loop` renders the prompt with the model's chat
  template, bounds the loop by `n_prompt + max_tokens` (it used to stop inside a long prompt, a
  pre-existing bug that surfaced once the prompt was templated) and skips end-of-generation
  pieces; `/context` shows the last reply's `current_pos + prompt + completion` tokens, or says
  none yet / not counted (speculative, /agent).
- Verify: `test_repl_input` (2 mutations caught); `tests/e2e_repl_commands.sh` on SmolLM2: 11
  checks pass, and 8 fail on the previous binary (unknown command sent to the model, text after
  the `[gen]` line, `<|im_end|>` printed, empty /agent answer, /context 0).
- Note: commit e1a1b00 ("wip: repl command namespace") was pushed before verification; this
  commit completes it.
### 2026-12-24 — web UI keyboard, ARIA and phone polish (issue #142)
- What: `App.svelte` handles `Escape` (window keydown) and Tab inside the dialog, focuses Close on
  open and returns focus to the opener (`bind:this` on the Settings/Watermark buttons). Brand is an
  `<h1>` (text shown under 640px, block logo above). `ChatWindow`: textarea `aria-label`,
  `:focus-visible` ring, `.messages` `role="log" aria-live="polite"`. Global
  `@media (pointer: coarse), (max-width: 768px) { button { min-height: 44px } }`; every `:hover`
  rule sits in `@media (hover: hover)`. `ModelInfoPanel` drops the literal `·` spans for a CSS gap.
- Verify: Playwright 390x844 / 820x1180 / 1440x900, before/after: button heights 30-35 -> 44 on
  mobile and tablet (desktop unchanged); `h1` count 0 -> 1; Escape closes both panels and focus
  returns to the trigger at desktop and mobile; model line text no longer contains separator
  items; mobile top bar screenshot shows crisp text brand, no speckled wordmark.

### 2026-12-24 — web UI contrast, disabled buttons and streaming scroll (issue #140)
- What: global `a { color: var(--accent) }` and `button:disabled` (0.45 opacity, not-allowed) in
  `App.svelte`; the per-component disabled-opacity rules were removed so one rule applies. Light
  `--accent` `#1f8a5f` -> `#176b49`. New `lib/scroll.ts` (`isNearBottom`, 48px) drives
  `ChatWindow` auto-scroll: it follows only while at the bottom, jumps with `behavior: 'auto'`, and
  a send re-enables following. Only the scroll helper was added around the logic Stop/New chat use.
- Verify: contrast computed: accent on white 4.32 -> 6.49, on `#f7f8fa` 4.07 -> 6.11, default link
  on `#12151c` 1.94 -> accent 11.59. Playwright (dark): link rgb(0,0,238) -> rgb(126,226,168);
  disabled Send opacity 0.5/pointer -> 0.45/not-allowed; after 6 replies scrollTop 20 of 294
  (smooth scroll never arrived) -> 298 of 298; scrolled up mid-stream stays at 0.
  `webui/tests/scroll.test.mjs` (5 tests).

### 2026-12-24 — web UI Settings/Watermark open as an overlay drawer (issue #139)
- What: `App.svelte` renders the active panel inside a fixed right-hand `<aside role="dialog">`
  (36rem wide, full-width sheet under 768px) with a backdrop, a title and a Close button; the body
  scrolls on its own with scroll-shadow edges. `SettingsPanel` loses its `max-height: 55vh` and
  inline border, `WatermarkPanel` its border: both are now plain content. The chat no longer moves.
- Verify: Playwright on a tiny-model server, before/after: `main` y/height at 1440x900 with
  Settings open 616/284 -> 88/812 (Watermark 280/620 -> 88/812); at 390x844 664/180 -> 167/677.
  Screenshots show the scroll shadow at the drawer's bottom edge. `npm run check`/`lint` clean.
### 2026-12-24 — self-check names act-quant for ternary models only (issue #130, item 3)
- What: `selfcheck_run` reports `act_quant` as `n/a` when `layers_are_ternary` is false;
  `selfcheck_format` then omits `act-quant`, and a dense model on a BF16 head is "already the
  reference" (both passes were the same numerics, so it printed a meaningless +0.00%).
- Verify: `test_selfcheck` (line with and without act-quant); `e2e_selfcheck.sh <dense.gguf>` fails on
  the old `selfcheck.c`. The same script's int4 check asserted a FAIL verdict from a random tiny
  model, which depends on the CPU (-1.23% here, and an improvement passes by design); it now checks
  the line's content.

### 2026-12-24 — the Active line has one thread count (issue #130, item 2)
- What: `rebuild_summary` no longer prints the profile's own `%dT`; the `Active: N threads |`
  prefix already names the threads in use, and the two can differ (`Active: 2 threads | ... | 4T`).
- Verify: `test_hw_projection` asserts the summary has no `NT` (fails on the old summary).

### 2026-12-24 — best-of and mcts summaries start on their own line (issue #130, item 1)
- What: the `[best-of]` and `[mcts]` lines in `session_run.c` begin with a newline like the plain
  path's `[gen]` line; the terminal-only blank line before them is gone (the reply's line is ended
  by that newline instead). Same layout in all three decoding paths.
- Verify: `tests/e2e_search_summary.sh` on SmolLM2 Q8_0: fails on the old binary (best-of and mcts
  joined to the reply), passes now.

### 2026-12-24 — empty or unknown model file is refused up front (issue #130, item 4)
- What: `core/model_format.c` (`tn_model_format_detect`) reads the first four bytes and names the
  file GGUF, native, empty, unknown or unreadable; `session_startup` refuses the last three at
  once, so a 0-byte `.gguf` no longer prints `Model format: native ternary` before failing.
- Verify: `test_model_format` (two mutants caught); `e2e_cli_exit_status.sh` empty-file check;
  real run on a 0-byte and a text file: exit 1, one error line, no calibration.

### 2026-12-24 — hardware profile shows model figures once, from the loaded model (issue #128)
- What: `tn_hardware_profile_init` no longer seeds `weight_bytes_per_tok`, the ceiling or
  `model_fits_l3` from BitNet-2B constants (`hw_model_constants.h`, `tn_hw_classifier_bytes` and
  `tn_hw_cached_ceiling` are gone). The startup box has hardware rows only; the `Active:` summary
  has no ceiling. `tn_hardware_profile_log_model()` prints one `[profile]` line after load
  (Data/token, Model in L3 with the L3 size, ceiling, bandwidth); both loaders call it.
  `set_classifier` only records the format.
- Verify: `test_hw_projection` (init has zero model figures, box has no model rows, loaded-model
  figures and the L3 verdict; two mutants caught). SmolLM2 Q8_0 (144.8 MB file) before:
  1149 MB, Model in L3 no, ceiling 47.0, then 138 MB / 302.6. After: one line, 138 MB, YES (260 MiB
  L3), 302.6 tok/s. The old reference tests of the removed projection functions were deleted.
### 2026-12-24 — metadata-only commands stop at the header (issue #126)
- What: `session_metadata_command()` (`src/cli/session_meta.c`), called at the end of
  `session_early_command` after the pre-flight, runs `--plan-layers` (always) and
  `--watermark-detect` (unless `--self-check` / `--perplexity` is given, as before) from the file
  header: `session_probe_format`, `mapped_file_open_lazy` (new: no `MAP_POPULATE`, no WILLNEED /
  hugepage advice), `gguf_read_header` + `config_from_gguf` (or `config_read` for a native file),
  then `session_plan_layers` / `session_setup_tokenizer` + `session_watermark_detect` (both
  un-statics of the old functions). Nothing else is created, so nothing else is released. The
  banner and hardware lines are not printed. `--plan-layers` sizes are validated up front
  (`plan_malformed` in the pre-flight table) instead of read with `atof`.
- Why: both commands loaded the weights and KV cache, and the weights were pre-faulted.
- Verify: `tests/test_session_meta.c` (a 32 MiB padded header-only model: child peak RSS grows
  < 4 MiB; lazy vs eager mapping; 3 mutants + the precedence mutant caught); `e2e_native_load.sh`
  plans and scores watermarks on a 92-byte header-only file; SmolLM2-135M Q8_0, same output:
  `--plan-layers` 261 -> 4 ms and 689 -> 13 MB RSS, `--watermark-detect` 226 -> 49 ms, 689 -> 13 MB.

### 2026-12-24 — pre-flight validation before any model I/O (issue #125)
- What: `args_preflight()` (`src/cli/preflight.c`, `include/cli/preflight.h`) runs in `main.c` right
  after the early commands (`--version`, `--check-update`) and before the banner, the format probe
  and hardware tuning. A rule table (`FlagRule`) holds the cross-flag checks, a path table
  (`InputPath`) every flag that names a file or directory (exists, right kind, readable). Each
  problem is printed with its flag; any problem exits 1. The late checks in `session_dist.c`
  and `vision_pipeline.c` stay (the layer range against the model's layer count needs the model).
- Why: `--image` without `--vision`/`--proj` loaded the whole model, ignored the image and exited 0.
- Verify: `tests/test_preflight.c` (26 checks; 4 mutants caught); `tests/e2e_native_load.sh` runs the
  binary (exit 1, model never loaded; removing the `main.c` call fails 4 checks); real run with
  SmolLM2-135M: `--image x.png` exits 1 in 3 ms. `--chat-template-file` unreadable: warning -> error.

### 2026-12-24 — one bounds table for `pz config`, CLI flags and chat requests (issue #123)
- What: `pz_config_validate_flag()` (`config/pz_config_validate.c`) checks a `--flag`'s number or
  choice against the schema key of the same name; `parse_known_flag` in `cli/args.c` calls it before
  any flag group runs. `ScalarField.key` in `api/chat_request_parse.c` names the schema key bounding
  each JSON number (`pz_config_check_number`); a miss returns `TN_ERR_INVALID_ARGS` with
  `ChatRequest.invalid` ("temperature: -1 is outside 0..10"), which `chat_parse_body` sends as the
  400 through the new `chat_request_error_text`. Range text prints bounds with `%.15g`.
- Why: each surface had its own (or no) bounds, so `--temperature -1` ran and a request with
  `"temperature": 99` was clamped to 5.
- Verify: `tests/test_validation_shared.c` (fails to link without the fix); goldens re-recorded
  deliberately: `args_golden.txt` (30 flag values that parsed now fail; the rest differ only in
  message text), `test_args_extras_golden` (`--spec-length` above 64), `test_chat_request_golden`
  (bodies 18, 56), `test_config_save_golden` (bounds text). Overlap: one edit in `http_chat.c`
  (`chat_parse_body`) and additive edits in `args.c`.
### 2026-12-24 — gen_queue_acquire_n split into take / enqueue / wait steps (complexity 17 -> 4)
- What: `take_if_free` (also used by `gen_queue_try_acquire_n`, which had the same test),
  `enqueue_waiter`, `leave_queue` (unlink + grant the ones held back), `report_position`
  (on_wait with the lock dropped), `sleep_until_wake` and `wait_for_grant`; `gen_queue_acquire_n`
  is clamp, fast path, full check, enqueue, wait.
- Verify: `test_gen_queue_golden` (hash recorded from the old function, equal on gcc and clang:
  ~5000 single-threaded scenarios over capacity, units held, 0-2 pre-seeded waiters of any size,
  max_waiting, requested units -1..5, 1 ms or no deadline, and a callback that is absent, stops,
  releases, or both; a callback runs unlocked so it can release from the same thread) plus three
  timing tests (leaves at its deadline, a grant in the callback returns at once, no deadline keeps
  waiting past the first one-second wake-up) and the existing `test_gen_queue` (34). 13 mutants
  caught, including the queue-full bound, FIFO append, abort and timeout leaving the line,
  grant-during-callback, deadline cap and `timeout_ms > 0`. Survivors: `max_waiting <= 0 ||`
  removed (equivalent: `n_waiting >= 0` is true then) and `me->granted ||` in `sleep_until_wake`
  (only a grant landing between the deadline and the wake-up differs, a race the single-threaded
  grid cannot hit; `test_gen_queue` runs the threaded cases).

### 2026-12-24 — http_scan_framing split per header (complexity 17 -> 4)
- What: `framing_content_length` (value copy, strict parse, conflicting repeat),
  `framing_transfer_encoding` (note it, look for "chunked") and `framing_line` (which header, by
  name length and case-insensitive prefix) with the name lengths as `CL_NAME_LEN` / `TE_NAME_LEN`;
  `http_scan_framing` keeps the request-line skip and the line loop. Request-smuggling rules are
  untouched.
- Verify: `test_http_framing_golden` (hash recorded from the old function, equal on gcc and
  clang: 6000 generated blocks plus every prefix of three blocks; values valid, empty, signed,
  hex, overflowing, padded, 62-65 byte zero-padded; repeated equal and conflicting lengths;
  chunked in any case or partial; CRLF, LF, no final newline). 14 mutants caught: the 64-byte
  value limit (both directions, after zero-padded values were added: overflowing digits had hidden
  it), repeat check, parse result sense, has flag, chunk scan bounds and case, both name length
  and case checks, the transfer-encoding flag and the final-line exit.

### 2026-12-24 — md_process split into marker search and three emit cases (complexity 17 -> 4)
- What: `md_next_marker` (earliest of fence, bold, single backtick via `md_consider`),
  `md_emit_unmarked` (no marker: emit all but a two-byte tail), `md_emit_unclosed` (open marker:
  emit up to it, or everything past the 4 KiB valve) and `md_emit_construct` (styled body);
  `md_process` is the loop over them.
- Verify: `test_md_render_golden` (hash recorded from the old function, equal on gcc and clang:
  3000 generated streams cut
  at random points, colour on and off, valve streams for each marker including one byte at a
  time through exactly 4096 pending bytes) and the existing `test_md_render`. Mutants caught:
  marker choice (tie-less comparison removed, wrong marker string, backtick dropped), hold-back
  size and its threshold, valve `>` vs `>=` and `+ 1` (after the 1-byte-piece streams were added),
  emit-all vs emit-prefix, consume length, body length, fence colour. Equivalent survivors:
  `pos >= m->pos` -> `>` and `> m->pos + 1` in `md_consider`: two marker kinds can never start at
  the same byte or one byte apart (a fence is skipped by the single-backtick search; `**` and a
  backtick differ in the first byte).

### 2026-12-24 — embedder_generate split into reset / accumulate / pool (complexity 17 -> 5)
- What: `embedder_reset_state` (clear the dedicated KV cache, rewind position and window),
  `embedder_accumulate` (forward pass per token, sum of the final hidden state), `embedder_pool`
  (mean, then L2 normalise) and `embedder_args_ok`; `embedder_generate` allocates and calls them.
  Same operations in the same order, so floats are bit-identical.
- Verify: `test_embedder_golden` (new; hash recorded from the old function on a tiny synthetic
  model: 13 texts incl. 511/512/513-byte inputs, invalid arguments, one embedder reused long to
  short) and `test_state_is_reset_per_text` (KV cache, position and window of a reused embedder
  equal a fresh one's). Mutants caught: value/key cache clear, window length, position update,
  accumulate `+=`, mean divisor, `n_tokens > 0`, norm threshold, normalise loop. Equivalent
  survivors: `es->current_pos = 0` (dead store, the loop sets the position before any read) and
  `emb->embed_dim` -> `cfg->dim` (`embedder_init` sets them equal). A/B at -O3 over 12000 embeds:
  identical output hash, 9.3-10.7 s old vs 8.5-9.7 s new (noise).

### 2026-12-24 — detect_physical_cores parser split out (complexity 17 -> 3)
- What: the /proc/cpuinfo loop moved to `tn_cpuinfo_core_count(FILE *)` in
  `threading/cpuinfo_cores.c` (helpers `read_field`, `coreset_add`); `detect_physical_cores` is
  fopen + count + the logical-core fallback (`logical_cores`, which also replaces the duplicated
  sysconf fallback). `TP_MAX_CORES` became `TN_CPUINFO_MAX_CORES`. The parser in `cpu_probe.c`
  records pairs at blank lines instead of at "core id", so it was left alone.
- Verify: `test_cpuinfo_cores_golden` compares the new function with a helper-split copy of the old
  loop over 4000 generated texts and around the 512-pair cap, plus a hash recorded from the original. Eight mutants
  caught (cap `>=`, either half check, pair equality, missing-colon handling, reset of the
  physical id, all three prefix lengths); the first run missed the `core id` prefix length, so
  near-miss lines (`core ix`, `physical ix`) were added.

### 2026-12-24 — tokenizer_encode split into encode steps (complexity 17 -> 8)
- What: `tokenizer_encode` is a loop over `encode_step`, which does one of: a neutralised
  placeholder, a special token, or `encode_plain_run` (`encode_text_run` pre-tokenizes and encodes
  a run). An `EncodeJob` carries the text and token budget. Bug fixed in the same pass: a special
  whose id is -1 (nonzero length) made the plain-run loop stop at once and the outer loop spin on
  the same byte; the plain run now always takes one byte, so the entry is encoded as text.
- Verify: `test_tokenizer_encode_golden` (hash recorded from the old code over 3 special
  configurations x 3 pre-tokenizers x generated texts x 9 token budgets; the hash is unchanged).
  Mutations caught: `>=` to `>` on the budget check, placeholder advance 4 to 3, special advance,
  swallowed pre-tokenizer failure, both boundary checks of the plain run, and the id-less special
  guard (after the test asserted the exact tokens). Speed A/B at -O2 on the golden workload:
  0.60 s old vs 0.60 s new.

### 2026-12-24 — boolean words, Vary: Origin and the progress line (issue #141)
- What: `pz_config_bool_canonical` (true/false, 1/0, yes/no, on/off, any case) is used by the
  boolean validator and by `store`, so env, file and `pz config set` agree and the stored value is
  always `true`/`false`. `cors_format_headers` returns `Vary: Origin` alone for a refused or absent
  Origin while an allowlist is active (nothing when CORS is off). `WWW-Authenticate` was done in
  the #136 change. Item 2: `tn_progress_stage` marks a terminal progress line open
  (`tn_log_progress_open`); the next log or status line (`tn_logv`, `tn_log_out`) first ends it with
  one newline, so `[2/4] Loading weights...` no longer runs into `Model format: ...`.
- Verify: `test_bool_words`, `test_format_headers_refused_origin_varies`; both config goldens
  re-recorded (only boolean results and the boolean error text change);
  `test_progress_line_is_ended` (mutation caught); `tests/e2e_api_auth.sh --tiny` 18/18 including
  the five Vary checks; `e2e_stdout_contract.sh --tiny` pty check fails on the old binary (1 line
  joined) and passes on the new one.

### 2026-12-24 — web UI Stop works in every phase and New chat cancels a streaming reply (#133, #134)
- What: `webui/src/lib/generation.ts` (`GenerationSession`: idle -> running -> cancelling -> idle)
  holds the stream's abort handle and request id; `stop()` aborts the fetch immediately and sends
  the cancel request when the id is known or arrives. `ChatWindow.svelte` uses it for Stop and for
  `clearConversation()` (cancel, then clear; late tokens of a cleared reply are ignored). `api.ts`
  treats an abort while the body streams as a clean end, not an error. Bundle regenerated.
- Verify: `webui/tests/generation.test.mjs` (5 tests; 4 mutations caught after one stronger test);
  `tests/e2e_webui_stop.js` against SmolLM2 with `--metrics`: Stop at 250 ms ends the stream and
  the server counts one cancelled generation; New chat mid-stream clears and the next message
  completes. The previous bundle fails the New chat checks (2 FAIL) — it passes the Stop check
  because the opening role chunk (#120) already delivers the request id before prefill.

### 2026-12-24 — /docs is an honest route reference and works with --api-key (issue #135)
- What: `OPENAPI_DOCS_HTML` is titled "API route reference", says it is read-only and cannot send
  requests, builds its rows with `textContent`, and fetches `/openapi.json` with the key kept in
  `sessionStorage` (`pz_api_key`, the web UI's key), asking once on a 401. WEBUI_GUIDE row and
  paragraph match. Side bug fixed here: since `/openapi.json` started requiring the key (#136),
  `/docs` on an `--api-key` server could not load its own route list.
- Verify: `test_docs_html_is_an_honest_reference` (three mutations caught); Playwright on a
  `--api-key` tiny server: one prompt, 16 routes, no page errors; dismissed prompt shows
  "Failed to load /openapi.json (HTTP 401)".

### 2026-12-24 — context sized from the KV budget, not a RAM tier table (issue #121)
- What: `select_kv_strategy_ex` is `min(model seq_len, --ctx-size, budget positions)` floored at 512;
  the `KVStrategy` tiers (and their 1024/512 windows) are gone. `KVStrategyResult` now carries
  `limit` (model / budget / request) and `budget_ctx`; `kv_strategy_print` builds its line from
  them and warns when `--ctx-size` does not fit.
- Verify: `test_kv_cache` (fits-whole-context, budget-limits, request-limit, names),
  `test_kv_strategy_golden` (every grid case equals an independent formula; hash re-recorded),
  `test_simd_vnni`; five mutations caught; `tests/e2e_kv_context.sh` on SmolLM2 (8192 tokens
  kept by default, `--ctx-size` and budget limits reported, disk budget named).
- Removed tests: the four tier-threshold tests, which asserted the behaviour the issue reports.

### 2026-12-24 — stdout holds only program output when not a terminal (issue #119)
- What: `tn_log_set_status_to_stderr` / `tn_status_stream` in core/log; `tn_log_out`, the banner,
  the hardware box and the version line write to it. `session_startup` turns it on when stdout is
  not a TTY and the run is not `--server`. `run_one_shot` prints its blank lines only on a TTY.
- Verify: `test_status_stream_routing` (2 mutations caught), `tests/e2e_stdout_contract.sh --tiny`
  (piped stdout has no chrome, `--json` parses, stdout identical with stderr discarded, a pty
  run still shows the banner and hardware box).

### 2026-12-24 — Unsupported OpenAI parameters are a 400 (issues #124, #91 part)
- What: `chat_unsupported_param(key, json_text, len)` (table of tools / functions / tool_choice /
  function_call / n / logprobs / top_logprobs / audio / modalities, each with its "asks for it"
  test) is called for every field the parser would skip; the first hit goes into
  `ChatRequest.unsupported`, and `chat_read_request` answers 400 "Unsupported parameter: 'x'".
  `/v1/embeddings` (the other half of #91) stays a feature request.
- Verify: `test_chat_unsupported` (36 cases + length + in-request; 11 mutations, all caught after
  adding the "2abc" case), `tests/e2e_unsupported_params.sh --tiny` (17 checks).

### 2026-12-24 — OpenAI response envelope (issue #120, rest)
- What: `SseIdent {id, created, model}` replaces the bare id in every `sse_*` writer; one
  `ident_head` builds `{"id","object","created","model"` (model JSON-escaped, "local-model" when
  unset). `sse_write_role` sends the opening `delta: {"role":"assistant"}` chunk. `StreamState`
  carries `created` and `model`; `api_model_id` is now public.
- Verify: `test_sse_envelope` (exact role chunk, final chunk, full response; created above 2^31),
  mutations on the format string / role / data prefix / usage caught, `tests/e2e_openai_shape.sh
  --tiny` parses the real non-stream and stream output as JSON.

### 2026-12-24 — scheduler_main split (complexity 18 to under 10)
- What: `stop_all_locked`, `cancel_aborted`, `any_slot_done` extracted; `scheduler_main` calls
  them in the old order; baseline line removed. New `test_stop_aborts_running` in
  `tests/test_batch_scheduler.c` (stop mid-generation and right away: every request ends before
  its 400-token limit, one reports CANCELLED, nothing active or pending). Passes on the old code.
- Mutations: no abort flag, no stop call, no `n_pending--` are caught. Survivors, justified:
  `if (!any_done) step()` -> `step()` (a done slot makes the next step a no-op) and dropping
  `cancel_aborted` (the test prompts are one step long, so no request is ever mid-prompt).
- Verify: the test needs a model (SmolLM2-135M Q8_0 here), full gcc/clang `make test`, TSan.

### 2026-12-24 — Bad request chat_template is a 400; chat_build_prompt split (issue #138)
- What: `chat_build_prompt` 17 -> small: `chat_prompt_fail`, `chat_collect_messages`,
  `chat_neutralize_messages`, `chat_compile_legacy`, plus `request_template_renders`, which
  renders the request's own template once and refuses an empty result with 400.
- Verify: `tests/e2e_chat_template_error.sh --tiny` (5 checks; with the empty-output test
  removed three fail), full gcc/clang `make test`, gate.

### 2026-12-24 — API key gate: public UI shell, typed error bodies (issues #136, #120 part)
- What: `gate_api_key` skips GET outside `/v1/`, `/metrics`, `/openapi.json`; 401 adds
  `WWW-Authenticate: Bearer`. `http_error_type(status)` is the one status -> error.type table
  used by every error writer. Unknown `/v1/` GET is a JSON 404 (was the SPA page, 200). The web
  UI sends the key from sessionStorage via `authFetch` and prompts once on a 401.
- Verify: `test_http_response` (table + body), `tests/e2e_api_auth.sh --tiny` (13 checks),
  Playwright page load against `--api-key` server (one prompt, key kept, no page error).

### 2026-12-24 — Config writes need an origin or a key (issue #122)
- What: `api_config_write_allowed` takes `has_api_key`. No `Origin` is accepted only with a key
  (the router already checked the bearer); wildcard CORS without a key refuses every write; the
  handler logs each accepted and refused write at warn level with the origin.
- Verify: `test_config_endpoint` (new matrix), a real server on a tiny model: no key ->
  no Origin 403, own origin 200, foreign 403; wildcard without key 403; with key and bearer 200.

### 2026-12-10 — configure_server split (complexity 18 -> under 10)
- What: the one function that copied every server setting is now five by topic
  (`configure_access`, `configure_ui`, `configure_generation`, `configure_model`, plus the
  existing `configure_limits`). Behaviour is unchanged, pinned by
  `test_configure_server_golden` (100,000 generated sessions, every written setting hashed,
  recorded from the old code on gcc and clang under ASan/UBSan; the test includes the static
  source file).
- Verify: `make test` gcc and clang, gate, 19 mutations all caught.

### 2026-12-10 — api_host_allowed split (complexity 18 -> under 10)
- What: the loopback test and the CORS-origin comparison moved into `is_loopback_host` and
  `origin_names_host`. Behaviour is unchanged, pinned by `test_host_allowed_golden` (300,000
  generated Host headers and CORS configs, hash recorded from the old code on gcc and clang
  under ASan/UBSan).
- Verify: `make test` gcc and clang, gate, ten mutations (one equivalent: `<=` for `==` in the
  loopback length check, since the NUL byte stops `strncasecmp`).

### 2026-12-10 — Dependabot PR triage (#95-#103)
- What: fixed the lockfile (#103) and prettier formatting (#99) so their checks pass; #101,
  #98 and the three Actions bumps need no change. #100 (vite-plugin-svelte 7) and #102
  (TypeScript 7) cannot be adopted: they need Svelte 5 / Vite 8 and a typescript-eslint
  that supports TS 7. `.github/dependabot.yml` now ignores those major bumps.
- Verify: web UI test, svelte-check, eslint, prettier, build and bundle diff on each bump;
  xterm 6 rendered a coloured line through `capture.mjs`.

### 2026-12-10 — json_skip_value split (complexity 18 -> 8)
- What: the object and array walks in `json_skip_value` were two copies of one loop; they now
  share `skip_container`. Behaviour is unchanged, pinned by `test_json_skip_golden` (200,000
  generated inputs, hash recorded from the old code on gcc and clang under ASan/UBSan).
- Verify: `make test` gcc and clang, gate, six mutations of the new code all fail the golden.

### 2026-12-10 — CI-only failures fixed on the hardening branches
- What: zeroed the weights struct in `forensic_audit_suite`, `-Wno-c11-extensions` in the
  Makefile, `dladdr` image test for macOS in `test_args_golden`, sorted entries in
  `gen_webui_bundle` (bundle regenerated), numpy pinned in the CI typing step, annotations in
  `tests/make_tiny_native.py`, shellcheck fixes in four e2e scripts, clang-format of
  `update_check.c`, coverage floor raised to 58 / 46.
- Verify: `make test` gcc and clang, gate, then a dispatched CI run on the branch.

### 2026-12-10 — dist_plan_layers_by_ram split into weight, average and range-end helpers (finding 20.a)
- What: `dist_plan_layers_by_ram` (complexity 18) now uses `ram_weight`, `ram_average` and
  `range_end`; the proportional split, rounding and clamping are unchanged.
- Verify: tests/test_dist_plan_golden.c pins 6,000+ splits (layer counts -1..45, node counts
  -1..8, unknown/zero/negative/huge RAM, NULL table) with a hash recorded from the previous
  code, identical on gcc and clang. Mutations caught except four equivalent ones (last-node
  clamp, `end <= min_end`, `end >= max_end`, `n_nodes < 0` vs `<= 0`).

### 2026-12-10 — dist_plan_parse split into node parsing, validation and overlap check (finding 20.a)
- What: `dist_plan_parse` (complexity 18) now calls `parse_node` (with `node_valid`) and
  `overlaps_existing`; the log messages, the order in which a node's fields are written and the
  partly filled node a failing parse leaves behind are unchanged.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: new `tests/test_dist_plan_golden.c` hashes the return value and every byte of the plan for
  27,775 generated specs (every host x port x range, random lists of 1-10 nodes with dropped
  separators and empty tokens, adjacent and overlapping lists, a spec past the 1,024-byte buffer,
  NULL arguments, model sizes 0-40; 2,344 are accepted); hash recorded from the old code, equal on
  gcc and clang under ASan/UBSan. Mutations of the port limits, range limits, overlap tests, node
  limit, empty-list result, `fd` and host size all fail it; two survivors are equivalent (ignoring
  the `sscanf` count still fails the range check; `colon >= at` cannot happen).
- Affected: `src/distributed/dist_plan.c`, `tests/test_dist_plan_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-12-10 — vision encoder loader split into header, cursor and layer steps (finding 20.a)
- What: `vision_model_load_encoder` (complexity 18) now calls `parse_header` (with
  `header_config_valid`), `load_flat_arrays`, `layer_tables_alloc` and `load_layer`, which read
  tensors through an overflow-checked `cursor_take`; `layer_tables_free` is shared with
  `vision_model_free`. Bug fixed on the way (see `mistakes.md`): `hidden_dim` is now range-checked
  and the bounds check can no longer wrap.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: new `tests/test_vision_weights_load_golden.c` writes vision.bin files whose floats are
  their own index and checks every tensor pointer against its expected offset for six shapes,
  rejects a body cut at every point, and rejects each out-of-range header field; the old loader
  fails two of those header cases. Mutations (start offset, bound comparison, overflow check,
  hidden / heads / layer limits, tensor sizes, freeing, config assignment) fail or crash it; the
  embed-dim limit cannot be tested because a rejecting file would need over 1 GB.
  `make test` on gcc and clang.
- Affected: `src/multimodal/vision_weights_load.c`, `tests/test_vision_weights_load_golden.c`,
  `CHANGELOG.md`, `docs/ai/mistakes.md`, `tools/complexity_baseline.txt`.

### 2026-12-10 — memory_search split into clamp, filter and top-k steps (finding 20.a)
- What: `memory_search` (complexity 18) now validates through `args_valid`, clamps the result
  count with `memory_search_clamp_k`, searches through `search_top_k` and filters with
  `memory_search_fill` (the clamp and the filter are public for the test). Two edge cases are now
  deterministic instead of depending on `malloc`: a negative `max_results` returns -1 (it asked
  `malloc` for a huge block), and `max_results == 0` returns 0 without embedding the query
  (it relied on `malloc(0)` returning non-NULL).
- Why: finding 20.a; the function left the complexity baseline.
- Proof: `tests/test_memory_search_golden.c` (clamp over every (max_results, entries) pair, the
  0.5 score boundary, skipping, the `max_results` cap, order, text pointers, NULL arguments, empty
  database, zero / negative counts; nine mutations fail it) and the new
  `tests/e2e_memory_search.sh` (tiny native model: 14 saved facts, 9 queries, descending scores >=
  0.500, no-result message, reload; SmolLM2: the 5-result cap from 6 entries; with `PZ_BASELINE`
  the whole session must match an older binary, which it does). Glue mutations (top-k count,
  entry count, query text) fail the e2e script. `make test` on gcc and clang.
- Affected: `src/rag/memory_search.c`, `include/rag/memory_search.h`,
  `tests/test_memory_search_golden.c`, `tests/e2e_memory_search.sh`,
  `tools/complexity_baseline.txt`.

### 2026-12-10 — Mamba weight-table allocation driven by a slot table (finding 20.a)
- What: `mamba_weights_alloc` (complexity 18, a 14-way `||` check after 14 `calloc` lines) now walks
  a `WEIGHT_SLOTS` table (offset and element size of each per-layer table) and
  `mamba_weights_free` frees the same table, so the two can no longer disagree.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: new `tests/test_mamba_weights_golden.c` (passes on the old code too) checks the argument
  errors (`*out` untouched), then for layer counts 1 to 257 that all 14 tables are present,
  distinct, zeroed, exactly `n_layers` long (every entry written and read back under ASan) and
  freed (LeakSanitizer). Mutations (dropped or duplicated slot, 1-byte integer tables, one entry
  too few, a skipped free, `n_layers` off by one, the `<= 0` guard) all fail or crash it; no
  allocation failure can be injected, so the OOM branch is not exercised. Mamba-130m generation
  identical old vs new binary.
- Affected: `src/runtime/mamba_state.c`, `tests/test_mamba_weights_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-12-10 — BF16 batched matmul kernel split into SIMD part and row tile (finding 20.a)
- What: `matmul_bf16_tokens_task` (complexity 19) now loops rows x token tiles and calls
  `bf16_row_tile`, which runs `bf16_tile_simd` (the AVX-512 / AVX2 lanes and their reductions,
  unchanged) and the scalar tail; the three copies of the scalar BF16 conversion in this file now
  call `bf16_to_f32`, which keeps the file at 566 lines.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: new `tests/test_bf16_tokens_golden.c` runs `parallel_matmul_bf16_tokens` and
  `parallel_matmul_bf16` over 15 row lengths x 3 row counts x 8 token counts, with and without a
  pool, against a double-precision reference (tolerance 1e-4 of sum |w x|) plus a canary after the
  output. Because the sum order differs per ISA tier the test cannot pin a bit pattern; the
  refactor was checked bit for bit instead, by hashing every output of the old and the new kernel
  built four ways (gcc and clang, native and `-mno-avx512f`): all four hashes equal. Mutations
  (token-tile length, unused-slot token, store width, row pointer) fail or crash it under ASan;
  `j + 16 < n` / `j + 8 < n` for the lane loops survive because the scalar tail then computes the
  same sum within tolerance (speed only). Kernel micro-benchmark (49,152 x 2,048, 4 threads,
  1 / 4 / 8 tokens): old 6.1-7.3 / 8.4-9.7 / 17.9-20.0 ms, new 5.8-6.3 / 7.5-9.5 / 15.7-18.3 ms.
- Affected: `src/math/parallel_matmul.c`, `tests/test_bf16_tokens_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-12-10 — thread-pool worker loop split into wait / slice / completion helpers (finding 20.a)
- What: `worker_entry` (complexity 18) now calls `wait_epoch_blocking` (the cond-wait that the
  blocking mode and the spin fallback both used to repeat), `wait_epoch_spin`, `slice_range` and
  `signal_done`; the epoch / claim / completion protocol and memory orders are unchanged.
- Why: finding 20.a; the function left the complexity baseline and the duplicated wait block is gone.
- Proof: new `test_threadpool_partition` in `tests/test_threading.c` checks, for 15 totals
  (1 to 1000) on a 4-thread spinning pool and a blocking-wait pool (2 x physical cores), that the
  slices tile [0, total) exactly, in index order, the first `total % n` one row longer, never an
  empty call; it passes on the old code too. Mutations (`<` vs `<=` in the remainder test, chunk
  size, remainder start, the last-worker wake-up, the epoch adoption, `start < total`) all fail the
  threading tests. Not observable: whether the spin loop checks shutdown and which wait mode a
  pool uses (both only change timing, results are identical). `make test-tsan` clean;
  `make test` on gcc and clang.
- Affected: `src/threading/thread_pool.c`, `tests/test_threading.c`,
  `tools/complexity_baseline.txt`.

### 2026-12-10 — template `+` adds integers; integer arithmetic no longer overflows
- What: `arith_apply` / `int_arith` in `chat_template_eval.cpp`: two integers add under `+`
  (strings and mixed operands still join), `+ - *` wrap via unsigned arithmetic, `LLONG_MIN / -1`
  and `% -1` give an undefined value.
- Why: bug found while writing the dispatch golden (`1 + 2` rendered `12`); see `mistakes.md`.
- Proof: binop golden hash with integer-`+` pairs skipped is identical on the old and new code
  (0x8cb3cfdf8001e89e), so only those pairs changed; new hash 0x60403d59ab4bff0c on gcc and clang;
  compare golden: hash with `+` templates skipped identical old/new (0x6298203b975d9803), new
  hash 0xac69c4e0c7d91c92; 22 new exact cases in `tests/test_template_eval_golden.c` (adds, mixed operands, wrap-around,
  division edge cases).
- Affected: `src/tokenizer/chat_template_eval.cpp`, `tests/test_template_binop_golden.c`,
  `tests/test_template_eval_golden.c`, `CHANGELOG.md`, `docs/ai/mistakes.md`.

### 2026-12-10 — template expression dispatch split by node kind (finding 20.a)
- What: `eval` (complexity 18) keeps identifiers, operators, `is` tests, ternaries and keyword
  arguments, and hands subscripts, attributes, filters and calls to `eval_access` and literals
  to `eval_literal`; the ternary moved to `eval_ternary`.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: new `tests/test_template_eval_golden.c` renders 50 expressions covering every node
  kind and compares exact text; expected values recorded from the old code, equal on gcc and
  clang under ASan/UBSan, and the seven existing template tests still pass. Mutations of the
  dispatch (ternary branches and condition, keyword pass-through, literal kinds, subscript vs
  slice vs attribute, filter vs call, identifier, operator kinds) all fail a template test; the
  ternary and keyword-argument ones survived every older test and fail only the new one.
- Affected: `src/tokenizer/chat_template_eval.cpp`, `tests/test_template_eval_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-12-10 — template string methods split into one function per method (finding 20.a)
- What: `jinja_string_method` (complexity 18) is now a dispatch over `str_split`, `str_strip` and
  `str_affix` (startswith / endswith).
- Why: finding 20.a; the function left the complexity baseline.
- Proof: new `tests/test_template_strmethod_golden.c` renders 14 receivers (empty, padded, repeated
  separators, undefined, numbers, none, arrays, attributes) against 43 calls (`split`, `strip`,
  `lstrip`, `rstrip` with and without characters, `startswith`, `endswith` with matching, empty,
  absent, over-long and missing arguments, unknown methods, split chained into `length` / `join`).
  Hash recorded from the old code, equal on gcc and clang under ASan/UBSan. Ten mutations (empty
  separator, separator advance, strip direction and arguments, affix side and length guard, the
  dispatch, the substring bounds) fail it; the separator-advance one only after multi-character
  splits were chained into `join`, because an array prints without its elements. `make test`.
- Affected: `src/tokenizer/chat_template_builtins.cpp`, `tests/test_template_strmethod_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-12-10 — text filters split into one function per filter (finding 20.a)
- What: `filter_text` (complexity 18) is now a short dispatch over `filter_trim`, `filter_case`,
  `filter_replace`, `filter_join` and `filter_indent`.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: the existing `tests/test_template_filter_golden.c` holds, but two mutations (trim ignoring
  a leading CR, `replace` advancing by one instead of past the replacement) survived it. The test now
  also renders an operand with CRs and the filters `replace('a','aa')` and `replace('-','--')`
  (1,156 templates); the new hash was recorded from the old code and holds on gcc and clang under
  ASan/UBSan, and ten mutations (trim sets, case direction, empty search text, replace advance, join
  separator and type check, indent width and trigger, a dropped filter) all fail it, the replace
  advance by hanging. `make test`.
- Affected: `src/tokenizer/chat_template_builtins.cpp`, `tests/test_template_filter_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-12-10 — pre-tokenizer step runner uses a class table (finding 20.a)
- What: `run_step` (complexity 18, one switch case per step) now calls `split_step`, which keeps the
  three hand-written splitters (GPT-2, Llama-3, Qwen2) and looks every other step up in the
  `STEP_CLASS` table.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: the existing 60,000-texts-per-type golden in `tests/test_pretokenize_golden.c` is unchanged
  and equal on gcc and clang under ASan/UBSan. Swapping any of eight table entries or the Llama-3
  digit width fails it. `make test`.
- Affected: `src/tokenizer/pretokenize.c`, `tools/complexity_baseline.txt`.

### 2026-12-10 — generation session setup split into request binding, stats, logging and sampling (20.a)
- What: `gen_session_prepare` (complexity 18) keeps the order of the setup steps and delegates to
  `bind_request`, `reset_stats`, `log_prompt_ids` and `init_sampling`.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: no unit test can reach it (it needs a model and tokenizer), so end to end: a 20-run CLI
  matrix on SmolLM2 and Qwen3-0.6B (greedy, seeded sampling at two temperatures with top-p, `--json`,
  repeat / presence / frequency penalties, `--stop`, empty prompt, `--max-tokens 0`, `--verbose`
  with token ids, a long prompt), a DeepSeek-V2-Lite run (MoE expert-tracking reset) and a server
  chat request with logprobs: masked output byte-identical old vs new binary. Mutations of the seed,
  the JSON state, the stop matcher (with a stop string the output really contains: the first stop
  test never fired and let it survive), the verbose token log and the penalty history each change
  it. `make test`.
- Affected: `src/transformer/gen_session.c`, `tools/complexity_baseline.txt`.

### 2026-12-10 — pre-release comparison split into identifier, release and advance steps (20.a)
- What: `cmp_pre` (complexity 18) is now `cmp_release` (a release outranks pre-releases),
  `cmp_identifier` (numeric by value, numeric below alphanumeric, else lexical with the shorter
  first) and `next_identifier`, behind a short loop.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: new `tests/test_semver_cmp_golden.c` compares every pair of 34 pre-release strings (none,
  numeric incl. leading zeros and values past a long, alphanumeric, mixed, dotted, empty identifiers,
  a lone dot, characters sorting below `.`) under five core versions: 5 x 5 x 34 x 34 sign results.
  Hash recorded from the old code, equal on gcc and clang under ASan/UBSan. Eleven mutations (every
  sign, the empty-side rules, the numeric tests, the lexical length, the advance step) fail it. The
  `rc-1` / `rc!` entries were added after a mutation that compared past an identifier's end survived
  the first pool. `make test`.
- Affected: `src/update/semver.c`, `tests/test_semver_cmp_golden.c`, `tools/complexity_baseline.txt`.

### 2026-12-10 — HTTP request reader split into header detection, framing and buffer growth (20.a)
- What: `http_request_read` (complexity 19) keeps the receive loop; `headers_length`,
  `frame_request` (Content-Length / Transfer-Encoding rules), `note_headers`, `request_complete` and
  `grow_recv` hold the steps. The two copies of the "body complete" test became one.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: new `tests/test_http_request_read_golden.c` feeds about 500 generated requests through a
  socket pair (GET/POST, CRLF and bare-LF ends, Content-Length absent, duplicated, conflicting and
  malformed, Transfer-Encoding spellings, bodies short, equal and long around the 8 KiB buffer and
  its growth, requests whose declared end sits at 8191 +- 2 bytes with extra bytes queued behind
  them, an immediate close, and an exactly 8 MiB body that the growth step refuses). Hash of the
  return code, error text, length and bytes, recorded from the old reader; equal on gcc and clang
  under ASan/UBSan. Mutations of the two header-end offsets, the completion comparison, the no-body
  rule, the 8 MiB checks, Transfer-Encoding detection and the status codes fail it; growth timing, the
  out-of-memory branch and the unreachable `+ 4096` loop limit are not observable. `make test`.
- Affected: `src/api/http_request.c`, `tests/test_http_request_read_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-12-10 — bandwidth cache loader split into line parser and two validity checks (20.a)
- What: `tn_bw_cache_load` (complexity 19) keeps the file handling; `parse_entry` reads the four
  tab-separated fields, `rate_plausible` and `stamp_fresh` hold the two acceptance rules.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: new `tests/test_bw_cache_load_golden.c` writes about 10,000 generated cache files (tag, key,
  bandwidth text, timestamp text, 3-5 fields, CRLF, no newline, empty, an over-long line, a missing
  file, NULL arguments) and loads each under 16 clock / max-age pairs; the hash covers the result and
  the stored bandwidth. Recorded from the old loader, equal on gcc and clang under ASan/UBSan. The
  limit, boundary, key, tag and field-count mutations fail it; three survivors are equivalent
  (`end != text` is implied by `g > 0`, `isfinite` by `g < 1e5` and NaN comparing false, and a
  trailing CR is ignored by `strtoll`). `make test`.
- Affected: `src/core/bw_cache.c`, `tests/test_bw_cache_load_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-12-10 — pretokenize split into step selection and step runner (finding 20.a)
- What: `pretokenize` (complexity 20) keeps the decode / piece buffer / output handling; the choice of
  split steps per pre-tokenizer type is `steps_for_type` (the step count now comes from the array
  size, not a hand-kept number) and the loop over them is `run_steps`.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: the existing `tests/test_pretokenize_golden.c` (60,000 generated texts for each of 8 types;
  hash recorded long before this change) is unchanged and equal on gcc and clang under ASan/UBSan.
  New `test_fragment_limit` there checks that exactly n fragments fit and n - 1 is refused for
  every type: the `<=` to `<` mutation survived before it and is caught now. Swapping a type's step
  list, the order in the smollm list and dropping the last step all fail; swapping the last two
  default steps (number run, then 3-digit groups) is not distinguished by the generated texts.
  `make test`.
- Affected: `src/tokenizer/pretokenize.c`, `tests/test_pretokenize_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-12-10 — auto-retrieve split into filter, formatter and injection; buffer overflow fixed (20.a)
- What: `auto_retrieve_and_inject` (complexity 19) now calls `auto_retrieve_keep_strong` and
  `auto_retrieve_format` (both in the header) and keeps only the model-bound steps itself.
- Why: finding 20.a. The old formatter passed `INJECT_BUF_SIZE - off` to `snprintf` after `off` had
  grown past the buffer (the return value is the untruncated length): with entries near the 4,096-byte
  clip, three of them wrote the closing tag past the 8 KiB heap buffer.
- Proof: new `tests/test_auto_retrieve_format.c` checks the exact text for 0-3 entries and a NULL
  text, the 0.60 score boundary and order, the 128-byte room rule, bad buffers, and 5,000-byte
  entries against a canary after the buffer. It holds on gcc and clang under ASan/UBSan. Mutations
  of the threshold, clip, room rule, NULL handling, prefix and length fail it; `off > room` is
  equivalent. No model-level run: the path needs an embedding model plus `--rag`; the injection call
  is unchanged. `make test`.
- Affected: `src/rag/auto_retrieve.c`, `include/rag/auto_retrieve.h`,
  `tests/test_auto_retrieve_format.c`, `tools/complexity_baseline.txt`.

### 2026-12-10 — template comparison parser split into operator lookup, is-test and in (finding 20.a)
- What: `parse_compare` (complexity 19) is now `comparison_op`, `binop_with_rhs` and `parse_is_test`
  behind a short function; the three copies of the binary-node construction became one.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: new `tests/test_template_compare_golden.c` renders 11 heads x 28 x 28 chained tails (every
  comparison, `is [not] test`, `in`, `not in`, incomplete forms, with and without a leading `not`),
  about 17,000 templates. The hash was recorded from the old parser and holds on gcc and clang under
  ASan/UBSan. Ten mutations (operator spellings, `not`, `not in`, the is-test name, the early
  return) all fail it. `make test`.
- Affected: `src/tokenizer/chat_template_parse_expr.cpp`, `tests/test_template_compare_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-12-09 — cache size parser split into unit lookup and checked multiply (finding 20.a)
- What: `tn_cache_parse_size` (complexity 19) now asks `unit_multiplier` for the K/M/G factor and
  refuses a size whose product does not fit in a `long long`.
- Why: finding 20.a; the function left the complexity baseline. The old code multiplied without a
  check, which is signed overflow (undefined behaviour) for input like `9223372036854775807K`.
- Proof: new `tests/test_cache_parse_size_golden.c` hashes about 6,000 generated strings (white
  space, signs, one to twenty digits, every unit letter in both cases, bad units, trailing text).
  The hash was recorded from the old code and holds on gcc and clang under ASan/UBSan. The overflow
  cases are asserted separately (they return -1 now). Mutations of the guard, the factors and the
  unit letters fail the test. `make test`.
- Affected: `src/threading/cache_probe.c`, `tests/test_cache_parse_size_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-12-09 — Mamba state allocation split into validation, tables and scratch (finding 20.a)
- What: `mamba_state_alloc` (complexity 19) is now `state_dims_valid`, `state_tables_alloc` (the
  convolution window and SSM state, with the overflow-checked sizes), `state_scratch_alloc` (the
  per-token buffers) and `zeroed_floats`, behind a short function that frees what was allocated on failure.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: new `tests/test_mamba_state_golden.c` hashes 150 generated shapes (layer counts, inner/state sizes,
  conv kernels 1/2/4, ranks), every invalid argument, an overflowing product and the NULL cases: the
  return code, the stored dimensions, alignment, zero contents and writable extent of every buffer and the
  effect of `mamba_state_reset`. The hash was recorded from the old code and holds on gcc and clang under
  ASan/UBSan. Mutations of the dimension checks and of the conv, SSM, `xz` and `xdb` sizes fail it; the ones
  that survive are an oversized convolution buffer (never read past its end), `d_conv > 2` versus `> 1`
  (both give 1 for a kernel of 2) and the two out-of-memory checks (no allocation failure can be
  injected). Mamba-130m generation (greedy and seeded, two prompts) is identical on the old and new
  binary. `make test`.
- Affected: `src/runtime/mamba_state.c`, `tests/test_mamba_state_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-12-08 — speculative generation driver split into setup, rounds and report (finding 20.a)
- What: `speculative_generate_with_callback` (complexity 20) keeps its already-extracted phases and now
  delegates the rest to `run_init` (the run's fixed inputs), `run_alloc` (batch scratch and round
  buffers, nothing left allocated on failure), `run_rounds` (draft, verify, accept, emit, commit until a
  stop condition) and `run_report` (throughput line, expert statistics, step timings); the driver is 9.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: seven whole-binary runs of speculative decoding (SmolLM2 drafting for itself: greedy and
  seeded sampling at three temperatures, spec lengths 1 to 8, a one-token run, an empty prompt, a short
  context) print byte-identical text and exit codes on the old and new binary (the bandwidth and speed
  figures are masked; two runs of the old binary agree). Mutations of the prompt-end token handling are
  not visible here (this tokenizer ignores it), and neither are `<=` versus `<` on the position and token
  limits or running the commit after a stop (the stop condition cuts the same tokens); the temperature,
  top-p and spec-length inputs, the only ones the output depends on, are caught. `make test`.
- Affected: `src/speculative/spec_decode.c`, `tools/complexity_baseline.txt`.

### 2026-12-07 — serving flags moved to the flag table (finding 20.a)
- What: `args_parse_serving` (complexity 20, nesting 8) is now a table of seven rows (`--rpc-worker`,
  `--layers`, `--rpc-bind-all`, `--remote-layers`, `--plan-layers`, `--parallel`, `--parallel-batch`) in the
  shared `args_table` engine, falling through to the limits group as before; the range messages carry the
  `PZ_PARALLEL_MAX` / `PZ_PARALLEL_BATCH_MAX` values by macro.
- Why: finding 20.a; the function left the complexity baseline, and this group now looks like the others.
- Proof: `tests/test_args_golden.c` (4,982 cases, digest of the whole `CliArgs` and the messages) and the
  three other args tests pass; the golden had no upper-bound cases for these flags (a mutation of the port,
  `--parallel` and `--parallel-batch` limits survived), so 12 boundary cases were added with the fixture
  regenerated from the old code (12 lines added, nothing else changed) and all five limit mutations now
  fail. 34 whole-binary invocations (bad ports, limits, missing values, the layer flags) are
  byte-identical old versus new apart from the version string. `make test`.
- Affected: `src/cli/args_flags_serving.c`, `tests/test_args_golden.c`, `tests/fixtures/args_golden.txt`,
  `tools/complexity_baseline.txt`.

### 2026-12-06 — vector database store split into prepare, stage, write and commit steps (finding 20.a)
- What: `vector_db_store` (complexity 20) is now `store_prepare` (legacy file upgraded or refused),
  `store_stage` (everything that can fail: capacity, the clipped text, the encoded record), `store_write`
  (record, sync, header, sync) and `store_commit` (memory) around a short driver.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: new `tests/test_vector_db_store_golden.c` hashes 60 generated databases (two to eight stores each
  across reopen cycles, texts from 0 to 6,000 bytes around the 4,096 clip, bad arguments, a closed and a
  full database, orphan bytes left by a crash, a write that fails on `/dev/full`): every result code, the
  in-memory state, the file bytes and the entries read back. The hash was recorded from the old code and
  holds on gcc and clang under ASan/UBSan. Seven of eight mutations (clip length, closed database, offsets,
  header count, seek position, commit, text index) fail it; the entry-count limit comparison is not
  observable (the next capacity check refuses the same way). `make test`.
- Affected: `src/rag/vector_db.c`, `tests/test_vector_db_store_golden.c`, `tools/complexity_baseline.txt`.

### 2026-12-05 — nucleus sampling split into candidate, cutoff and draw steps (finding 20.a)
- What: `sample_top_p` (complexity 20) is now `logits_max`, `count_candidates`, `collect_candidates`,
  `nucleus_cutoff`, `draw_from_nucleus` and `sample_candidates` (normalise, sort, cut, draw) around a
  driver that keeps the stack/heap candidate buffer and the argmax fallbacks (no candidate, no memory, a
  non-finite sum).
- Why: finding 20.a; the function left the complexity baseline.
- Proof: new `tests/test_top_p_golden.c` hashes the token and the RNG state left behind over vocabularies
  of 1 to 9,000 (around the 4,096 stack limit too), eight logit shapes (mild, wide range, all equal, heavy
  ties, few candidates, flat, with -inf/+inf/NaN, all -inf), eight `top_p` values from 0 to 1.5 and three
  seeds; the hash was recorded from the old code and holds on gcc and clang under ASan/UBSan. Sampled text
  of SmolLM2 with four `--top-p`/temperature/seed combinations is identical on the old and new binary.
  Mutations of the cutoff comparison and the sort order fail the test; the others that survive (the 20-nat
  filter constant, `>=` versus `>` on ties at the threshold or the draw, the finiteness guard that the NaN
  check already covers, the stack size) change nothing observable in float arithmetic or only memory.
- Affected: `src/sampling/top_p.c`, `tests/test_top_p_golden.c`, `tools/complexity_baseline.txt`.

### 2026-12-04 — layer worker split into info, forward and per-connection steps (finding 20.a)
- What: `dist_worker_serve` (complexity 20, nesting 5) is now `worker_send_info`, `worker_forward` (bounds
  check, sliding-window pin, the served layers, the reply) and `worker_serve_connection` around a short
  accept loop, sharing a `WorkerCtx` (layer range, model, receive buffer, the pinned window kept across
  connections).
- Why: finding 20.a; the function left the complexity baseline.
- Proof: coordinator and worker on SmolLM2 over loopback, three prompts of 24 greedy tokens on each of
  three layer ranges (10-20, 0-30, 25-30) with the worker kept running between prompts: the generated
  text is identical for old/old, new/new, new worker with old coordinator and old worker with new
  coordinator. Mutations of the layer bounds, the INFO flag and the start layer change the output; the
  position-0 reset of the sliding window does not on this model (no sliding window, so the pin never
  changes between prompts). No unit test: the worker needs a socket pair and a model.
- Affected: `src/transformer/dist_worker.c`, `tools/complexity_baseline.txt`.

### 2026-12-03 — command-line parser split into flag groups, unclaimed arguments and final checks (finding 20.a)
- What: `parse_args` (complexity 21) now walks a table of flag-group parsers (`parse_known_flag`), handles an
  argument no group claims (`parse_unclaimed`: `--version` stops parsing, `-h`/`--help` and unknown flags
  print the usage) and ends with `args_check_complete` (calibrate versus no-calibrate, `--model` required,
  tokenizer warning for non-GGUF models); the driver is 7.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: `tests/test_args_golden.c` (4,970 flag/value cases, digest of the whole `CliArgs`) and the other
  three args tests pass unchanged; 19 whole-binary invocations (version, help, unknown and misplaced flags,
  missing values, the contradiction, `--check-update`, non-GGUF model) give byte-identical output and exit
  codes old versus new. Five of seven mutations (version stop, check-update shortcut, calibrate
  contradiction, tokenizer warning, stop handling) fail the golden; the other two (group order, which no
  flag straddles, and the "Unknown argument" log for `-h`) are equivalent or covered only by the binary
  comparison. `make test` (gcc and clang).
- Affected: `src/cli/args.c`, `tools/complexity_baseline.txt`.

### 2026-12-02 — chat completion handler split into resolve and admit steps (finding 20.a)
- What: `http_handle_chat_completions` (complexity 22) now delegates to `chat_resolve_best_of` (request or
  server value, kept within 1..best_of_max), `chat_resolve_use_cache`, `chat_is_batched` (scheduler slot
  versus the whole engine) and `chat_admit` (how it runs, wait for units, take the engine for the
  exclusive path); the handler is 9, `chat_admit` 8.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: a live-server request matrix (plain, streamed, best_of 0/2/9/99, cache_prompt on/off, tree
  search, a bad value, malformed JSON, and three concurrent-request races for 200/429 admission) is
  byte-identical on the old and new binary on Qwen3-0.6B (sequential) and SmolLM2 with `--parallel 2`
  (batched), and with `--best-of 2 --prompt-cache off`. Mutations of the best_of cap, the cache flag, the
  tree-search and best-of batching conditions change the matrix; the unit count of a batched request
  does not (the race admits both requests either way). `make test` (gcc and clang).
- Affected: `src/api/http_chat.c`, `tools/complexity_baseline.txt`.

### 2026-12-01 — release picking split into array scan and per-release steps (finding 20.a)
- What: `update_pick_latest` (complexity 19) and `next_element` (20) are now `update_json_next_element`
  (new `src/update/update_json.c`: `string_step`, `bracket_step`, `element_end`) plus `consider_release`
  and `copy_release` in `update_check.c`, around a short driver.
- Why: finding 20.a; both functions left the complexity baseline. The scanner moved to its own file so
  `update_check.c` shrank (432 lines would have grown past its 415 baseline).
- Proof: new `tests/test_update_pick_golden.c` hashes the return code and every `UpdateInfo` field over
  120 generated release listings (tags of every shape, draft/prerelease flags, https/http/missing links,
  brackets, commas, quotes and escapes inside strings and nested values, odd spacing), each cut at 40
  points, the three channels and ten running versions, plus non-array and NULL inputs. The hash was
  recorded from the original code and holds on gcc and clang. Mutations of the tag comparison, link
  scheme test, pre-release filter, escape skipping and scope close are caught; the one survivor (an
  array-closing bracket at depth 0 continuing the scan) only changes an unused tail. `make test`.
- Affected: `src/update/update_check.c`, `src/update/update_json.c`, `include/update/update_json.h`,
  `CMakeLists.txt`, `tests/test_update_pick_golden.c`, `tools/complexity_baseline.txt`.

### 2026-11-30 — perplexity evaluation split into chunk planning and per-chunk scoring (finding 20.a)
- What: `perplexity_eval` (complexity 21, nesting 4) is now `plan_chunks` (chunk size capped at the context,
  chunk count from the stream and `--ppl-chunks`, the refusals), `score_chunk` (one chunk from position 0
  with BOS first, second half scored) and `args_present` around a short driver.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: a 37-run matrix of `--perplexity` (text lengths below and above one chunk, `--ppl-ctx` 3 to 100000,
  `--ppl-chunks` -1 to 2, `--ctx-size` cap, the tiny native model and SmolLM2, every chunk's running
  perplexity to four decimals) is byte-identical on the old and new binary; new `tests/e2e_perplexity.sh`
  keeps 13 of its checks (chunk and scored-token counts, the 4-token minimum, the refusals). Eight of eleven
  mutations of the new code fail the script or the matrix; the other three are equivalent or invisible on
  these inputs (`>` versus `>=` on the chunk limit, the per-chunk window reset, the non-finite guard).
  `make test` (gcc and clang).
- Affected: `src/eval/perplexity.c`, `tests/e2e_perplexity.sh`, `tests/e2e_selfcheck.sh` (over-width lines
  wrapped), `tools/complexity_baseline.txt`.

### 2026-11-29 — accuracy probe split into token, reference and verdict steps (finding 20.a)
- What: `selfcheck_run` (complexity 21) is now `probe_tokens` (BOS + passage, cut to the requested length
  and the context; skip reasons), `is_reference`, `score_pair` (as configured, then float activations and a
  BF16 head, with the process-wide numerics restored) and `fill_verdict` around a short driver.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: the probe needs a loaded model, so it is checked end to end. `tests/e2e_selfcheck.sh` runs
  `--self-check` on the tiny random model of `tests/make_tiny_native.py` (PASS, FAIL under a tiny tolerance,
  SKIPPED under 16 tokens, 15/16-token boundary, probe length and context clamping, lossy heads) and
  `POST /v1/selfcheck` twice on a server started with `--classifier int8`, which must answer identically
  and report int8 activations (the startup check and the first probe restore the numerics). A 19-run matrix
  of `--self-check` flag combinations on the tiny model, SmolLM2 and BitNet (PASS, FAIL and SKIPPED
  verdicts, perplexities to three decimals) is byte-identical on the old and new binary. Seven of nine
  mutations of the new code fail the script; the other two are not observable (a BOS id of 0 versus 1 on
  this model, the summed seconds). `make test` (gcc and clang).
- Affected: `src/eval/selfcheck.c`, `tests/e2e_selfcheck.sh`, `tools/complexity_baseline.txt`.

### 2026-11-28 — KV strategy selection split into tier, window and budget-cap steps (finding 20.a)
- What: `select_kv_strategy_ex` (complexity 21, nesting 4) is now `tier_for_ram` (early returns over the
  2 / 5 / 8 / 32 GiB thresholds), the `--ctx-size` override and `cap_to_budget`; the RAM-or-disk budget
  (`--kv-ram-fraction`, the 0.95 cap, `--kv-offload` free space) that `kv_strategy_budget_tokens` also
  computed is one `kv_budget_bytes`, so the two can no longer drift apart.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: `tests/test_kv_strategy_golden.c` hashes `select_kv_strategy_ex`, `kv_strategy_bytes_per_token` and
  `kv_strategy_budget_tokens` over free RAM at and one byte either side of every threshold (plus zero and
  negative), models with 0 to 61 layers, 0 to 16 KV heads, contexts from 100 to 163,840 and an attention
  head dimension override, and options with a requested context, RAM fraction (unset, small, above the cap,
  negative), KV type (including an unknown one) and an unknown offload directory (about 1.5 million
  results), recorded from the original on gcc and clang; all but one mutation fail it (the survivor needs
  a disk with exactly zero free bytes). `make test` (gcc and clang).
- Affected: `src/kv_cache/kv_strategy.c`, `tests/test_kv_strategy_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-11-27 — chat-template value filters split into length, default and items helpers (finding 20.a)
- What: `filter_value` (complexity 21) now dispatches to `filter_length`, `filter_default` and `filter_items`;
  the pass-through filters (`tojson`, `safe`, `e`, `escape`, unknown names) share the final return.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: `tests/test_template_filter_golden.c` renders 33 operands (undefined, none, booleans, ints, strings,
  arrays, namespaces, ranges, attributes) through 30 filter spellings (with and without arguments, chained,
  unknown) plus `items` iterated with and without tuple unpacking, 1,056 templates, hashed and recorded from
  the original on gcc and clang; seven of nine mutations fail it, the other two are equivalent (a redundant
  argument-count guard, `items` over an array). `make test` (gcc and clang).
- Affected: `src/tokenizer/chat_template_builtins.cpp`, `tests/test_template_filter_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-11-26 — update check's curl transport split into spawn, read and wait steps (finding 20.a)
- What: `curl_fetch` (complexity 21, 83 lines) is now `spawn_curl`, `read_capped` and `exited_ok` around a short
  `update_curl_fetch` driver, moved with them to `src/update/update_transport.c` so `update_check.c` shrinks
  from 512 to 415 lines (its size baseline is lowered, not raised). Same arguments, same 64 KiB first
  buffer, same 2 MiB limit (a body of exactly 2 MiB still counts as over the limit).
- Why: finding 20.a; the function left the complexity baseline.
- Proof: `tests/test_update_transport_golden.c` runs `update_check` against a stand-in `curl` first on PATH
  that echoes its arguments (timeout, size limit, user agent, URL, argument count, a checksum of the whole
  list) into the release page and prints bodies from 400 bytes to 2 MiB + 1 around the buffer
  boundaries, or exits non-zero, kills itself, prints nothing, or is missing; hashed results recorded from
  the original on gcc and clang. Six of nine mutations fail it; the other three are equivalent (initial
  buffer size, EINTR retry, an unreachable clamp). `make test` (gcc and clang).
- Affected: `src/update/update_check.c`, `src/update/update_transport.c`, `include/update/update_transport.h`,
  `CMakeLists.txt`, `tests/test_update_transport_golden.c`, `tools/*_baseline.txt`.

### 2026-11-25 — vector database v1 upgrade split into backup, write and sync steps (finding 20.a)
- What: `upgrade_v1_to_v2` (complexity 22, 72 lines) is now `backup_v1_file`, `open_new_locked`,
  `write_v2_records` and `sync_parent_dir` around a short driver; the order (backup first, never overwrite
  an existing backup, write the new file, fsync, rename, fsync the directory, swap the handle) is unchanged.
- Why: finding 20.a; the function left the complexity baseline.
- Proof: `tests/test_vector_db_upgrade_golden.c` runs 400 first-store upgrades (zero to six old entries,
  zero to three backups already on disk, a stale `.new` file, a directory squatting on the `.new` name) and
  hashes the result codes, database state, the bytes of the database and of every backup, and the reopened
  entries, recorded from the original on gcc and clang; four of eight mutations fail it, the other four are
  not observable (lock failure on a new file, out-of-memory, a redundant unlink, fsync durability).
  `make test` (gcc and clang).
- Affected: `src/rag/vector_db.c`, `tests/test_vector_db_upgrade_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-11-24 — dense GGUF loader split into per-tensor-group helpers (finding 20.a)
- What: `load_dense_embedding` (complexity 23), `load_dense_layer` (22) and `load_dense_output` (17) are
  now short drivers over helpers: the embedding table moved to `src/runtime/gguf_load_embedding.c`
  (F32/F16/quantised/BF16 adoption), and `gguf_loader.c` has per-layer norm, projection, bias and
  sub-norm helpers plus classifier-head helpers (weight-tied fallback, raw keep, BF16 zero-copy).
- Why: finding 20.a; three functions left the complexity baseline and `gguf_loader.c` is 345 lines.
- Proof: `tests/test_gguf_dense_golden.c` and `tests/test_gguf_load_embedding_golden.c` hash the loaded
  weights (embedding, layers, head, norms) for every tensor type and edge case, recorded from the
  original loader; they pass on gcc and clang under ASan/UBSan and the embedding golden caught 11
  mutations. `make test` (gcc and clang) is green. Duplication baseline lowered to 5.60%.
- Affected: `src/runtime/gguf_loader.c`, `src/runtime/gguf_load_embedding.c`,
  `include/runtime/gguf_load_util.h`, `CMakeLists.txt`, the two golden tests, `tools/*_baseline.txt`.

### 2026-11-23 — prompt snapshot store save split into steps, with a state golden (finding 20.a)
- What: `prompt_store_save` (complexity 22, 47 lines) is now `save_admissible`, `supersede_or_dedupe`,
  `ensure_capacity` and `build_entry` around a short driver; the order (drop superseded entries, evict to
  fit, grow the table, copy, stamp) is unchanged.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: the existing `test_prompt_store` (20 assertions) missed five of seven boundary mutations
  (`>=` vs `>` on the dedupe, the minimum length, the context cap, the budget, the table growth and the
  last-use stamp), so the new `tests/test_prompt_store_golden.c` runs 40 stores of 600 random save and
  restore operations (overlapping token prefixes, tight budgets, minimum lengths, shortened contexts;
  16,249 stores, 10,464 evictions, 2,700 restore hits) and hashes the whole store state after every
  operation (count, capacity, bytes in use, clock, each entry's tokens, K/V rows, bytes and stamp), recorded
  from the original on gcc and clang; all eight mutations fail it. Five requests with shared and unrelated
  prefixes against a server with the prompt cache on report identical text and cached-token counts on the old
  and new binary. `make test` (gcc and clang).
- Affected: `src/runtime/prompt_store.c`, `tests/test_prompt_store_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-11-22 — configuration file writer split into group, entry and value helpers (finding 20.a)
- What: `pz_config_format` (complexity 23, 39 lines, nesting 4) now uses `append_group_header`,
  `append_entry`, `append_value` and `append_list_value`; the allocation-failure path still frees the buffer
  and returns NULL from every step.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: its output is hashed by three existing tests that were recorded before the change -
  `test_pz_config_parse_golden` (60,000 generated config texts dumped through the formatter),
  `test_config_wizard_golden` and `test_pz_config`; they pass on gcc and clang, and mutations of the list
  separator, the ` = ` spacing, the string quoting, the group header and the group-change test each fail at
  least one of them. `pz config list` and the file `pz config set` writes are byte-identical to the old
  binary for three settings. `make test` (gcc and clang).
- Affected: `src/config/pz_config.c`, `tools/complexity_baseline.txt`.

### 2026-11-22 — Llama-3 pre-tokenizer split into one function per rule (finding 20.a)
- What: `split_llama3` (complexity 26, 61 lines, nesting 4) is now the contraction check plus `l3_word`,
  `l3_digits`, `l3_symbols` and `l3_space`, each returning the position after the piece it emitted (0 when
  its rule does not apply), tried in the original order.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: the existing `tests/test_pretokenize_golden.c` (all eight pre-tokenizer types over 60,000 texts
  each, hash recorded from the original) passes unchanged on gcc and clang. Mutations of the digit group
  size, the newline lead, the whitespace rules and the symbol/space branches fail it; two survive because
  they are equivalent (the loop condition right after them repeats the same test). Accented, CJK and
  punctuation-heavy prompts give identical output to the old binary on SmolLM2, Qwen3-0.6B and
  DeepSeek-V2-Lite. `make test` (gcc and clang).
- Affected: `src/tokenizer/pretokenize.c`, `tools/complexity_baseline.txt`.

### 2026-11-22 — batch scheduler step split into gather, forward and deliver (finding 20.a)
- What: `step` (complexity 24, 58 lines, nesting 4) in the parallel-slot scheduler is now `gather_rows` (with
  `pick_oldest`), `forward_rows` and `deliver_rows` (with `row_logits` and `consume_row`). Decode rows are
  still taken first, prefill chunks fill what is left oldest request first, a lone row still uses the
  single-sequence forward, and a forward error still finishes every contributing request as failed.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: concurrency-sensitive, so by the existing checks rather than a new oracle: `test_batch_scheduler`
  (13 tests) passes under ASan/UBSan on gcc and clang; on the final code `tests/e2e_parallel.sh` (concurrent
  requests against the sequential server) passes 7 of 7, `make test-tsan CC=gcc` reports no warnings and the
  full suites pass on gcc and clang.
- Affected: `src/api/batch_scheduler.c`, `tools/complexity_baseline.txt`.

### 2026-11-22 — token decoding split into byte-piece and marker steps (finding 20.a)
- What: `tokenizer_decode` (complexity 23, 30 lines, nesting 5) now uses `is_byte_piece`, `byte_piece_value`
  (with `hex_digit_value`) and `strip_space_after_bos`. A non-hex character in a `<0xHH>` piece still shifts
  the value and adds nothing, as before.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: new `tests/test_tokenizer_decode_golden.c` decodes every (previous, token) pair, including
  out-of-range ids, over a vocabulary of 44 pieces (raw byte tokens with upper and lower case hex digits,
  non-hex digits, too short and wrong closing; the G-dot marker, a literal space, multi-byte UTF-8; empty and
  NULL pieces) under seven BOS ids, and pins one hash recorded from the original on gcc and clang; mutations
  of each hex range, the piece shape, the marker bytes and the BOS test fail it (a first version missed
  lowercase `f`, which is why `<0xff>`, `<0xcf>`, `<0xfa>`, `<0xEF>` were added and the hash re-recorded).
  Accented, CJK and emoji prompts give identical output to the old binary on SmolLM2, BitNet, Qwen3-0.6B and
  DeepSeek-V2-Lite. `make test` (gcc and clang).
- Affected: `src/tokenizer/tokenizer_decode.c`, `tests/test_tokenizer_decode_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-11-22 — native ternary loader split into steps, with its first test (finding 20.a)
- What: `load_native` (complexity 31, 130 lines) is now a driver over `native_read_headers`,
  `native_map_weights`, `native_report_model_bytes` and `native_alloc_state` (with
  `native_alloc_extra_state`, a table of the MLA / Qwen3.5 / Qwen3-MoE state allocators). The cleanup after
  each failure is two helpers, `drop_weights` and `drop_state`, which keep what each site released (the
  MoE tables are freed unconditionally after a failed mapping and only for MoE models elsewhere).
- Why: finding 20.a. It was marked as untestable for lack of a native model; the format is simple, so
  `tests/make_tiny_native.py` now writes a tiny random native model and a legacy tokenizer from the layout
  `weights_map` reads (deterministic, nonsense output by design).
- Proof: nine scenarios print identical text on the old and new binary - a normal load and generation, one
  with INT8 classifier + int8 KV + two threads, one with `--ctx-size` and float activations, truncated
  weights, bad magic, a file shorter than the header, a MoE-flagged file that is too small, one with no
  valid MoE header, and a missing file (the one-time self-check message is cached after the first run, so
  that case was compared with the cache cleared). New `tests/e2e_native_load.sh` keeps ten of these checks
  in the repo (the native format had no test). `make test` (gcc and clang).
- Affected: `src/cli/session_model.c`, `tests/make_tiny_native.py`, `tests/e2e_native_load.sh`,
  `tools/complexity_baseline.txt`.

### 2026-11-22 — calibration run split into phases, files and testable decisions (finding 20.a)
- What: `tn_calibrate` (complexity 57, 234 lines) is now a driver over `fingerprint`, `simd_phase` (with
  `drop_duplicates_of_auto`, `run_simd_rounds`, `report_simd`), `thread_phase` (with `sweep_one`) and
  `print_result`, in the new `src/runtime/calib_run.c`. The timed benchmark moved to `calib_bench.c` and the
  rest of `calibration.c` (cache I/O, report, accessors) shrank from 798 to 299 lines, so it leaves the
  file-size baseline. The tier detection that needs the dispatch flag stays in `calibration.c`
  (`calib_mark_available`). Two decisions became public pure functions, `tn_calib_prefer_physical` and
  `tn_calib_classifier_estimates`.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: `tests/test_calibration_pick.c` checks both pure rules against copies of the old inline code over
  200,000 generated cases each (the physical-core preference exercises both outcomes; mutations of the
  margin, the slowest-rep rule, the L3 credit and the MiB conversion fail it; two equal-float tie
  mutations cannot be hit by real data). The measurements cannot be pinned, so a full `--calibrate` run on
  the old and new binary was compared: the same 26 lines of output (candidates, phases, per-count lines,
  result box) apart from number widths and one thread count chosen from run-to-run noise; each binary
  loads the other's `calibration.bin` without recalibrating. `make test` (gcc and clang).
- Affected: `src/runtime/calibration.c`, `src/runtime/calib_bench.c`, `src/runtime/calib_run.c`,
  `include/runtime/calib_internal.h`, `include/runtime/calibration.h`, `CMakeLists.txt`,
  `tests/test_calibration_pick.c`, both baselines.

### 2026-11-22 — agent loop split into sampling, tag handlers and a step function (finding 20.a)
- What: `run_agent_loop` (complexity 38, 115 lines, nesting 9) is now a driver over `build_prompt_tokens`,
  `agent_step` (state in an `AgentRun` struct), the new public `agent_sample_next` (greedy / temperature /
  nucleus / full-distribution choice) and `emit_piece` + `handle_tag` with one function per tag
  (`handle_exec_tag`, the memory handlers; `<think>` stays hidden, other tags print as before).
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: `tests/test_agent_sampling.c` checks `agent_sample_next` against a copy of the old statements over
  300,000 generated cases (tokens, every rescaled logit and the generator state, bit for bit; mutations of the
  greedy cut, the top-p bound and the temperature fail it; two float-equality corner cases cannot be reached
  by random inputs). The tag paths were driven with a real model: priming prompts that make SmolLM2 emit
  tags, in four scripted REPL sessions whose text matches the old binary exactly - `<exec>` approved
  (auto-approval env) and run (`echo`, `uname`) with the output injected, `<exec>` denied and approved at the
  prompt, `<save_memory>` and `<search_memory>` with a database and with RAG disabled, `<think>`, `<result>`,
  and `/agent` with no prompt. `make test` (gcc and clang).
- Affected: `src/agent/agent_loop.c`, `include/agent/agent_loop.h`, `tests/test_agent_sampling.c`,
  `tools/complexity_baseline.txt`.

### 2026-11-22 — interactive REPL split into command table and steps (finding 20.a)
- What: `run_repl` (complexity 37, 129 lines, nesting 5) is now a loop over `read_repl_line`, `run_command`
  and `generate_reply`. The commands are a table of exact and prefix entries (`/help`, `/context`, `/think`,
  `/json`, `/memory list|search|save`, `/agent`) with one handler each, sharing a `ReplCtx` struct.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: four scripted stdin sessions on SmolLM2 print identical text to the old binary: every command with
  no memory database (help, context, both toggles twice, memory list/search/save, `/agent` with no prompt,
  a prompt, `/quit`); a session with `--memory-db` and `--verbose` (save, duplicate save, second save, list,
  search with and without hits, a prompt that gets memories injected, `/exit`); toggles before prompts; and
  look-alike inputs (`/memory`, `/memory searchx`, `/agentx`, unknown commands) that must go to the model.
  `make test` (gcc and clang).
- Affected: `src/cli/repl.c`, `tools/complexity_baseline.txt`.

### 2026-11-22 — vision pipeline split into stages (finding 20.a)
- What: `vision_pipeline_run` (complexity 28, 132 lines, nesting 10) is now a driver over `run_stages`
  (`load_vision_weights`, `stage_load_image`, `stage_extract_patches`, `stage_encode`, `stage_project`), then
  `prefill_chat_prefix` and the KV injection. One `VisionBuffers` struct owns the four buffers and is freed in
  one place. The order of every allocation, message and warning is unchanged (including the projector-size
  warning printed before the allocation check, and the silent failure when the projection scratch buffer
  cannot be allocated).
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: with the SmolVLM-256M vision/projector files and SmolLM2-135M, seven CLI scenarios print identical
  text to the old binary: image with a prompt (ChatML prefix path), the same with `--raw-prompt`, image
  without a prompt (REPL), no vision files, a missing vision file, a missing projector file and a missing
  image. `tests/e2e_vision_long_prompt.sh` (API path: a 15,000-character message with an image, two
  concurrent image requests) passes. `make test` (gcc and clang).
- Affected: `src/multimodal/vision_pipeline.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — fused MoE job building split into routed and shared parts (finding 20.a)
- What: `moe_fused_try` (complexity 24, 64 lines, nesting 4) now builds its job list through
  `fused_add_routed` (with `fused_expert_types`) and `fused_add_shared`; the dispatch, hit tracking and the
  two "done" flags are unchanged.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: hot path, so by real models: DeepSeek-V2-Lite (routed + shared experts) and Qwen3-30B-A3B (routed
  only) give identical output to the old binary at temperature 0, and DeepSeek-V2-Lite runs at 1.72-1.78
  tok/s against 1.69-1.83 for the old binary (noise). `make test` (gcc and clang).
- Affected: `src/transformer/moe_ffn.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — DRAM bandwidth probe split and its buffer sizing made testable (finding 20.a)
- What: `probe_dram_bandwidth` (complexity 26, 56 lines) is now core count, `tn_hw_bw_buffer_bytes` (the pure
  buffer-sizing rule, in `hw_projection.c`) and `tn_hw_probe_bandwidth` (the thread work, moved with its helpers
  `bw_alloc_buffers`, `bw_run_threads`, `bw_best_of_passes` and the read loops into the new
  `src/runtime/bw_probe.c`). `hardware_profile.c` falls from 584 to 417 lines and leaves the size baseline.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: the sizing rule is checked against a verbatim copy of the old code in `tests/test_hw_projection.c`
  over 400,000 (L3, free RAM, threads) tuples including the 512 MB / 2 GB clamps and the page limit. The
  measurement itself is hardware-dependent, so it was compared by running: `PZ_BW_REPROBE=1` reports 45-48
  GB/s on both the old and new binary (run-to-run noise). `make test` (gcc and clang).
- Affected: `src/runtime/hardware_profile.c`, `src/runtime/bw_probe.c`, `src/runtime/hw_projection.c`,
  `include/runtime/hardware_profile.h`, `CMakeLists.txt`, `tests/test_hw_projection.c`, both baselines.

### 2026-11-21 — agent commands no longer leave a zombie when output fills the buffer
- What: `collect_output` now calls `stop_and_reap` on a full buffer (kill, then `waitpid`); the reported
  exit code for a truncated run is unchanged.
- Why: bug found during the 20.a refactor of `execute_command` (see mistakes.md): every truncated run leaked
  a process-table entry.
- Proof: new `tests/test_cmd_exec_buffer.c` (fails on the old code with the zombie, passes with the fix;
  also pins ordinary, failing and truncated runs); the four existing runner test files and the full suite
  pass on gcc and clang.
- Affected: `src/agent/cmd_exec.c`, `tests/test_cmd_exec_buffer.c`, `CHANGELOG.md`, `docs/ai/mistakes.md`.

### 2026-11-21 — agent command runner split into child and parent steps (finding 20.a)
- What: `execute_command` (complexity 25, 85 lines, nesting 4) is now a driver over `run_child` (with
  `set_child_rlimits`; still allocation-free between fork and exec) and `collect_output` (with `read_chunk`),
  finished by `finish_result`. The limits (CPU time + 2 s or 30 s, 256 MiB address space, 100 ms polling)
  moved verbatim.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: the four existing test files for the runner (`test_cmd_exec`, `_adversarial`, `_gaps`, `_rlimits`:
  115 tests, including the adversarial corpus) pass under ASan on gcc and clang. Mutating the timeout and the
  EOF reaping fails them; mutating the rlimit constants, the buffer-full handling and the policy gate in
  `execute_command` did not at the time of this refactor (existing gaps, covered by the follow-up that adds
  a buffer-full test; the constants were checked by diff).
- Affected: `src/agent/cmd_exec.c`, `tools/complexity_baseline.txt`; also rewraps a test header comment.

### 2026-11-21 — legacy `.bin` tokenizer loader split into steps (finding 20.a)
- What: `tokenizer_load` (complexity 24, 99 lines) is now a short driver over `read_bin_vocab` (with
  `read_bin_header`, `alloc_bin_arrays` and `read_bin_token`) and `derive_special_ids` (with
  `first_known_id`). The twelve copies of "close the file, free the tokenizer, return" became one error
  path.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: new `tests/test_tokenizer_load_golden.c` writes 6,000 generated `.bin` files (vocabularies of 1-40
  tokens with and without the BOS/EOS names the loader looks for; token lengths at, over and under the
  declared maximum; zero, negative and over-limit sizes; a declared maximum of exactly 4,096; files cut
  short at any byte; 3,368 load) and pins one hash of the result and, for loaded ones, every field of the
  tokenizer, with leak checking on (a missing free fails); recorded from the old loader with the library
  rebuilt by gcc and by clang. Ten mutations (the size limits, the length bound, candidate order, the free
  on a failed token, the id test, the sorted index) fail it; the other three need an allocation failure or
  are equivalent. `make test` (gcc and clang); a model run with and without a missing `--tokenizer` file
  prints the same text as the old binary.
- Affected: `src/tokenizer/tokenizer_load.c`, `tests/test_tokenizer_load_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-11-21 — chat message-array parser split into steps (finding 20.a)
- What: `json_parse_messages` (complexity 25, 55 lines, nesting 7) is now a loop over `begin_message`,
  `parse_message_members` (with `parse_message_member` and `parse_content_value`) and
  `skip_message_separator`.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: new `tests/test_json_messages_golden.c` parses 60,000 generated message arrays (one to seventy
  messages; plain, escaped and over-long roles; string, null, parts-array, repeated and missing content;
  unknown keys with nested values; whitespace; truncation, dropped brackets, doubled commas; 38,800 parse
  cleanly, 1,781 reach the 64-message cap) from exact-size heap blocks under ASan with leak checking, and
  pins one hash of the result, the cursor, the count and every message, recorded from the old parser with
  the library rebuilt by gcc and by clang; five of six mutations fail it (the sixth is equivalent, since the
  next call skips whitespace itself). `make test` (gcc and clang). Ten message-array requests (system +
  user, parts arrays, null content with tool calls, repeated and missing keys, spaced JSON, truncated
  bodies, an over-long role, an empty list) get identical responses from the old binary over the live API.
- Affected: `src/api/json_parse.c`, `tests/test_json_messages_golden.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — GGUF model configuration split per concern and per architecture (finding 20.a)
- What: `config_from_gguf` (complexity 26, 94 lines, nesting 4) is now a driver over `read_core_dims`,
  `read_heads_and_vocab`, `read_rope_theta`, `apply_arch_defaults`, `read_rms_eps` and `read_yarn`, and
  `moe_config_from_gguf` (complexity 23, 87 lines) dispatches through a table to one function per
  architecture (`moe_config_mamba`, `_qwen35`, `_qwen3`, `_qwen3moe`, `_deepseek2`). Key names are built by
  one `arch_key` helper instead of a macro and eight local buffers.
- Why: finding 20.a; both functions left the complexity baseline entirely.
- Proof: new `tests/test_gguf_config_golden.c` builds 60,000 GGUF headers in memory (llama, bitnet, mamba,
  qwen3, qwen35, qwen3moe, deepseek2 and unknown architectures; each key present or absent with a right
  or wrong type and zero, small, typical or huge values; YaRN keys; an embedding tensor of 1-3
  dimensions; 24,987 dense configs accepted) and pins one hash of both result codes and every byte of
  both configs, recorded from the old functions under gcc and clang; thirteen mutations (defaults,
  clamps, fall-backs, per-architecture flags and the dispatch) each fail it. `make test` (gcc and clang);
  start-up and generation identical to the old binary on every architecture with a model available.
- Lesson: a direct `make build/tests/X CC=clang` reuses whatever library objects exist (here gcc's), so it
  does not test clang. Use `make test CC=clang` or rebuild the object with the compiler's flags. The real
  clang build showed the YaRN attention factor (a `logf` and divide) differs from gcc's in the last bit, so
  the test pins it rounded to four places.
- Affected: `src/runtime/gguf_config.c`, `tests/test_gguf_config_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-11-21 — generic run-state allocator split into steps (finding 20.a)
- What: `run_state_alloc_ex` (complexity 26, 96 lines, nesting 4) is now a short driver over `alloc_scratch`,
  `alloc_scores_and_logits`, `alloc_generic_kv` (with `resolve_kv_type` and `alloc_f32_kv`; the quantized
  case still goes through `alloc_quantized_kv`) and `alloc_rope_table`. Every failure path still frees
  what was allocated, exactly once.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: new `tests/test_run_state_alloc_golden.c` allocates 4,000 generated shapes and KV options (3,150
  succeed: 1,214 with F32 KV, 1,393 quantized incl. the int4-to-int8 fallback, 268 offloaded to a temporary
  directory; the rest are dim 0, empty or negative contexts and a missing offload directory) and pins one
  hash of the result code, every field set, which buffers exist and the RoPE table, with the last element
  of every buffer written under ASan (and leak checking on, so a missing free fails); recorded from the old
  allocator on gcc and clang. Six of seven mutations fail it; the seventh (dropping the check after the F32
  `calloc`) only matters when `calloc` itself fails, which no test can provoke. A context past the
  free-RAM ceiling is not in the test because that limit depends on the machine. `make test` (gcc and
  clang); SmolLM2, BitNet and DeepSeek-V2-Lite output identical with F32, int8 and int4 KV.
- Affected: `src/runtime/run_state.c`, `tests/test_run_state_alloc_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-11-21 — hardware tuning at start-up split into steps (finding 20.a)
- What: `session_tune_hardware` (complexity 27, 78 lines) is now a driver over `apply_simd_override`,
  `obtain_calibration` (with `calibrate_first_run`), `apply_calibrated_simd`, `select_classifier` (with
  `fast_classifier`) and `pick_threads`.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: it only sets environment variables, loads or runs calibration and prints, so the check is the
  printed text: on SmolLM2 with a calibrated home the start-up output is identical to the old binary for the
  default run, `--simd` scalar / avx2 / an unknown value, `--classifier` 0-3, `--act-quant` 1 and 2,
  `--threads`, `--no-calibrate` (alone and with `--classifier 3`) and a combination; a first run on a fresh
  home prints the same calibration, classifier and thread lines (only the measured bandwidth differs).
  `make test` (gcc and clang).
- Affected: `src/cli/session_startup.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — draft / LoRA / colour / update flags moved to a table plus handlers (finding 20.a)
- What: `args_parse_extras` (complexity 28, 56 lines, nesting 11) is now an `ArgFlagSpec` table for the six
  flags that need no custom check (`--draft-model`, `--lora`, `--spec-length`, `--update-interval`,
  `--check-update`, `--no-update-check`) plus four small handlers (`set_color`, `set_update_repo`,
  `set_update_api`, `set_update_channel`) in a name table. The handlers keep the old order: the repository,
  API and channel values are stored before they are checked, so a rejected value is still visible in the
  struct.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: the existing `tests/test_args_golden.c` table (4,970 cases, recorded from the old parser) still
  passes; its sample values do not reach the exact range limits or every colour mode, so the new
  `tests/test_args_extras_golden.c` pins one hash over every one of the ten flags x 31 values (empty, 0, 1,
  -1, 24, 8760, 8761, overflow, words, the colour modes in two cases, channels, repositories, URLs, another
  flag) alone, missing its value and followed by a second flag, covering the result code and every field
  set, recorded from the old parser on gcc and clang; seven mutations (interval limit, a colour mode, the
  spec-length range, store-before-check for the repository and API, the cursor advance, the channel check)
  each fail it. `make test` (gcc and clang); error text for seven invalid values is byte-identical to the
  old binary.
- Affected: `src/cli/args_flags_extras.c`, `tests/test_args_extras_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-11-21 — setting-value validation split by concern (finding 20.a)
- What: `pz_config_validate` (complexity 27, 46 lines) is now a short driver over `validate_text` (length and
  newline rules), `validate_number` (with `number_parsed`), `validate_bool` and `validate_choice`. They live
  in the new `src/config/pz_config_validate.c`, which takes `pz_config.c` from 503 to 440 lines (back under
  the 500-line limit) and removes its one long boolean condition from the baseline.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: new `tests/test_config_validate_golden.c` validates every one of the 56 schema keys against each key's
  bounds and values just outside them, malformed and overflowing numbers, booleans, every choice and near
  misses, newlines and values at the length limit, with error text captured in 0-, 8-, 64- and 400-byte
  buffers, and pins one hash recorded from the old validator on gcc and clang; eleven mutations (choice
  length, range edges, length limit, newline rule, overflow, finite check, trailing text, choice check, error
  text) each fail it. `make test` (gcc and clang); `pz config list` and `pz config set` (valid and invalid
  values) print byte-identical text to the old binary.
- Affected: `src/config/pz_config.c`, `src/config/pz_config_validate.c`, `CMakeLists.txt`,
  `tests/test_config_validate_golden.c`, `tools/complexity_baseline.txt`, `tools/bool_chains_baseline.txt`
  (lower counts only).

### 2026-11-21 — thinking-tag filter split into one function per state (finding 20.a)
- What: `thought_filter_process` (complexity 27, 80 lines, nesting 6) is now a loop over `step_char`, which
  dispatches to `step_passthrough`, `step_open_tag`, `step_thinking`, `step_close_tag` and `emit_char`,
  with `begin_tag`, `buffer_tag_char`, `tag_mismatch` and `flush_tag_buffer` as shared helpers.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: new `tests/test_thought_filter_golden.c` feeds 100,000 generated token streams (whole, partial,
  broken and split tags, text, newlines, empty tokens) through output buffers of 1..24 bytes and pins one
  hash of the return value, the output and the whole filter state after every call, recorded from the old
  filter on gcc and clang; five mutations (flush bound, thinking count, close-tag length, output bound,
  state after the close tag) each fail it, and two survive because they are unreachable (a tag buffer
  never holds more than eight matching characters). `make test` (gcc and clang) incl. the existing fuzz
  test. Only unit tests call this function today (`generate_with_reasoning` is not wired into `pz`).
- Affected: `src/reasoning/thought_filter.c`, `tests/test_thought_filter_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-11-21 — chat-template `is` tests split into small functions (finding 20.a)
- What: `eval_isdef` (complexity 24, 27 lines, nesting 8) is now `is_test_result` over `test_defined` and a
  table of seven value tests (`vt_none`, `vt_string`, `vt_number`, `vt_iterable`, `vt_mapping`, `vt_odd`,
  `vt_even`); the operand is still evaluated only for a test that uses it.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: new `tests/test_template_istest_golden.c` renders every `is` / `is not` test (and names that are
  not tests) over 38 operands of every value kind, including a name set to an undefined value (the case
  where asking the scope and evaluating differ); 532 of 1,064 results are true; one hash recorded from the
  old evaluator on gcc and clang. Mutations of odd, iterable, the None spelling, the scope lookup and the
  negation each fail it. A Float mutant survives because no template can produce a float (the engine has
  no float literal or filter). `make test` (gcc and clang); four real models identical.
- Affected: `src/tokenizer/chat_template_eval.cpp`, `tests/test_template_istest_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-11-21 — .bin MoE header reader split into steps (finding 20.a)
- What: `moe_config_read` (complexity 28, 54 lines) is now a short driver over `moe_bin_header_read` (into a
  plain struct), three validity checks (`moe_bin_experts_valid`, `moe_bin_shared_valid`,
  `moe_bin_mla_valid`) and `moe_bin_header_apply`.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: new `tests/test_moe_config_read_golden.c` reads 400,000 generated headers (48-byte, legacy 32-byte
  and every size 0..60, offsets 0..4, fields at and around every limit; 137,015 accepted, 17,786 with MLA)
  from exact-size heap blocks under ASan and pins one hash of the return code, the offset and every byte of
  the config, recorded from the old reader on gcc and clang; six mutations (expert limit, shared check, MLA
  check, MLA zeroing, offset advance, dense check) each fail it. `make test` (gcc and clang). Only the
  legacy `.bin` loader calls this function; GGUF models read their MoE settings elsewhere and are
  unchanged (DeepSeek-V2-Lite and SmolLM2 output identical).
- Affected: `src/core/moe_config.c`, `tests/test_moe_config_read_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-11-21 — chat-template statement executor split per statement (finding 20.a)
- What: `jinja_exec` (complexity 28, 97 lines, nesting 5) is now a dispatch over `exec_for` (with
  `bind_loop_vars` and `make_loop_object`), `exec_if_chain`, `exec_set` (with `set_attribute_path`) and the
  three one-line cases.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: new `tests/test_template_exec_golden.c` renders 40,000 generated nested templates (for over the
  messages / a range / a split string / `|items` pairs with single and tuple targets and every `loop.*`
  field, if / elif / else chains, plain / namespace / nested / missing-base set, macros; 28,348 outputs
  with text) and pins one hash recorded from the old executor on gcc and clang; six mutations (if-chain
  `done` handling, pair size, nested attribute path, `previtem`, tuple target) each fail it. `make test`
  (gcc and clang); startup and generation identical to the old binary on five real models.
- Lesson recorded while writing it: a generator must not draw two random numbers inside one call's
  argument list (evaluation order differs between gcc and clang); the first recording did exactly that
  and clang caught it.
- Affected: `src/tokenizer/chat_template_exec.cpp`, `tests/test_template_exec_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-11-21 — pre-tokenizer character-class matching split per pattern (finding 20.a)
- What: `cls_match` (complexity 34, 54 lines) is now a table lookup over eleven small matchers, one per
  pattern (`cls_number_run`, `cls_punct_run`, `cls_cjk`, ...). The pattern code moved to
  `src/tokenizer/pretok_classes.c` with the shared types in `include/tokenizer/pretok_internal.h`, so
  `pretokenize.c` shrinks from 593 to 430 lines and leaves the file-size baseline.
- Why: finding 20.a; the function left the complexity baseline entirely (`ds_letter` keeps its entry, now
  under its new file name, same numbers).
- Proof: new `tests/test_pretokenize_golden.c` runs all eight pre-tokenizer types over 60,000 generated
  texts each (every class pattern, malformed UTF-8, exact-size heap buffers under ASan) and pins one hash
  recorded from the old code; mutations of the symbol set, the digit count, the trailing-space rule and
  the pattern table each fail it. `make test` (gcc and clang); startup and generation identical to the old
  binary on four real models. Speed on 3 MB of mixed text: default -6%, deepseek-llm -12%, deepseek-coder
  +7% (about 4 ms), i.e. a wash.
- Affected: `src/tokenizer/pretokenize.c`, `src/tokenizer/pretok_classes.c`,
  `include/tokenizer/pretok_internal.h`, `CMakeLists.txt`, `tests/test_pretokenize_golden.c`, both
  baselines.

### 2026-11-21 — chat-template expression parser split into small functions (finding 20.a)
- What: `parse_primary` (complexity 32, 95 lines, nesting 6) is now a short driver over `parse_atom`
  (`parse_ident_primary`, `parse_bool_literal`), `parse_postfix` and the three postfix parsers
  `parse_subscript` (index and slice), `parse_attribute` and `parse_call`.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: new `tests/test_template_parse_golden.c` renders 30,000 generated expressions (every literal
  form, parenthesised expressions, chains of index / slice with each part optional / attribute / `.0` /
  call with keyword arguments, some cut short or with a closing token dropped; 27,037 render, 24,246 with
  text) and pins one hash recorded from the old parser; mutations of the index bracket, `.0`, and `True`
  each fail it. `make test` (gcc and clang); startup and generation identical to the old binary on five
  real models.
- Affected: `src/tokenizer/chat_template_parse_expr.cpp`, `tests/test_template_parse_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-11-21 — chat-template operators split into small functions (finding 20.a)
- What: `binop_apply` (complexity 34, 50 lines) now dispatches to `arith_apply` (+ `int_arith`),
  `compare_apply` (+ `order_apply`) and `contains` / `not_contained`.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: new `tests/test_template_binop_golden.c` renders `{{ (A) OP (B) }}` for all 14 operators over
  all 20x20 operand pairs (ints, zero, negatives, strings, none, booleans, undefined, objects, arrays,
  ranges) and pins one hash recorded from the old function; mutations of `%`, `/`, `not in` and `<=` each
  fail it. `make test` (gcc and clang); startup and generation identical to the old binary on SmolLM2,
  BitNet, DeepSeek-V2-Lite and Qwen3-0.6B.
- Affected: `src/tokenizer/chat_template_eval.cpp`, `tests/test_template_binop_golden.c`,
  `tools/complexity_baseline.txt`.

### 2026-11-21 — tokenizer and chat-template set-up split into steps (finding 20.a)
- What: `session_setup_tokenizer` (complexity 29, 84 lines, nesting 6) is now a short driver over
  `session_rope_layout`, `load_external_tokenizer` (with `patch_template_from_gguf`,
  `patch_special_ids_from_gguf`, `eos_list_add`), `load_gguf_tokenizer`, `apply_template_file` and
  `apply_builtin_template_fix`.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: `make test` (gcc and clang); on SmolLM2, BitNet, DeepSeek-V2-Lite and Qwen3-0.6B the output
  (startup text and generation) is identical to the pre-change binary for the default run, a valid
  and a missing `--chat-template-file`, a missing and a GGUF `--tokenizer`, and `--rope-layout`.
- Affected: `src/cli/session_tokenizer.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — best-of-N generation split into steps (finding 20.a)
- What: `generate_best_of` (complexity 29, 57 lines) is now a short driver over `best_of_run`,
  `best_of_candidate`, `best_of_beats`/`best_of_take` (winner choice), `best_of_deliver` and small
  argument/seed helpers; the shared state travels in two small structs.
- Why: finding 20.a; the function left the complexity baseline entirely.
- Proof: `make test` (gcc and clang); `--best-of 1/3/4/8` runs with fixed seeds on SmolLM2 give text
  identical to the pre-change binary, and a `best_of: 3` API request returns the same reply and usage.
- Affected: `src/reasoning/best_of.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — parallel-slot scheduler set-up split into steps (finding 20.a)
- What: `batch_scheduler_create` (complexity 29, 79 lines) is now a short driver over `alloc_buffers`,
  `init_slots` (with `init_owned_slot`), `start_thread` and `release_buffers`; the failure cleanup that was
  written inline is the one `release_buffers`.
- Why: finding 20.a; the baseline entry for this function fell from 29 / 79 to 14 / 27.
- Proof: `make test` (gcc and clang, incl. `test_batch_scheduler`); `tests/e2e_parallel.sh` on SmolLM2 with the
  Mamba fallback model passes 7 of 7 (4 concurrent requests, text identical to the sequential server, best_of
  between batched jobs, cancel, config and metrics, unsupported-model fallback); under a memory cap the
  failure path logs "could not set up 6 slots" and the server falls back to sequential and stays healthy.
- Areas: `src/api/batch_scheduler.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — parallel-slot scheduler set-up split into steps (finding 20.a)
- What: `batch_scheduler_create` (complexity 29, 79 lines) is now a short driver over `batch_scheduler_setup` and
  `batch_scheduler_release` in the new `src/api/batch_slots.c` (buffer allocation, per-slot run state and prefix
  cache, scheduler thread start, and the one cleanup path that `create`'s failure branch and `destroy` both use).
  The scheduler's private types moved to `include/api/batch_scheduler_internal.h`, shared by both files.
- Why: finding 20.a; the baseline entry for this function fell from 29 / 79 to 12 / 25, and
  `batch_scheduler.c` shrank from 571 to 439 lines (it was over the 500-line limit).
- Proof: `make test` (gcc and clang, incl. `test_batch_scheduler`); `tests/e2e_parallel.sh` on SmolLM2 with the
  Mamba fallback model passes 7 of 7 (4 concurrent requests, text identical to the sequential server, best_of
  between batched jobs, cancel, config and metrics, unsupported-model fallback); under a memory cap the
  failure path logs "could not set up 6 slots" and the server falls back to sequential and stays healthy;
  `make test-tsan` (see the commit message).
- Areas: `src/api/batch_scheduler.c`, `src/api/batch_slots.c`, `include/api/batch_scheduler_internal.h`,
  `CMakeLists.txt`, `tests/test_json_string_golden.c` (header comment wrapped), both baselines.

### 2026-11-21 — JSON string parser split into steps (finding 20.a)
- What: `json_parse_string` (complexity 24, nesting 6) now delegates escape handling to `decode_escape`,
  `decode_unicode_escape` and `join_surrogates`, with one bounded `put_byte`. A zero-size destination buffer
  no longer wraps the size arithmetic (no caller passes one; the old code would have written past it).
- Why: finding 20.a; the complexity baseline lost one entry (345 recorded functions). This parser reads every
  string of every API request, so it got a differential-style pin before the change.
- Proof: `tests/test_json_string_golden.c` hashes return code, cursor movement and every destination byte over
  200,000 generated strings (simple, `\/`, `\uXXXX`, surrogate pairs, lone and malformed escapes, raw UTF-8,
  control bytes, trailing backslash, truncation) into 1..64-byte buffers, each input in an exact-size heap block
  under ASan; the hash was recorded from the unsplit parser and holds on gcc and clang; narrowing the surrogate
  range by one makes it fail. Live API requests with escaped content give the same replies as the old binary.
- Areas: `src/api/json_scan.c`, `tests/test_json_string_golden.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — hardware profile start-up split into steps (finding 20.a)
- What: `tn_hardware_profile_init` (complexity 29, 96 lines) now calls `detect_free_ram` (with one small
  fallback function per OS), `tn_hw_classifier_bytes` and `tn_hw_cached_ceiling`. The classifier-size switch
  was written out twice (start-up and `--classifier`); both use the one helper now.
- Why: finding 20.a; the complexity baseline lost one entry (346 recorded functions).
- Proof: `tests/test_hw_projection.c` compares both helpers against a verbatim copy of the old code over
  200,000 generated tuples including the exact L3 boundaries (exact double equality; changing one `<` to
  `<=` makes it fail), on gcc and clang. The macOS and generic-POSIX branches compile with warnings on.
  The printed hardware box and loaded-model ceiling are identical to the pre-change binary for the default,
  `--classifier int4` and `--classifier int8`; SmolLM2 greedy output is identical.
- Areas: `src/runtime/hardware_profile.c`, `include/runtime/hardware_profile.h`,
  `src/runtime/hw_projection.c` (helpers moved here so `hardware_profile.c` shrank 664 -> 584 lines), `include/runtime/hw_model_constants.h`, `CMakeLists.txt`, `tests/test_hw_projection.c`, the complexity and file-size baselines.

### 2026-11-21 — Qwen3.5 run-state allocation split into steps (finding 20.a)
- What: `q35_run_state_alloc` (complexity 30, 90 lines) is now a short driver over five helpers: shape check,
  context clamp to the 600 MB cache ceiling, per-layer buffers, pointer arrays, RoPE table and scratch.
- Why: finding 20.a; the complexity baseline lost one entry (353 -> 347 with the other recent splits).
- Proof: `tests/test_q35_run_state_golden.c` hashes the result code, stored context length, which layers hold
  K/V or conv/recurrent state, and the RoPE table over 3,000 generated shapes (valid and invalid), writing the
  last element of every buffer under ASan; the hash was recorded from the unsplit function and holds on gcc and
  clang. Ternary-Bonsai-27B greedy output is identical to the pre-change binary.
- Areas: `src/runtime/qwen35_run_state.c`, `tests/test_q35_run_state_golden.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — long lines in the Python tooling wrapped (finding 23.c, part 1)
- What: 40 of the 541 lines over 100 columns, in 21 Python files under `tools/` (the benchmark gate and h2h scripts, the ratchet checkers and their tests, the sweep scripts), were wrapped with black's string-processing mode and `ruff format` (long strings become parenthesised implicit concatenations). A file was only changed when its AST was equivalent to the original (docstring trailing whitespace ignored), `ruff check` stayed clean and none of the width, file-size or complexity ratchets reported anything for it; files where wrapping would have grown a size or complexity baseline (for example `tools/bench/benchlib.py`) were left alone.
- Why: finding 23.c; the width baseline fell by 40 lines.
- Proof: `python3 -m unittest discover` in `tools/` (143 tests) and `tools/bench/` (29 tests) pass, `ruff check` and `ruff format --check` are clean, all ratchets pass.
- Not done: the remaining 501 lines are long strings and expressions in shell scripts, Svelte files, C code and a few Python files where wrapping grows a size or complexity baseline; each needs its own run to prove the script still behaves.
- Areas: 21 files under `tools/`, `tools/line_width_baseline.txt`.

### 2026-11-21 — K-quant and IQ dequantisers share the block driver; unused loader includes removed (finding 45.b)
- What: the legacy formats already decoded through `dequant_blocks`; that driver is now exported (`gguf_dequant_blocks`, `gguf_dequant_zero_tail`, `include/core/gguf_dequant_blocks.h`) and the six K-quant decoders (`src/core/gguf_quant_k.c`) and nine IQ decoders (`src/core/gguf_quant_iq.c`) are each a per-block function (`q4_k_block`, `iq3_s_block`, ...) plus a one-line wrapper, instead of fifteen copies of the super-block loop and the tail zeroing. The four GGUF loaders (`gguf_load_deepseek2/mamba/qwen35/qwen3moe.c`) carried an identical block of includes they did not use (`<math.h>`, `rope.h`, `unpack.h`, `gguf_i2s.h`, ...); only headers whose symbols a file does not use were removed, each confirmed by a warning-free build on gcc and clang.
- Why: finding 45.b (duplicated dequantiser loops); the nesting-4 entries of nine decoders left the complexity baseline, `gguf_quant_iq.c` fell from 1,573 to 1,545 lines (and `gguf_quant_k.c` by about 30), and duplicated source lines fell from 6.33% to 6.19%.
- Proof: `tests/test_gguf_dequant_golden.c` (every format's output over pseudo-random blocks, hashes recorded before any refactoring of the dequantisers) passes unchanged under gcc and clang, as do `test_gguf_dequant_registry`, `test_gguf_quant_new_formats` and `test_gguf_type_info`; all seven real models (SmolLM2, BitNet, DeepSeek-V2-Lite, Qwen3-0.6B, Mamba, Qwen3-30B-A3B, Ternary-Bonsai-27B) give output identical to the pre-change binary; `make test` gcc and clang; a clean TSan run on the previous HEAD reported no races.
- Areas: `src/core/gguf_quant.c`, `src/core/gguf_quant_k.c`, `src/core/gguf_quant_iq.c`, `include/core/gguf_dequant_blocks.h`, the four `src/runtime/gguf_load_*.c` loaders, `tools/*_baseline.txt`.

### 2026-11-21 — `http_parse` reads its headers from a table
- What: `http_parse` (`src/api/http_request.c`, nesting 7) is `parse_request_line` (over `copy_token`), `parse_headers` and `parse_header_line`, which matches the line against `k_headers` (name, length, handler: `on_content_length`, `on_origin`, `on_authorization`, `on_content_type`, `on_request_id`, `on_host`) instead of a six-branch `strncasecmp` chain. The doc comment that had drifted onto `http_request_id_valid` is back on `http_parse`.
- Why: finding 20.a; `http_parse` was complexity 30, 51 lines, nesting 7 and left the complexity baseline (355 after the earlier splits).
- Proof: new `tests/test_http_parse_golden.c` parses 150,000 generated raw requests from exactly sized NUL-terminated buffers under ASan (all six headers in random case and order, short and over-long values, valid and invalid Content-Length and X-Request-ID, other headers, CRLF and bare-LF endings, a missing blank line, bodies, garbage bytes; 106,451 parse) and hashes the return value and every field including the body offset and length; the hash was recorded from the old function and passes unchanged under gcc and clang. `test_http_limits`, `test_http_headers`, `tests/e2e_api_concurrency.sh` (8/8), `tests/e2e_parallel.sh` (6/6) and `tests/e2e_cross_site_post.sh` (7/7, which depends on Origin parsing) pass; `make test` gcc and clang.
- Areas: `src/api/http_request.c`, `tests/test_http_parse_golden.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — `api_config_save` is split into request parsing, applying and the response
- What: `api_config_save` (`src/api/config_endpoint.c`) is `parse_save_request` (key lookup, `unset`, `parse_save_value` for a list or a scalar) into a `SaveRequest` that `save_request_free` releases, `apply_save` (read, change, write under the save lock) over `apply_change`, and `save_response`. Status codes, messages, the response fields and the lock scope are unchanged.
- Why: finding 20.a; the function was complexity 31, 100 lines, nesting 5 and left the complexity baseline (356 -> 355).
- Proof: new `tests/test_config_save_golden.c` drives 6,000 generated requests (every saveable key and some that are not, valid and out-of-range numbers, strings, lists of zero to ten items, nulls, unset, malformed JSON, `--no-config-write`, no config location, flags marked as given on the command line) against one config file and hashes every status, response body and the file after each call; the hash was recorded from the old function and passes unchanged under gcc and clang. A live server (each binary with its own config file) returns identical statuses, bodies and file contents for 14 POST bodies; `test_config_endpoint` and `make test` gcc and clang pass.
- Areas: `src/api/config_endpoint.c`, `tests/test_config_save_golden.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — `vector_db_open` is split into file-open, header and per-record steps
- What: `vector_db_open` (`src/rag/vector_db.c`) is `open_db_file` (the POSIX and fallback open), `read_db_header` (magic, version, `check_header_crc`, dimension, entry limit) and `read_db_record` per entry (embedding, length-prefixed text, `check_record_crc` for version 2); the function keeps the lock, the new-file branch and the valid-end offset. Log messages and result codes are unchanged.
- Why: finding 20.a; `vector_db_open` was complexity 35 in 105 lines and left the complexity baseline (357 -> 356).
- Proof: new `tests/test_vector_db_open_golden.c` builds 120 databases (version 2 made with the library, version 1 by hand; zero to six entries), then opens 160 variants of each (intact, wrong embedding dimension, cut at a random byte, one to three random byte flips) and hashes the result code, format, valid end offset and every loaded embedding and text; the hash was recorded from the old function and passes unchanged under gcc and clang; the existing `test_vector_db` passes; `make test` gcc and clang.
- Areas: `src/rag/vector_db.c`, `tests/test_vector_db_open_golden.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — chat "content parts" parsing is split into text, image-URL and per-part steps
- What: `parse_content_parts` (`src/api/json_parse.c`, nesting 7) is `append_text` (the first text part becomes the content, later ones are appended with the same growth rule), `parse_image_url_object`, `parse_part_value`, `parse_part` and a short array loop; the `TextBuf` struct carries the length and capacity that were two locals.
- Why: finding 20.a; `parse_content_parts` was complexity 35, 80 lines, nesting 7 and left the complexity baseline (358 -> 357).
- Proof: new `tests/test_content_parts_golden.c` hashes the result code and every message's role, text and image URL for 60,000 generated bodies (several text parts, image_url objects with extra keys and repeated urls, unknown part keys, nested values, string and array contents mixed, malformed and cut-off JSON; 20,239 parse); the hash was recorded from the old function and passes unchanged under gcc and clang; `test_chat_request_golden` still passes; `tests/e2e_vision_long_prompt.sh` (image plus a 15,000-character text, two concurrent image requests) passes against the rebuilt server; `make test` gcc and clang.
- Areas: `src/api/json_parse.c`, `tests/test_content_parts_golden.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — the LoRA adapter loader is split into header, model-match, layer and target steps
- What: `lora_load_ex` (`src/runtime/lora_load.c`) is `lora_read_header` (size, magic, the eight fields, `lora_header_in_range` over a limits table), `lora_matches_model`, `lora_read_targets` over `lora_read_layer`, and `lora_free_arrays` for the failure path. Log messages, the legacy "q_dim field 0 means dim" rule and the failure state (everything freed, the struct zeroed) are unchanged.
- Why: finding 20.a; `lora_load_ex` was complexity 31 in 106 lines and left the complexity baseline (359 -> 358).
- Proof: new `tests/test_lora_load_golden.c` writes 3,000 generated adapter files (valid for assorted target masks and shapes, built for a different base model, each checked header field out of range, bad magic, under 64 bytes, cut short; 427 load) and hashes the result code, every loaded header value and module weight, and the zeroed state after a failure; the hash was recorded from the old function and passes unchanged under gcc and clang; the existing `test_lora` passes; `make test` gcc and clang.
- Areas: `src/runtime/lora_load.c`, `tests/test_lora_load_golden.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — GGUF header reader: bounds-checked values, split into sections, clean failure state
- What: `gguf_read_header` (`src/core/gguf_reader.c`) is `read_preamble`, `read_meta_section`, `read_tensor_section` (over `read_tensor_info`) and `resolve_tensor_data`; `parse_meta_entry` is a `scalar_size` table plus `parse_string_value` and `parse_array_value`. Every scalar, string and array read now goes through `have()`, which compares against the remaining size (`p + n` could wrap), and a fixed-size array is skipped with one bounds check instead of a loop over its count. `fail_header` releases what was parsed and zeroes the counts on any failure; `gguf_header_free` clamps its loop to the array and clears each pointer.
- Bugs fixed on the way (all on malformed or truncated files; intact files parse exactly as before): (1) scalar metadata values (u8 to f64) were read, and skipped, with no check against the end of the data; (2) string lengths were checked with `*p + len > end`, which wraps for a huge length; (3) an array of fixed-size elements with a huge count looped once per element; (4) after a "count exceeds limit" rejection the declared count stayed in the header, so `gguf_header_free` (called on the failure path by `model_load.c`) walked far past the 512-entry metadata array. A GGUF whose metadata count is over the limit made the old `pz` segfault at startup (exit 139); the new binary rejects it with the same log line and exit 1.
- Why: finding 20.a; `gguf_read_header` (31 / 80), `parse_meta_entry` (22 / 69) and the old `skip_meta_value` (20 / 43) left the complexity baseline.
- Proof: new `tests/test_gguf_header_golden.c`: a hash of every field the reader fills for 40 generated intact images (versions 1 to 3, random metadata and tensors) recorded from the old reader and passing unchanged under gcc and clang; plus every truncation and 200 random byte mutations of each image, read from an exactly sized buffer under ASan/UBSan with the header freed afterwards, which fails on the old reader and passes on the new one; a cut inside the header is always rejected. All seven real models (SmolLM2, BitNet, DeepSeek-V2-Lite, Qwen3-0.6B, Mamba, Qwen3-30B-A3B, Ternary-Bonsai-27B) give output identical to the pre-change binary; `make test` gcc and clang.
- Areas: `src/core/gguf_reader.c`, `tests/test_gguf_header_golden.c`, `tools/complexity_baseline.txt`, `tools/duplication_baseline.txt`.

### 2026-11-21 — `request_params_resolve` is split into sampling, output, watermark and token-limit steps
- What: `request_params_resolve` (`src/api/request_params.c`) is `apply_sampling`, `apply_output`, `apply_watermark` and `clamp_max_tokens` around the copy of the server defaults; a request key is still taken whenever one is present, JSON mode still turns on from the request alone, and the stop list is still capped at `GEN_MAX_STOP`.
- Why: finding 20.a; the function was complexity 31 in 47 lines and left the complexity baseline (362 -> 361).
- Proof: new `tests/test_request_params_golden.c` hashes every field of the resulting `GenerationParams` (strings by content) over 100,000 generated request, defaults and limit triples (out-of-range values, every subset of the set bits, too many stop strings, missing request or defaults, non-positive limits); the hash was recorded from the old function and passes unchanged under gcc and clang. A live server returns identical bodies to the pre-change binary for 13 request shapes (limits, penalties, seeds, stops as list and string, JSON mode, ignore_eos, watermark, per-request template, zero and negative `max_tokens`, out-of-range temperature and top_p); `make test` gcc and clang.
- Areas: `src/api/request_params.c`, `tests/test_request_params_golden.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — `semver_parse` is split into core, pre-release and tail steps
- What: `semver_parse` (`src/update/semver.c`) is `parse_core` (the `[vV]major.minor.patch` part), `ends_version` (nothing left, a bare `-dirty`, or a git-describe suffix), `parse_prerelease` (`read_prerelease` for the tag and a trailing `-dirty`, `split_glued_describe` for a describe suffix glued onto it) and the build-metadata check.
- Why: finding 20.a; `semver_parse` was complexity 30 in 31 lines and left the complexity baseline (363 -> 362).
- Proof: new `tests/test_semver_parse_equiv.c` hashes every result code and the whole `SemVer` for 400,000 generated strings (v prefixes, numbers at and beyond the limit, pre-release tags, describe suffixes alone and glued, `-dirty`, build metadata, over-long identifiers, junk, high-bit bytes; 11,266 of them valid); the hash was recorded from the old single function and passes unchanged under gcc and clang; `make test` on both.
- Areas: `src/update/semver.c`, `tests/test_semver_parse_equiv.c`, `tests/test_pz_config_parse_golden.c` (generator made order-independent), `tools/complexity_baseline.txt`.

### 2026-11-21 — the INT8 and INT4 classifier builders share one block quantiser
- What: `weights_build_classifier_quant` (`src/runtime/weights.c`) built the INT8 and INT4 LM-head copies with two near-identical loops (BF16 to F32 per block, error-minimising scale search, round and clamp). They now share `quantize_cls_row` (values in `[-qmax, qmax]` plus the per-block scales); `build_cls_i8` and `build_cls_i4` only bias and pack; the function itself is the profile gate. If one of a format's two allocations fails, both are freed and the pointers stay NULL (before, the half-built pair stayed set and a consumer could read an unfilled table).
- Why: finding 20.a; `weights_build_classifier_quant` was complexity 32 in 89 lines and left the complexity baseline (364 -> 363).
- Proof: new `tests/test_classifier_quant_exact.c` hashes the INT8/INT4 tables and scales over twelve table shapes (dimensions that are and are not multiples of the 32-element block or of 2, zero, tiny, huge and outlier rows); the hash was recorded from the previous implementation and passes unchanged. Output identical to the pre-change binary on SmolLM2, BitNet, Qwen3-0.6B and Mamba for every `--classifier` mode (auto, bf16, int8, int4, auto-fast); `make test` gcc and clang.
- Areas: `src/runtime/weights.c`, `tests/test_classifier_quant_exact.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — MoE weight pointer arrays from offset tables; the DeepSeek loader's macros become functions
- What: `moe_weights_alloc` and `moe_weights_free` (`src/core/moe_weights.c`) walk four offset tables (routed per-layer arrays, per-layer expert rows, shared-expert arrays, MLA arrays) with `alloc_slots` / `slot_free` instead of about 25 repeated calloc/free/null blocks. `src/runtime/gguf_load_deepseek2.c` had five 15-30 line macros of which three were unused; the dead ones are deleted and the two live ones are `ds_load_heap_q4k`, used by `ds_load_mla_layer` and `ds_load_shexp_layer`; `weights_from_gguf_deepseek2` drives `ds_load_norms`, `ds_load_dense_ffn`, `ds_load_moe_ffn` and `ds_set_expert_quant`.
- Bug fixed on the way: `moe_weights_free` skipped a whole layer's rows when any of its three expert-row arrays was NULL and dereferenced an array that never got allocated, so an allocation failure partway through `moe_weights_alloc` leaked or crashed (the new test segfaults on the old code at `moe_weights_free`). Every array and row is now checked on its own.
- Why: finding 20.a; `moe_weights_alloc` (31 / 59) and `moe_weights_free` (32 / 104) left the complexity baseline and `weights_from_gguf_deepseek2` went from 18 / 96 to 12 / 40. Duplicated source lines fell from 6.74% to 6.48% (the macros were the largest repeated blocks in the DeepSeek loader).
- Proof: new `tests/test_moe_weights_alloc.c` (dense model allocates nothing, routed / shared / MLA array sets, zeroed per-expert rows, idempotent free, quantised experts own their payloads, partly allocated layers) under ASan and LeakSanitizer; DeepSeek-V2-Lite (plain and speculative self-draft) and Qwen3-30B-A3B output identical to the pre-change binary; `make test` gcc and clang.
- Areas: `src/core/moe_weights.c`, `src/runtime/gguf_load_deepseek2.c`, `tests/test_moe_weights_alloc.c`, `tools/complexity_baseline.txt`, `tools/duplication_baseline.txt`.

### 2026-11-21 — the flat-cache head scan and KV store are shared by Qwen3-MoE and Qwen3.5 attention
- What: `attn_flat_head` (scores, softmax, weighted sum of one query head over a `[kv_head][pos][d]` cache) and `attn_flat_store` (`src/transformer/attn_flat_kv.c`) replace identical loops in `q3_attend_row` / `q3_store_kv` and `q35_full_attend` / `q35_full_store_kv`; Qwen3.5 applies its sigmoid gate after the shared scan.
- Why: the previous commit's step split made those two copies visible to the duplication ratchet (6.75% -> 6.78%) and I had accepted that with a blind `--update`, which I should not have; sharing the code brings the share down to 6.74%, below what it was before the attention work.
- Proof: Qwen3-30B-A3B (plain, wrapped window, speculative draft with Qwen3-0.6B, seeded sampling) and Ternary-Bonsai-27B (greedy, wrapped window, seeded, raw prompt, byte-identical `--dump-tensors` CSV) give output identical to the pre-change binary; `make test` gcc and clang.
- Areas: `src/transformer/attn_flat_kv.c`, `include/transformer/attn_flat_kv.h`, `src/transformer/qwen3moe_attention.c`, `src/transformer/qwen35_attention.c`, `CMakeLists.txt`, `tools/duplication_baseline.txt`.

### 2026-11-21 — Qwen3.5/3.6 attention (full and Gated DeltaNet) split into step functions
- What: `q35_full_attn_forward` is `q35_full_project`, `q35_full_norm_rope`, `q35_full_store_kv`, `q35_full_attend` and the output step over a `Q35Full` shape struct. `q35_linear_attn_forward` is `q35_lin_project`, `q35_lin_decay_gates`, `q35_lin_conv` (the long comment on the GGUF conv-kernel layout moved with it), `q35_lin_recurrence` (q/k L2 normalisation, then `q35_lin_recur_head` per v-head, built on `q35_lin_mat_t_vec`) and `q35_lin_output`, over `Q35Lin` / `Q35LinBuf` structs that name where each intermediate sits in the scratch. Step-timing brackets and their buckets are unchanged.
- Why: finding 20.a; `q35_full_attn_forward` (24 / 85) and `q35_linear_attn_forward` (36 / 132) left the complexity baseline (368 -> 366).
- Proof: Ternary-Bonsai-27B (Q2_0, Qwen3.5 hybrid; downloaded for this check) gives identical output to the pre-change binary for greedy, a wrapped sliding window (`--ctx-size 16`), seeded sampling and a raw prompt; the `--dump-tensors` CSV (638,441 bytes) is byte-identical; `test_qwen35_attention` passes; `make test` gcc and clang; speed median ratio 1.09 (noise).
- Areas: `src/transformer/qwen35_attention.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — MLA attention: shared row steps, and a function instead of the MLA_MATMUL macro
- What: `MLA_MATMUL` (a macro that silently relied on `w`, `is_float` and `tp` being in scope) is the function `mla_matmul`; the batched variant (one batched ternary call, or n_tokens per-token calls for Q4_K and F32 weights) is `mla_matmul_rows`. The k_nope / v cache write (`mla_store_kv_row`), the YaRN RoPE on a row (`mla_rope_row`) and the score and weighted-V loops (`mla_scores`, `mla_weighted_v`) were written twice and are shared. `mla_attention_forward` is `mla_compress`, `mla_expand_store`, `mla_q_rope_store`, `mla_attend` and the output step (the per-head step-timing brackets and the head-0 debug dumps are unchanged); `mla_attention_forward_batch` is `mla_rows_compress`, `mla_rows_expand_store`, `mla_rows_q_rope`, `mla_rows_attend` and the output over an `MlaBatch` scratch. A `MlaShape` struct replaces nine repeated local constants.
- Why: finding 20.a; `mla_attention_forward` (37 / 144 lines) and `mla_attention_forward_batch` (49 / 193 lines, nesting 4) left the complexity baseline (370 -> 368); the file went from 565 to 502 lines.
- Proof: DeepSeek-V2-Lite output identical to the pre-change binary for greedy, tiny `--ctx-size`, seeded sampling, `--verbose` and a self-draft speculative run (a breakpoint confirms `mla_attention_forward_batch` runs through `transformer_forward_batch`); the `--dump-tensors` CSV of every per-step debug vector is byte-identical; the MLA batch-vs-sequential unit test passes; `make test` gcc and clang; speed median ratio 1.05 (noise).
- Areas: `src/transformer/mla_attention.c`, `tools/complexity_baseline.txt`, `tools/file_size_baseline.txt`, `tools/duplication_baseline.txt`.

### 2026-11-21 — Qwen3-MoE attention: shared row steps for the single-token and batched paths
- What: `qwen3moe_attention_forward` and `qwen3moe_attention_forward_batch` shared four blocks that were written twice (QK-norm, RoPE, the per-layer KV store and the per-head scan + softmax + weighted sum); they are now `q3_qk_norm`, `q3_rope`, `q3_store_kv` and `q3_attend_row` over a `Q3Dims` shape struct. The single-token function is `q3_project`, RoPE, KV store, `q3_attend_row`, `q3_output`; the batch function is `q3_project_rows`, `q3_norm_rope_rows`, a store loop, an attend loop and `q3_output_rows` around a `Q3Batch` scratch (allocation and free in one place). Step-timing brackets and the QK-norm-with-projection grouping are unchanged.
- Why: finding 20.a; `qwen3moe_attention_forward` (24 / 104) and `qwen3moe_attention_forward_batch` (33 / 153) left the complexity baseline (372 -> 370); the file went from 394 to 363 lines.
- Proof: greedy and seeded-sampling output identical to the pre-change binary on Qwen3-30B-A3B (Q2_K) plain, with a wrapped sliding window (`--ctx-size 24`), and with Qwen3-0.6B as the speculative draft (breakpoint confirms the real run reaches `qwen3moe_attention_forward_batch` through `transformer_forward_batch`); the existing `test_qwen3moe_batch_matches_sequential` differential test passes; `make test` gcc and clang; speed A/B on the 30B model median ratio 1.00.
- Areas: `src/transformer/qwen3moe_attention.c`, `tools/complexity_baseline.txt`, `tools/duplication_baseline.txt`.

### 2026-11-21 — dense attention: one head scan, one KV-row store, and step functions for the single and batched paths
- What: the score / softmax / weighted-sum scan of one query head against one sequence's KV cache (`attn_scan_head`) and the per-row K/V store (`store_kv_row`) were written twice, once for the single token and once for the batched rows; both paths now share them, along with `attn_qk_norm`. `attention_forward` is `attn_route_family` (MLA, Qwen3.5 hybrid, Qwen3-MoE) then `attn_project`, `attn_rope`, `attn_store_kv`, `attn_heads`, `attn_output`; `attention_forward_rows` is the same steps over rows (`rows_project`, `rows_bias_norm_rope`, `rows_store_kv`, `rows_heads`, `rows_output`). Every step keeps its own step-timing bracket.
- Why: finding 20.a; `attention_forward` (38 / 142 lines) and `attention_forward_rows` (37 / 143) left the complexity baseline (374 -> 372 with the Qwen3-MoE numbers dropping from the YaRN change); `attention.c` fell from 680 to 619 lines.
- Proof: greedy output identical to the pre-change binary on 18 runs: SmolLM2, Qwen3-0.6B (QK-norm) and BitNet (sub-norm, ternary) each plain, with `--kv-type i8` / `i4`, with a draft model (batched rows), plus `--attn-kernel tiled`, `--attn-parallel-min-ctx 1`, a tiny `--ctx-size` that wraps the sliding window, DeepSeek-V2-Lite, Qwen3-30B-A3B and Mamba; `tests/e2e_parallel.sh` 6/6 and `tests/e2e_api_concurrency.sh` 8/8; `make test` gcc and clang. Speed (interleaved A/B, median tok/s): SmolLM2 1.03x, BitNet 0.95x (ranges overlap), Qwen3-0.6B 1.00x, long-context single-thread SmolLM2 1.02x.
- Areas: `src/transformer/attention.c`, `tools/complexity_baseline.txt`, `tools/file_size_baseline.txt`, `tools/duplication_baseline.txt`.

### 2026-11-21 — the YaRN correction bounds are computed in one place
- What: `rope_yarn_corr_dims` and `rope_corr_from_config` (`src/math/rope.c`, `include/math/rope.h`) replace five copies of the same formula: two in `attention.c` (single token and batched rows), two in `qwen3moe_attention.c` and MLA's private `yarn_corr_dims`. `rope_corr_from_config` returns `{0, 0}` unless the config enables the YaRN extension, as each copy did.
- Why: finding 20.a / duplication; the attention functions shrink (`attention.c` -35 lines, `qwen3moe_attention.c` -34, `mla_attention.c` -24) ahead of splitting them further without growing the files.
- Proof: new `tests/test_rope_yarn_corr.c` keeps the old inline code as the oracle and compares bit for bit over 18,480 combinations of head size, original context, base, beta fast/slow and extension factor; greedy output identical to the pre-change binary on SmolLM2 (with and without a draft model), BitNet, DeepSeek-V2-Lite (MLA), Qwen3-0.6B dense (with and without a draft model), Mamba-130M and Qwen3-30B-A3B MoE (Q2_K); `make test` gcc and clang. The new models were downloaded for this check.
- Areas: `src/math/rope.c`, `include/math/rope.h`, `src/transformer/{attention,qwen3moe_attention,mla_attention}.c`, `tests/test_rope_yarn_corr.c`.

### 2026-11-21 — one generation step is split into failure check, sampling, EOS handling and delivery
- What: `gen_session_consume` (`src/transformer/gen_session.c`) is a short driver over `step_failed`, `sample_next` (with `mask_eos_logits` for `--ignore-eos`), `next_is_eos`, `finish_on_eos`, `deliver_token` and `advance_step`. Order of operations, step-timing brackets, the prefix-cache update and every state change are as before.
- Why: finding 20.a; `gen_session_consume` was complexity 44, 92 lines, nesting 5 and left the complexity baseline (375 -> 374).
- Proof: CLI output identical to the pre-change binary over 17 runs: greedy, seeded sampling with top-k/top-p, `--ignore-eos`, `--json`, `--stop`, raw prompt, `--verbose`, `--best-of`, `--mcts`, penalties, tiny `--ctx-size`, `--max-tokens 1`, speculative draft model, watermark, BitNet and DeepSeek-V2-Lite, and a template that ends in EOS; `tests/e2e_parallel.sh` 6/6 and `tests/e2e_api_concurrency.sh` 8/8 (streaming, cancel, batching); `make test` gcc and clang, `make test-tsan`.
- Areas: `src/transformer/gen_session.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — `pz config` subcommands and the setup wizard are split into small functions
- What: `pz_config_command` (`src/cli/config_cmd.c`) is a short driver: `run_without_config` (help, path), then a `k_subcommands` table (wizard, list, get, set, add, unset) with their argument counts, each a small function (`run_wizard`, `cmd_get`, `cmd_set`, `cmd_unset`); saving and the "open the chat page" launch stay in the driver. The wizard moved to `src/cli/config_wizard.c`; `ask_model` is `show_menu`, `menu_pick`, `fetch_starter` and `answer_model` around a `ModelMenu`, and `pz_config_wizard_ex` calls `confirm_save`. `config_cmd.c` fell from 531 to 272 lines and left the file-size baseline.
- Why: finding 20.a; `pz_config_command` (42 / 103 / 6), `ask_model` (35 / 74 / 3) and `pz_config_wizard_ex` (14 / 25 / 2) left the complexity baseline (378 -> 375).
- Proof: new `tests/test_config_wizard_golden.c` runs the wizard over 12,000 generated answer scripts (blank, `?`, `-`, numbers in and out of range, paths, yes/no, junk) against a fake catalog, a fake downloader and a directory of model files and hashes the return value, the chat flag, everything printed and the settings; the hash was recorded from the code before the split, passes unchanged, and a deliberate mutation fails it. `pz config` run over 40 invocations (path, help, list, get, set, add, unset, bad keys and values, wrong argument counts, secret masking) with an isolated HOME gives identical output, exit codes and config file contents to the previous binary; `make test` gcc and clang.
- Areas: `src/cli/config_cmd.c`, `src/cli/config_wizard.c`, `tests/test_config_wizard_golden.c`, `CMakeLists.txt`, `tools/complexity_baseline.txt`, `tools/file_size_baseline.txt`, `tools/bool_chains_baseline.txt`.

### 2026-11-21 — the settings-file parser is split by step and lives in pz_config_parse.c
- What: `pz_config_parse` is a loop over `take_line` and `parse_line`, which uses `read_setting` (key, `=`, schema lookup), `parse_value` (list or scalar), `parse_list_value` and `parse_scalar_value`. The parser (with its string, scalar and whitespace helpers) moved from `pz_config.c` to `src/config/pz_config_parse.c`; `pz_config.c` dropped under the 500-line limit and left the file-size baseline. A duplicated `if LIST ... else ...` that called `pz_config_set` in both branches became one call, and one long boolean condition became `ends_bare_value`.
- Why: finding 20.a; `pz_config_parse` was complexity 41, 94 lines, nesting 4 and left the complexity baseline (379 -> 378).
- Proof: new `tests/test_pz_config_parse_golden.c` hashes the loaded count, every warning and the resulting settings for 60,000 generated config texts (comments, tables, flat keys, quoted strings with escapes, lists, malformed lines, unknown keys, trailing junk, CRLF); the hash was recorded from the old function and passes unchanged on the new one; a deliberate one-line mutation makes it fail. `pz config set/list` output identical to the baseline binary; `make test` gcc and clang.
- Areas: `src/config/pz_config.c`, `src/config/pz_config_parse.c`, `tests/test_pz_config_parse_golden.c`, `CMakeLists.txt`, `tools/complexity_baseline.txt`, `tools/file_size_baseline.txt`, `tools/bool_chains_baseline.txt`.

### 2026-11-21 — prompt building moves to gen_prompt.c and is split by path
- What: `build_prompt` (`src/transformer/gen_session.c`) is now `gen_session_build_prompt` in `src/transformer/gen_prompt.c` (`include/transformer/gen_prompt.h`), a short driver over `build_chat_prompt` (template path: `template_messages`, `render_chat_template` with the control-token neutralising, `append_assistant_prefix`) and `build_raw_prompt` (`raw_bos_id`, assistant prefix encoding). Order of operations, step-timing brackets, warnings and error messages are unchanged. `gen_session.c` shrank from 548 to 394 lines (file-size baseline lowered).
- Why: finding 20.a; `build_prompt` was complexity 51 in 111 lines and left the complexity baseline (380 -> 379).
- Proof: CLI output identical to the baseline binary for SmolLM2, BitNet and DeepSeek-V2-Lite with default chat, `--raw-prompt`, `--system-prompt`, an over-long prompt (error text), a `--chat-template-file` override and `--verbose` (the only difference is the router debug line the baseline printed garbled, fixed earlier); `--mcts` output identical; a live server answers identical bodies for single and multi-turn history, a system message, an injected `<|im_end|>`, a per-request `chat_template`, `best_of`, `mcts` and an empty message list; `tests/e2e_parallel.sh` 6/6; `make test` gcc and clang.
- Areas: `src/transformer/gen_session.c`, `src/transformer/gen_prompt.c`, `include/transformer/gen_prompt.h`, `CMakeLists.txt`, `tools/complexity_baseline.txt`, `tools/file_size_baseline.txt`.

### 2026-11-21 — tn_simd_init binds each kernel group in its own function
- What: `tn_simd_init` (`src/math/simd_dispatch.c`) builds one `SimdSel` (CPU features, `TN_FORCE_BACKEND` cap, act-quant mode) and calls `bind_vector_ops`, `bind_unpack` and the packed-matmul tiers in the old priority order: `bind_vnni_512`, `bind_vnni_256`, `bind_avx_vnni`, then the AVX-512F and AVX2 float tiers, then the ARM dotprod and NEON tiers, then the scalar fallback. The same `TN_HAS_*` guards wrap the same tiers.
- Why: finding 20.a; `tn_simd_init` was complexity 51 in 121 lines and left the complexity baseline (381 -> 380).
- Proof: BitNet greedy output and the banner's backend name identical to the baseline binary for `TN_FORCE_BACKEND` empty, scalar, avx2, avx512f, vnni256 and an unknown value, each with `--act-quant` auto, float and int8; `make test` gcc and clang; `make dist` passes `tools/check_dist_isa.sh` and `tools/check_isa_guards.py`. The ARM and AVX-VNNI tiers cannot run on this machine; their code moved unchanged and compiles under the same guards.
- Areas: `src/math/simd_dispatch.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — weights_free_pointers frees from a table of owned arrays
- What: `weights_free_pointers` (`src/runtime/weights.c`) walks `k_owned_arrays`, the offsets of the 50 heap arrays a `TransformerWeights` owns (attention and FFN weights, scales, norms, per-layer types, Qwen3.5 and Qwen3-MoE tensors, biases, classifier copies, per-layer expert tables), instead of 50 `if (p) free(p)` lines. The list was generated from the old function's free calls, so none was dropped. The Mamba block is still released through `mamba_weights_free`.
- Why: finding 20.a; the function was complexity 49 in 57 lines and left the complexity baseline (382 -> 381).
- Proof: `make test` gcc and clang under ASan/LeakSanitizer (a missed array would be reported as a leak).
- Areas: `src/runtime/weights.c`, `include/cli/args_table.h` (one comment line re-wrapped), `tools/complexity_baseline.txt`.

### 2026-11-21 — generation, search and memory flag groups are table-driven; classifier head in its own file
- What: `args_parse_generation`, `args_parse_search` and `args_parse_memory` (complexity 54 / 52 / 45, nesting 27 / 15 / 16) are rows of `ArgFlagSpec` (flag, CliArgs field, kind, range, message) run by `args_table_parse` (`src/cli/args_table.c`); flags with their own rules (`--stop`, `--mcts-delim`, `--rope-layout`, `--attn-kernel`, `--kv-type`, `--prompt-cache`) are small handlers. `tests/test_args_golden.c` finds flag names in all spellings. Separately the classifier head (`forward_head_classify`, `forward_head_rows`) moved from `forward.c` to `src/transformer/forward_head.c` to keep `forward.c` under the file-size limit.
- Why: finding 20.a; all three left the complexity baseline (385 -> 382).
- Proof: the 4970-case golden table (recorded from the old parser) passes unchanged; 27 error and rejection invocations print identical text and exit codes to the previous commit's binary; `make test` gcc and clang, `make test-tsan`.
- Areas: `src/cli/args_flags_{generation,search,memory}.c`, `src/cli/args_table.c`, `include/cli/args_table.h`, `src/transformer/forward*.c`, `include/transformer/forward_head.h`, `tests/test_args_golden.c`, `CMakeLists.txt`, `tools/complexity_baseline.txt`.

### 2026-11-21 — batched logits head and multi-sequence step split into helpers
- What: `forward_rows_logits` now calls `rows_final_norm` and `rows_classifier` (early-return format dispatch); `transformer_forward_multi_ex` calls `multi_embed_rows` and `compact_wanted_rows`.
- Why: finding 20.a; `forward_rows_logits` left the complexity baseline and `transformer_forward_multi_ex` went from 23 / 40 / 3 to 14 / 21 / 2.
- Proof: `make test` gcc and clang, `make test-tsan`, `tests/e2e_parallel.sh` (6 of 6, batched text identical to the sequential server's), speculative decoding output identical to the original baseline binary.
- Areas: `src/transformer/forward.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — the single-token forward pass is split into embed, layers, final norm and classifier
- What: `transformer_forward` (`src/transformer/forward.c`) is a short driver over `forward_embed`, `forward_layers` (distributed ranges), `forward_layer` (Mamba or attention plus FFN), `forward_final_norm` and `forward_classifier`; classifier format checks are shared helpers (`cls_raw_is`, `cls_i4_ok`, `cls_i8_ok`) also used by `forward_rows_logits`.
- Why: finding 20.a; `transformer_forward` was complexity 67, 176 lines, nesting 6 and left the complexity baseline; `forward_rows_logits` dropped from 19 to 13.
- Proof: greedy output identical to the previous commit for BitNet (default and `--classifier int8`), SmolLM2 (all classifier modes), DeepSeek-V2-Lite and speculative decoding; `make test` gcc and clang; interleaved tok/s within noise.
- Areas: `src/transformer/forward.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — chat-template lexer split into one function per token kind
- What: `jinja_lex` (`src/tokenizer/chat_template_lex.cpp`) is a short driver over a `Lexer` cursor; text, comments, whitespace control, strings, integers, identifiers, closing delimiters and operators each have a small function, and the operators are tables (`k_two_char_ops`, `k_single_char_ops`). `chat_template_lex_digest` (new, exported) hashes a template's token stream.
- Why: finding 20.a; `jinja_lex` was complexity 97, 200 lines, nesting 7 and left the complexity baseline (388 -> 387); every new function is within the limits.
- Proof: old and new lexers compared token for token on 3,065,280 inputs (3M random strings built from lexer fragments, truncated at arbitrary bytes, plus every one- and two-byte sequence inside a tag): 0 differences. `tests/test_chat_template.c` now hashes the token streams of 16 templates (ChatML, Mistral, Llama 3, Qwen-style macros, comments, whitespace control, escapes, operators, unterminated constructs) with hashes taken from the old lexer, and passes; lexing 200 x 26 KB of template takes the same time (39.8 vs 40.4 ms); SmolLM2 output identical to the baseline; `make test` gcc and clang.
- Areas: `src/tokenizer/chat_template_lex.cpp`, `src/tokenizer/chat_template.cpp`, `include/tokenizer/chat_template.h`, `tests/test_chat_template.c`.

### 2026-11-21 — tree search split into select, expand, evaluate and finish
- What: `generate_mcts` (`src/reasoning/mcts.c`) keeps one `Search` struct and calls `select_leaf`, `simulate_once`, `expand_node`, `evaluate_step`, `best_path` and `finish_search` (with `summarize_path`, `needs_completion`, `complete_path`, `report_stats`). The order of every side effect, the seed sequence and the stats written back are unchanged.
- Why: finding 20.a; `generate_mcts` was complexity 61, 150 lines, nesting 4 (now 15 / 35 / 2; every new function is within the limits).
- Proof: end to end on SmolLM2 against the original baseline binary: CLI runs with eight parameter sets (`--mcts` 0/1/4, with `--mcts-expand`, `--mcts-depth`, `--mcts-step-tokens`, `--mcts-c`, `--mcts-temperature`; seeded) give identical output, the `[mcts] 4 simulations, 4 nodes, 2-step path ...` line shows the search ran; server requests with `"mcts": 4`, an mcts object, and a streamed mcts request are identical after normalising ids; `make test` gcc and clang, format and ratchets.
- Areas: `src/reasoning/mcts.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — every code point's class is pinned; the classifier stays an if-chain
- What: `cp_flags` is exported as `pretok_cp_class` and `tests/test_pretokenize.c` hashes its result for every value 0..0x110005 (hash recorded from the old function). A range-table rewrite was tried and reverted: identical on 1,114,122 values, but 25-50% slower in `pretokenize()` on 5.4 MB of mixed-script text (35 ms vs 44-54 ms), so the chain stays (decision-log 2026-11-21).
- Why: finding 20.a (`cp_flags`, complexity 92 in 36 lines); the measurement said no, and the pin makes any later change safe. The complexity baseline entry is renamed with unchanged numbers.
- Proof: exhaustive old-vs-new comparison for the rewrite; `make test` gcc and clang; file-size ratchet unchanged at 593 lines.
- Areas: `src/tokenizer/pretokenize.c`, `include/tokenizer/pretokenize.h`, `tests/test_pretokenize.c`, `tools/complexity_baseline.txt`, `docs/ai/decision-log.md`.

### 2026-11-21 — the behaviour/server flag group is table-driven
- What: `args_parse_behavior` (`src/cli/args_flags_behavior.c`) was one else-if chain over 36 flags (complexity 74, 151 lines, nesting 32). Flags without a value are `k_switch_flags` rows, pointer-valued flags `k_string_flags`, named-choice flags (`--ui-logo`, `--classifier`, `--web-ui`) `k_choice_flags` with their value lists and messages, numeric flags (`--quality-tolerance`, `--self-check-tokens`, `--port`) `k_range_flags`, and the flags with their own rules (`--chat-format`, `--simd`, `--act-quant`, `--log-format`, `--log-level`, `--cors-origin`) are small named handlers. One small function per kind walks its table. Messages, exit codes and the order of side effects are unchanged.
- Why: finding 20.a (decision Q3: table-driven flag parsing with parity tests). The function left the complexity baseline (389 -> 388).
- Proof: `tests/test_args_golden.c` compares every flag parsed alone and with 22 sample values (each alone and with a model) against `tests/fixtures/args_golden.txt`: result code, everything printed and a digest of the whole `CliArgs`. Its sample values missed most valid choices, so 61 targeted cases (every valid choice and range boundary of this group, plus two multi-flag sequences with a model) were added and the fixture extended from the old code first; the 4909 existing lines are unchanged and all 4970 cases pass after the refactor; `make test` gcc and clang; `e2e_cli_exit_status` passes.
- Areas: `src/cli/args_flags_behavior.c`, `tests/test_args_golden.c`, `tests/fixtures/args_golden.txt`.

### 2026-11-21 — chat request parser is table-driven; JSON scanner in its own file
- What: `chat_request_parse` reads each key through `parse_request_field`: scalar numbers and booleans from a table (`k_scalar_fields`: name, type, offset, set-mask bit; aliases are extra rows), the mcts object keys from `k_mcts_fields`, and the fields with their own shape (stop, watermark, mcts, chat_template, response_format, messages) through small parsers in `k_object_fields`. The code moved out of `json_parse.c` into `chat_request_parse.c`, and the scanning primitives (whitespace, strings, numbers, booleans, skip-value) into `json_scan.c` with `api/json_scan.h`; `json_parse.c` keeps the messages, init/free and the generic top-level field access.
- Why: finding 20.a; `chat_request_parse` was complexity 73, 165 lines, nesting 27 (now 12 / 23 / 2) and `json_parse.c` was 877 lines against a 837 baseline. Moved functions keep their old complexity numbers (renames in the baselines, nothing raised); `json_parse.c` leaves the file-size baseline (837 -> 330 lines).
- Proof: `tests/test_chat_request_golden.c` (66 request bodies: every key and alias, `null` for each, malformed and truncated bodies, escapes, nested unknown values, over-long templates, too many stops) serialises every parsed field and hashes it; the hashes were recorded from the old parser (ASan/UBSan clean) and the new parser matches all 66. Live chat output (stream, non-stream, stop, cache, best-of, errors, parallel, cancel) is identical to the original baseline binary; `make test` gcc and clang, TSan; JSON-mode, parallel/cancel, cross-site and vision (real encoder) e2e scripts pass.
- Areas: `src/api/{json_parse,json_scan,chat_request_parse}.c`, `include/api/json_scan.h`, `tests/test_chat_request_golden.c`, `CMakeLists.txt`, baselines.

### 2026-11-21 — server start and accept loop split into steps
- What: `api_server_start` calls `open_listen_socket`, `init_serving_state`, `start_listener` and `print_endpoints`; the accept loop calls `admit_connection` (client timeouts, the connection cap and its 503) and `spawn_connection`. Order of every side effect and every error code is unchanged.
- Why: findings 7.a / 20.a; `api_server_start` was complexity 17 / 72 lines and `listener_thread_fn` 11 / 58; both left the complexity baseline (391 -> 389).
- Proof: the startup banner is byte-identical to the baseline binary for three flag sets (default, metrics + CORS + API key, web UI off); starting on a taken port prints the same failure; `make test` gcc and clang (incl. the connection-cap and limits tests), TSan, `e2e_api_concurrency` and `e2e_cross_site_post`.
- Areas: `src/api/http_server.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — chat completion handler split into steps
- What: `http_handle_chat_completions` (`src/api/http_chat.c`) calls named helpers for the steps it used to inline: `chat_parse_body` (copy, parse, 500/400 replies), `chat_has_image` / `chat_vision_configured`, `chat_take_engine` (generation mutex, KV position 0, image through the vision pipeline), `chat_setup_prefix_cache` and `chat_init_stream`. The order of every side effect is unchanged.
- Why: finding 7.a; the handler was complexity 33 and 98 lines, now 22 and 56 (nesting 3 -> 1).
- Proof: against a build of the previous commit, 34 lines of normalised live output (non-stream, stream chunks, stop sequence, cache reuse twice, best-of, empty and malformed bodies, three parallel requests, cancel) are identical with and without `--parallel 2 --queue-size 4`; `e2e_vision_long_prompt` (real vision encoder, two image requests at once), `e2e_prompt_cache`, `e2e_parallel` (cancel), `e2e_json_mode` and `e2e_max_prompt_bytes` pass; `make test` gcc and clang, TSan.
- Areas: `src/api/http_chat.c`, `tools/complexity_baseline.txt`.

### 2026-11-21 — connection handling split out of http_server.c: gates and a route table
- What: `src/api/http_connection.c` (new, `api_handle_connection`) holds what `handle_connection` did: read and parse the request, run the gates, route, record the metric. The gates are one small function each (Host, API key, rate limit, cross-site POST) behind `pass_gates`; routing is a `k_routes` table of (method, path, handler) rows plus the web-UI fallback and the 404. `tools/check_openapi_routes.py` now reads that table (with a test that gate comparisons are not mistaken for routes).
- Why: finding 7.a (`http_server.c` over 500 lines; its `handle_connection` was complexity 54, 125 lines, nesting 16). `http_server.c` leaves the file-size baseline (577 -> under 500); the offender is gone from the complexity baseline (392 -> 391).
- Proof: against a build of the previous commit, 27 live requests per configuration (health, models, openapi, docs, metrics on/off, web UI on/off, 404s, CORS preflight, bad Host, API key, rate limit, cross-site POST, bad JSON, chat, cancel, update, watermark, config save) give identical status codes and bodies for three flag sets; the two bodies that carry per-run values (chat id/created, self-check timings) also differ between two runs of the same binary and match after normalising; `make test` gcc and clang, TSan; `e2e_cross_site_post`, `e2e_api_concurrency` and `e2e_log_format` pass.
- Areas: `src/api/http_connection.c`, `include/api/http_connection.h`, `src/api/http_server.c`, `CMakeLists.txt`, `tools/check_openapi_routes.py` and its test.

### 2026-11-21 — wide comments in small C files are wrapped to 100 columns
- What: 86 lines over 100 columns (628 -> 542) in 51 C and header files under 500 lines were re-wrapped by clang-format with `ReflowComments` switched on for this one pass (the project style keeps it off). Only comments and whitespace moved.
- Why: finding 23.c. Comment lines do not count toward the function-size ratchets and these files have no file-size entry, so wrapping them cannot trip those gates; the earlier attempt on `tools/bench/benchlib.py` did (wrapped code lines add lines).
- Proof: after stripping comments and whitespace, every one of the 51 files is token-identical to HEAD; compiled objects of the C files are byte-identical except two test files whose `__LINE__` values moved; `make check-format` (project style) accepts the result; `make test` gcc and clang; line-width baseline lowered to 542.
- Areas: 18 headers in `include/`, the rest `src/` and `tests/` C files.

### 2026-11-21 — the legacy dequantisers share one block walker
- What: Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_1 and Q2_0 in `src/core/gguf_quant.c` are now a per-format `*_block` decoder plus one `dequant_blocks` loop (and `zero_tail` for the formats that zero a partial last block); the arithmetic of each decoder is the old loop body, unchanged.
- Why: finding 45.b (the repeated block-loop skeleton; decision Q2 asked for bit-exact output). The duplication tool's number does not move (7.36%): those loops differed textually, so this is structural clarity, not a metric gain.
- Proof: `tests/test_gguf_dequant_golden.c` (32 assertions) passes on gcc and clang; its new tail cases (40 weights = one block + 8) were hashed from the old decoder and match: Q8_0 decodes the partial block, Q5_0/Q5_1/Q4_1/Q8_1/Q2_0 zero the rest, Q4_0 leaves it; SmolLM2 greedy text identical to the baseline and model load plus first token unchanged (median 0.716 s vs 0.735 s, 7 interleaved pairs).
- Areas: `src/core/gguf_quant.c`, `tests/test_gguf_dequant_golden.c`.

### 2026-11-21 — bit-exact reference test for every GGUF dequantiser
- What: `tests/test_gguf_dequant_golden.c` decodes 1024 weights per format (24 formats: F32, F16, BF16 and the legacy, K and IQ quants) from deterministic pseudo-random blocks and compares an FNV-1a hash of the output bytes with a stored one; `--print` lists the current hashes for a deliberate update.
- Why: finding 45.b made bit-exact references the prerequisite for merging the per-format block loops (decision Q2). The hashes agree between gcc and clang, debug and `-O3 -march=native`, so the check is stable across the CI compilers.
- Proof: passes on gcc and clang; a one-constant mutation of the Q4_0 decoder fails exactly the Q4_0 case.
- Areas: `tests/test_gguf_dequant_golden.c`.

### 2026-11-21 — one MoE-layer loader for DeepSeek-2 and Qwen3-MoE
- What: `gguf_ld_moe_layer` (in `gguf_load_util.c`) loads one MoE layer's F32 router and slices the stacked expert tensors into per-expert pointers, recording the layer's quant types; both architecture loaders call it instead of carrying the same ~45 lines. Error messages and behaviour are unchanged.
- Why: findings 1.g / 20.b (duplication, over-long functions): `weights_from_gguf_deepseek2` 134 -> 96 lines (complexity 26 -> 18), `weights_from_gguf_qwen3moe` 92 -> 54 lines (20 -> 12); duplicated source share 7.55% -> 7.36% (baseline was 7.84%).
- Proof: `make test` gcc and clang (the synthetic Qwen3-MoE loader test checks the per-expert strides through the helper); DeepSeek-V2-Lite (Q2_K) greedy text identical to the baseline binary.
- Areas: `src/runtime/{gguf_load_util,gguf_load_deepseek2,gguf_load_qwen3moe}.c`, `include/runtime/gguf_load_util.h`.

### 2026-11-21 — the embedding loader uses the shared dequantiser table
- What: `gguf_ld_dequant` (new, in `gguf_load_util.c`) is the table lookup behind `gguf_ld_tensor_to_f32`; the token-embedding loader in `gguf_loader.c` calls it instead of its own 6-case switch.
- Why: finding 8.a; the same seven formats were dispatched in two places.
- Proof: `tests/test_gguf_dequant_registry.c` now also covers the direct entry (236 assertions); `make test` gcc and clang; greedy text identical to the baseline binary on SmolLM2, BitNet and DeepSeek-V2-Lite.
- Areas: `src/runtime/{gguf_loader,gguf_load_util}.c`, `include/runtime/gguf_load_util.h`, `tests/test_gguf_dequant_registry.c`.

### 2026-11-21 — expert formats are a table; the per-row dot stays a switch
- What: `moe_experts.c` looks each expert weight format up in `k_expert_formats` (activation family, block size, block bytes) for row sizes and for `moe_experts_type_ok`, instead of two switches; the per-row dot in the innermost loop remains the original switch.
- Why: finding 8.a. A first version also put the dot kernels in the table (indirect call per row) and measured about 2.5% slower on Q4_K expert GEMVs (a microbenchmark of `moe_experts_forward`, 8 experts, 2048x1536, 4 threads, 7 x 200 calls, release flags; Q8_0 was neutral), so that part was reverted. With the cold lookups in a table and the switch back, old vs new is within noise (Q4_K 705-729 vs 692-725 us, Q8_0 1135-1248 vs 1161-1199 us).
- Proof: `tests/test_moe_experts.c` (927 assertions, incl. a truth table of `moe_experts_type_ok` over types 0..69 and widths that passes on the old and the new code, and the fused-vs-legacy comparison); `make test` gcc and clang, TSan.
- Areas: `src/transformer/moe_experts.c`, `tests/test_moe_experts.c`.

### 2026-11-21 — Q8_0-activation GEMV picks its kernel from a table
- What: `parallel_matmul_q8a` and `parallel_matmul_q8a_tokens` look the weight format up in `k_q8a_kernels` (type, block size, integer dot) once per call; the per-row worker loops call the resolved function instead of switching on the type for every row, and the two block-size switches are gone.
- Why: finding 8.a (kernel-dispatch switches become a registry; Q11). `parallel_matmul_q8a_tokens` leaves the complexity baseline (393 -> 392).
- Proof: new `tests/test_q8a_dispatch.c` (158 assertions) compares both entry points with the direct per-row dots bit for bit for Q5_0, Q5_1 and Q8_0, with and without a thread pool, and checks every other type is refused; it passes on the old and the new code; `make test` gcc and clang, TSan; SmolLM2 greedy text identical to the baseline binary and speed unchanged (median 84.7 vs 83.9 tok/s, 7 interleaved pairs).
- Areas: `src/math/q8_0_act.c`, `tests/test_q8a_dispatch.c`.

### 2026-11-21 — GGUF float conversion and byte counts come from tables
- What: `gguf_ld_tensor_to_f32` looks the tensor type up in a `k_dequant` table (one row per supported format) instead of a 24-case switch, and `gguf_ld_quant_bytes` derives the size from that table plus the public block sizes in `core/gguf_reader.c` instead of its own 24-case switch. A new format is one table row.
- Why: finding 8.a / decision Q11 (quant switches become registries). Two functions left the complexity baseline (395 -> 393). One deliberate fix: the old byte-count switch had no Q2_0 row and returned 0; it now returns the real size (34 bytes per 128 elements), which only matters for Q2_0 expert tensors.
- Proof: `tests/test_gguf_dequant_registry.c` (141 assertions) checks every type against the old switch kept as test data: byte counts equal (Q2_0 aside), the table's float output equals calling the type's own dequantiser on pseudo-random blocks, unsupported types still return NULL; `make test` gcc and clang; greedy text identical to the baseline binary on SmolLM2 (Q8_0), BitNet (I2_S) and DeepSeek-V2-Lite (Q2_K, expert strides).
- Areas: `src/runtime/gguf_load_util.c`, `tests/test_gguf_dequant_registry.c`.

### 2026-11-21 — remaining-statics classification brought up to date
- What: `docs/ai/decision-log.md` now counts 40 statics (3 impossible, 37 in six proposed exception groups) and states that no planned removals remain; the act-quant mode in `simd_dispatch.c` moved from "to remove" to a "kernel dispatch binding" group, because the dispatch function pointers it describes are process-wide by design.
- Why: keep the written conclusion true after the removals of this series; the owner's approval list in the Deviation approval log gained the sixth group.
- Areas: `docs/ai/decision-log.md`.

### 2026-11-21 — the distributed plan belongs to the RunState; calibration samples are a local
- What: `RunState.dist` points at the `--remote-layers` plan the state's forward pass follows (set by `session_distributed` on the main state); `dist_plan_set_active`/`dist_plan_active` and the static are gone. `forward`, `transformer_forward_batch`, `gen_session`, `spec_decode` and `/v1/config` read `s->dist`; `batch_scheduler_supported` takes the state. The calibration sample table in `tn_calibrate` is an automatic array (about 1.5 KB).
- Why: finding 14.f (planned removals); mutable statics 42 -> 40. `transformer_forward_multi_ex` documents that callers must not pass a distributed state (its only caller, the scheduler, checks).
- Proof: `make test` gcc and clang, TSan, release; a real coordinator plus a local worker (`--remote-layers 127.0.0.1:PORT@10-30`, worker `--layers 10-30`) generates identical text on the baseline and the new binary ("... Paris."); complexity ratchet only went down (396 -> 395).
- Areas: `include/distributed/dist_plan.h`, `src/distributed/dist_plan.c`, `include/runtime/run_state.h`, `src/transformer/{forward,gen_session}.c`, `src/speculative/spec_decode.c`, `src/api/{batch_scheduler,http_server,api_config_json}.c`, `src/cli/session_dist.c`, `src/runtime/calibration.c`, `tests/test_batch_scheduler.c`.

### 2026-11-21 — the OpenAPI document is joined per call, not cached
- What: `openapi_json()` returns a freshly joined, caller-owned copy of the two source halves; the static buffer and its `pthread_once` are gone. The route handler frees it; a test checks that two calls give separate identical copies.
- Why: finding 14.f (planned removal); the join happens on a rarely hit route, so a per-call allocation costs nothing. Mutable statics 43 -> 42.
- Proof: `make test` gcc and clang, TSan, release build; a live server serves `application/json` from `/openapi.json` (the document itself is unchanged by this commit).
- Areas: `include/api/openapi.h`, `src/api/{openapi,http_routes}.c`, `tests/test_openapi.c`.

### 2026-11-21 — the --image prompt buffer is part of the arguments
- What: `CliInput.vision_prompt[8192]` holds the prompt with the image part removed; the file-local static in `session_apply_runtime_options` is gone.
- Why: finding 14.f (planned removal); the buffer belongs to the run whose `prompt` points into it. Mutable statics 44 -> 43.
- Proof: `make test` gcc and clang, TSan; a CLI `--image` run with a real vision encoder and projector prints the same text as the baseline binary.
- Areas: `include/cli/args.h`, `src/cli/session_extras.c`.

### 2026-11-21 — request-ID counter lives in the server context
- What: `http_new_id` and `http_request_attach_id` draw from an `atomic_ulong` (`ApiContext.request_seq`) instead of a function-local mutex and counter.
- Why: finding 14.f (one of the planned removals); two server contexts no longer share a sequence, and the lock is gone. Mutable statics 46 -> 44.
- Proof: `make test` gcc and clang, TSan, release build; live server: 8 concurrent requests received 8 distinct `X-Request-ID` values and a client-supplied ID is echoed; the headers test uses its own counter.
- Areas: `include/api/{http_request,api_server}.h`, `src/api/{http_request,http_chat,http_server}.c`, `tests/test_http_headers.c`.

### 2026-11-21 — remaining process-wide state classified
- What: `docs/ai/decision-log.md` splits the 46 remaining mutable statics into impossible (signal-handler state, 3), planned removals (9) and four groups of proposed exceptions; the three signal-handler variables carry a comment saying why they stay file-scope. The exception groups are in the Deviation approval log for approval.
- Why: finding 14.f allows an allow-list only after a formal conclusion that removal is not possible; this is that conclusion, per group, instead of a silent baseline.
- Proof: comment-only code change; `make test` gcc and clang; statics ratchet unchanged at 46.
- Areas: `docs/ai/decision-log.md`, `src/cli/session_server.c`, `src/core/cpu_features.c`.

### 2026-11-20 — attention kernel settings live in each RunState
- What: `AttnConfig` (kernel, tile, parallel threshold; `include/core/attn_config.h`) is a field of `RunState`, defaulted at allocation. The attention code reads `s->attn`; the session applies `--attn-kernel/--attn-tile/--attn-parallel-min-ctx` to the main, draft, PRM and RAG-embedder states, batch-scheduler slots copy slot 0's, and `/v1/config` reports the served state's. The `attn_*_get()` accessors and the three file-scope variables are gone.
- Why: finding 14.f; mutable statics 49 -> 46. Two states in one process can now run different kernels. The type sits in `core/` so `run_state.h` does not include the transformer layer (the layer check caught that first).
- Proof: `make test` gcc and clang, TSan, release; output identical to the baseline binary for default, tiled, tiled with tile 16, parallel threshold 0 and 1, and a draft model with the tiled kernel; `/v1/config` attention fields and two concurrent requests with `--parallel 2` and the tiled kernel match; speed A/B median 84.2 vs 81.2 tok/s (new vs baseline, noise).
- Areas: `include/core/attn_config.h`, `include/transformer/attn_tiled.h`, `src/transformer/{attn_tiled,attention}.c`, `include/runtime/run_state.h`, `src/runtime/run_state.c`, `src/api/{batch_scheduler,api_config_json}.c`, `src/cli/session_extras.c`, `tests/test_{forward,cache_probe}.c`.

### 2026-11-20 — attention-kernel setup runs and logs once
- What: removed the second copy of the attention-kernel block in `session_apply_runtime_options`; added `tests/e2e_verbose_output.sh` and a CI step.
- Why: the copy came in with the `main()` split (commit 8c256a2) and made `--verbose` print `Attention: ...` twice; the baseline binary prints it once.
- Proof: the new e2e fails on the old code and passes on the fix; `make test` gcc and clang; complexity and size baselines unchanged or lower.
- Areas: `src/cli/session_extras.c`, `tests/e2e_verbose_output.sh`, `.github/workflows/ci.yml`, `docs/ai/mistakes.md`.

### 2026-11-20 — KV sizing options are passed to the code that uses them, not set globally
- What: `KVStrategyOptions` (--ctx-size, --kv-ram-fraction, --kv-type, --kv-offload) is built from the arguments by `args_fill_kv_options` and handed to `select_kv_strategy_ex`, `kv_strategy_print`, `kv_strategy_budget_tokens`, `run_state_alloc_ex`, `load_gguf_model`, `draft_model_load`, `prm_load` and the batch scheduler's slot allocation (`ServerConfig.kv` for the server). `kv_strategy_set_options`, `kv_strategy_kv_type` and `kv_strategy_offload_dir` are gone. The native-model KV sizing moved into `size_native_context`.
- Why: finding 14.f; the process-wide options static is removed (mutable statics 50 -> 49, baseline lowered). Anything allocated without options (the RAG embedder) now uses F32 in RAM instead of silently inheriting `--kv-type`. `start_parallel` also resets the whole `ApiParallel` on each start.
- Proof: `make test` gcc and clang, TSan, release build; greedy output and the `KV cache:` line identical to the baseline binary for default, `--kv-type i8|i4`, `--kv-offload`, both together, and `--ctx-size` with `--kv-ram-fraction`; two concurrent chat requests with `--parallel 2 --kv-type i8` answer identically. Complexity, file-size and statics baselines only went down.
- Areas: `include/kv_cache/kv_strategy.h`, `src/kv_cache/kv_strategy.c`, `src/runtime/{run_state,model_load}.c`, `src/speculative/draft_model.c`, `src/reasoning/prm.c`, `src/api/{batch_scheduler,http_server}.c`, `src/cli/{args,session_model,session_extras,session_server,main}.c`, `include/api/{server_config,batch_scheduler}.h`, tests that set or read the options.

### 2026-11-20 — config provenance is passed along, not published through globals
- What: `pz_config_prepare_argv` fills a caller-owned `PzLaunchConfig` (settings, merged argv, file path, `PzProvenance`) that `main` owns and frees; the provenance is copied through `CliServer.config_provenance` into `ServerConfig.provenance`, which `/v1/config` and `POST /v1/config/defaults` read. `pz_config_publish` and the `pz_config_active_*` functions are gone (`pz_provenance_source` replaces the lookup). `main` is split into `run` plus a small `main`.
- Why: finding 14.f; five process-wide statics (published config pointer, its path and flag, the merged settings, the argv owner) removed. Mutable statics 54 -> 50. Also drops two complexity-baseline entries (`main`, `pz_config_prepare_argv`) and shrinks two file-size entries; nothing was raised.
- Proof: `make test` gcc and clang, TSan, release build; new test asserts provenance points at the launch's own settings; live server compared with the baseline binary for file, env, flag and `--no-config` runs (identical `/v1/config` config block, identical saved file). Clang caught a missing include on the way (fixed).
- Areas: `include/config/pz_config.h`, `src/config/pz_config.c`, `include/cli/config_cmd.h`, `src/cli/{config_cmd,main,session_server}.c`, `include/cli/args.h`, `include/api/server_config.h`, `src/api/config_endpoint.c`, `tests/test_config_{cmd,endpoint}.c`.

### 2026-11-20 — physical-core count and the re-probe switch go through TnSysProbe
- What: the `/proc/cpuinfo` physical-core count (`tn_sys_physical_cores`, rewritten from one nesting-7 function into three small ones) and the `PZ_BW_REPROBE` switch (`tn_sys_env_flag`) moved from `src/runtime/hardware_profile.c` into `src/core/sys_probe.c`, taking the injectable probe table.
- Why: finding 11.a (inject TnSysProbe for hardware_profile.c). A test can now hand in a fake `/proc/cpuinfo` and environment; the old function also left the complexity baseline.
- Proof: new tests (hardware threads of one core count once, no ids -> 0, unreadable -> 0, env flag cases); on this machine the new function and an independent awk count both give 4; `make test` gcc and clang; complexity baseline 399 -> 398, no baseline raised.
- Areas: `include/core/sys_probe.h`, `src/core/sys_probe.c`, `src/runtime/hardware_profile.c`, `tests/test_sys_probe.c`.

### 2026-11-20 — config save lock and parallel-scheduler fields move into ApiContext
- What: `ApiContext` gets a `config_save_lock` (was a file-scope mutex in `config_endpoint.c`) and groups its four parallel-scheduler fields into `ApiParallel parallel` (25 -> 23 direct fields). The child-environment PATH entry in `cmd_exec.c` is a const array.
- Why: finding 14.f and the 25-field cap (10.b); two server contexts no longer share a save lock. Mutable statics 56 -> 54.
- Proof: `make test` gcc and clang, TSan, CMake build; field, complexity, file-size and statics ratchets pass without any baseline raised.
- Areas: `include/api/api_server.h`, `src/api/{http_server,http_chat,http_routes,api_config_json,config_endpoint}.c`, `src/agent/cmd_exec.c`, `tests/test_api_info.c`.

### 2026-11-20 — update check keeps its state in an UpdateService, not in globals
- What: the background release check (`src/update/update_service.c`, split out of `update_check.c`) works on a caller-owned `UpdateService` (mutex, options, last result, thread, fetch hook). The session owns one (`PzSession.update.svc`) and hands it to the HTTP server (`ApiContext.update`); `update_set_fetcher` became `update_service_set_fetcher`, and `update_check_with` takes the transport explicitly.
- Why: finding 14.f (no process-wide mutable state). Mutable statics 64 -> 56; two services in one process no longer share a result or a thread. The split also took `update_check` and `update_service_poll` under their recorded complexity and the file from 616 to 512 lines.
- Proof: `make test` gcc and clang, TSan, CMake build; new test with two independent services plus NULL and unconfigured ones; complexity (399), file-size (27 files) and bool-chain (113) baselines lowered, none raised.
- Areas: `src/update/update_check.c`, `src/update/update_service.c`, `include/update/update_check.h`, `src/api/{update_endpoint,http_server}.c`, `include/api/{api_server,update_endpoint}.h`, `include/cli/session.h`, `src/cli/session_{checks,run,server}.c`, `tests/test_update_check.c`, `CMakeLists.txt`.

### 2026-11-20 — setup wizard scratch buffers are locals, not statics
- What: the model list, model catalog buffers in `src/cli/config_cmd.c` are automatic variables; `cfg` and `owned` stay static (the returned argv points into them).
- Why: finding 14.f; the three statics only avoided stack size (about 60 KB total on the main thread). Mutable statics 67 -> 64, baseline tightened.
- Proof: `make test` gcc and clang pass; format, complexity (401) and statics ratchets pass.
- Areas: `src/cli/config_cmd.c`, `tools/mutable_statics_baseline.txt`.

### 2026-11-20 — CI check against disabled code
- What: `tools/check_dead_code.py` (with tests) fails on `#if 0` and on commented-out C statements in `src/`, `include/`, `tests/`; wired into the `ci.yml` lint steps.
- Why: finding 29.a; the tree has none today, so the baseline is zero and nothing can creep in. Vendored `stb_*` headers are skipped.
- Proof: unit tests including a real-tree run; the check reports 0 hits.
- Areas: `tools/check_dead_code.py`, `tools/test_check_dead_code.py`, `.github/workflows/ci.yml`.

### 2026-11-20 — ThreadSanitizer job also runs under clang
- What: the `tsan` job in `.github/workflows/security_audit.yml` is a gcc and clang matrix.
- Why: decision Q7 (22.c) asked for CC=clang in the TSan job; the two compilers instrument differently.
- Proof: `make test-tsan CC=clang` reports no races; the workflow parse test passes.
- Areas: `.github/workflows/security_audit.yml`.

### 2026-11-20 — structured logging: every diagnostic through `core/log.h`
- What: `include/core/log.h` + `src/core/log.c` (levels, text or JSON-line format, credential redaction, control-character escaping, one write per line); 262 `fprintf(stderr, ...)` call sites in 53 files became `TN_LOG_ERR/WRN/INF/DBG(component, ...)` (level and component chosen by a script from each message, reviewed), the non-TTY progress lines and 118 startup status `printf` lines became `TN_LOG_*` / `TN_OUT_INF` (stdout in text mode, JSON on stderr in JSON mode); `--log-format`, `--log-level` (args group, `--help`, `pz config` schema, golden args table regenerated); `--verbose` sets the debug level. Program output (generated text, banner, hardware table, `--help`, perplexity / plan / update results, the REPL, the agent) is untouched. Terminal-UI writes stay raw (in-place progress, live tok/s line, step-timing table) and are on the allow-list of `tools/check_raw_logging.py`.
- Why: diagnostics were ad-hoc printf / fprintf with no machine-readable form, no central redaction and no protection against a newline in a logged value.
- Proof: text mode is byte-identical: 23 CLI command lines (stdout, stderr, exit status) match the previous commit's output; `tests/test_log.c` (25 checks incl. eight threads x 200 lines without a torn one); `tests/e2e_log_format.sh` (9 checks on a real model: every stderr line is JSON, no status line on stdout in JSON mode, `--log-level`, a bad value refused, a server run with `--api-key ... --verbose` never writes the key); `tools/check_raw_logging.py` and the extended `tools/check_log_secrets.py` in CI. Baseline bumps from the conversion: 28 functions and 7 files grew by 1-3 lines each (wrapped calls; `tn_calibrate` by 16), 2 mutable statics (the logger's atomics).
- Areas: `src/core/log.c`, `include/core/log.h`, 55 files under `src/`, `include/core/debug.h`, `include/cli/arg_values.h`, `src/cli/args_flags_behavior.c`, `src/config/pz_config.c`, `tests/{test_log.c,e2e_log_format.sh}`, `tools/check_raw_logging.py`, `tools/*baseline.txt`, `tests/fixtures/args_golden.txt`.

### 2026-11-20 — unused LGPL kernel removed
- What: `src/math/ternary_matmul_lut_avx512bw.c` (LGPL-3.0-or-later, ported from lut_mm), its test, the Makefile/CMake/CI entries, `LICENSE-LGPL-3.0.txt` and its packaging in `install.sh`, the release workflow and `tools/test_install.sh` are removed; README, `NOTICE` and the SBOM now say MIT only (NOTICE keeps a short history). Done in two commits: the first added `LICENSE-GPL-3.0.txt` and the origin record, this one deletes the kernel and the licence files.
- Why: decision Q16 (benchmark-gated removal, with a compliance-closing commit first).
- Proof: nothing in `src/` called the kernel (`nm pz` held two symbols from it, none after). Interleaved A/B, BitNet 2B-4T, 4 threads, 5 runs each: before median 24.17 tok/s, after 24.70 (no regression); greedy output identical; binary 1.64 MB (was 1.66). Installer test 30/30, SBOM tests, root-file, suppression, changelog and CMake configure checks pass.
- Areas: `src/math/`, `tests/`, `Makefile`, `CMakeLists.txt`, `.github/workflows/`, `install.sh`, `tools/`, `NOTICE`, `README.md`, `CHANGELOG.md`.

### 2026-11-20 — coverage floor set to the measured baseline, with an upward ratchet
- What: `make coverage` without a model measured lines 55.5 %, branches 43.3 %, functions 62.2 % (the earlier floors were 50 / 35 from a 53.8 / 39.9 measurement). `tools/coverage_floor.txt` now holds 55 / 43, and `tools/check_coverage.py` also fails when coverage is more than 5 points above the floor ("raise it": the floor only goes up); the 5 points leave room for runners whose CPU lacks AVX-512/VNNI.
- Why: decision P2.A (measure the real baseline, lock it, one-way upward ratchet).
- Proof: 6 unit tests (including the stale-floor case) pass; the checker passes on the fresh tracefile.
- Areas: `tools/check_coverage.py`, `tools/test_check_coverage.py`, `tools/coverage_floor.txt`.

### 2026-11-20 — The agent's tag parser keeps its state in a `TiParser`
- What: `agent/tool_interceptor` buffered partial `<exec>` / `<think>` tags in two file-scope statics (an 8 KiB buffer and its position). The state is now a `TiParser` that the caller owns (`ti_init(&p)`, `ti_process_piece(&p, ...)`), so two agent loops can never mix their text; mutable statics in `src/`: 69 to 67. `tests/test_tool_interceptor.c` gained a test with two parsers fed interleaved pieces.
- Verified: `make test` green on gcc and clang; complexity, size and format checks pass (`run_agent_loop` stays at its recorded size).
- Why: decision 14.f (explicit context instead of globals where a context is possible; the remaining statics are caches, dispatch tables and thread-local scratch, listed in the baseline and tracked one by one).

### 2026-11-20 — One table for the GGUF tensor types
- What: the three per-type switches in `core/gguf_reader.c` (block bytes, weights per block, name; about 170 lines) are one table, `k_type_info` (type, name, block bytes, block elements); a new quantisation is one row. `gguf_type_block_bytes()` and `gguf_type_block_elems()` are public next to `gguf_type_name()`. The file is 494 lines (was over 500). `tests/test_gguf_type_info.c` pins all 71 type values (0..70) to what the old switches returned (captured from the old code before the change): block bytes, elements and names of every listed type, and the defaults (0 bytes, 1 element, "UNKNOWN") of every unlisted one.
- Verified: `make test` green on gcc and clang; greedy output identical on SmolLM2, BitNet and DeepSeek-V2-Lite; the shrink-only baselines fell again (401 complexity entries, 27 files over 500 lines).
- Not done: the dispatch switches in `runtime/gguf_load_util.c`, `math/q8_0_act.c` and `transformer/moe_experts.c` still map types to kernels; they follow one at a time.
- Why: decision 8.a / 8.c (convert quant switches to registries, keep closed-enum parser switches).

### 2026-11-20 — Tool to archive old benchmark results
- What: `tools/archive_benchmark_results.py` (unit-tested selection rule) splits the tracked files under `benchmark_results/`: the README and the latest published sweep (`h2h_20261118-053147Z_published-sweep` without its terminal screenshots) stay (257 files, 2.3 MB, under the 5 MB budget); the other 1,729 files (85 MB, 73 MB as `tar.gz`) are archived. `--list` shows the split, `--archive OUT.tar.gz` writes the archive and prints its SHA-256, `--remove` runs `git rm` on the archived files. Git history is not rewritten.
- Not done (needs a maintainer): attaching the archive to a GitHub release and then running `--remove`; the upload cannot be done from this session, and removing the files before the upload would lose them from the tree.
- Why: decision 3.a (archive historical raw logs and PNGs to GitHub Releases, keep the latest full run and charts in the tree).

### 2026-11-20 — One socket write path for the HTTP server
- What: `sse_stream.c` had its own `write_all` whose comment said it retried on EINTR but did not (an interrupted write looked like a disconnected client and ended a stream), and `http_chat.c` wrote the queue notice with a bare `write()`. Both now call `net_write_all()`, so `net_io.c` is the only file in `src/api/` that writes to a socket. `tools/check_socket_writes.py` (unit-tested, CI `changelog` job) fails on any other direct `write()`, `send()` or `fwrite()` there.
- Why: finding 11.c (handlers write straight to the socket; one writer function means a test can drive handlers through a pipe or socket pair and the short-write/EINTR handling lives in one place).

### 2026-11-20 — Nightly mutation smoke test
- What: `tools/mutation_smoke.py FILE TEST` flips one comparison or logical operator at a time in a source file (outside comments and strings), rebuilds the named unit test, runs it and counts the mutants the test notices; the file is always restored. The `nightly.yml` job `mutation-smoke` runs it on `top_p.c`, `cors.c` and `rate_limit.c` and writes the kill rates and the survivors to the job summary; it only reports and never blocks a pull request. First local runs: `top_p.c` 3/6 killed (the survivors are boundary `>=` mutants worth a test), `rate_limit.c` 2/6 (the survivors are equivalent mutants on the clock check). The pure parts (finding sites, flipping an operator) have unit tests.
- Why: decision 39.d (mutation testing after merge, in the nightly workflow, not blocking).

### 2026-11-20 — Ratchet on lines over 100 columns
- What: `tools/check_line_width.py` (unit-tested, CI `changelog` job) counts source lines over 100 columns per tracked file (C, C++, headers, Python, TypeScript, Svelte, shell; generated, vendored and benchmark-result files skipped). 629 lines in 174 files are recorded in `tools/line_width_baseline.txt`; a file may not go above its count and a new file starts at zero. clang-format and ruff already keep code within 100 columns, so the residue is comments, long strings and markup they cannot wrap (the finding counted 703).
- Why: decision 23.c (machine-enforced column limit; no reflow of the existing lines).

### 2026-11-20 — Casing is machine-checked; the session handle is `ses`, not `S`
- What: new `.clang-tidy` with `readability-identifier-naming` (functions, variables and parameters snake_case, macros and enum constants UPPER_CASE, an UPPER_CASE or fully lower-case constant is accepted; single-capital math names A, B, C, D, H, L, P, S, Dv, Srow are the explicit allow-list for the SSM, LoRA and attention code). `tools/check_clang_tidy.sh` runs it with the other checks, so the same ratchet (baseline 193, may only fall) fails a new casing violation. Ruff gains `N802`, `N803`, `N806` (the two reference-model scripts that use the papers' capital tensor names are exempted with their reason in `ruff.toml`). The one-letter session handle `S` of the CLI (`PzSession *S`, about 390 uses in `main.c` and `session_*.c`) became `ses`; two odd names (`_i`, `kh_`) were renamed. No function or file grew past its recorded size.
- Verified: `make test` green on gcc and clang, format check, clang-tidy ratchet, ruff, tool unit tests; greedy output unchanged.
- Why: decision 29.a / 27.a (add casing lint configs even though the status is PASS; minimum identifier length 3 with an explicit allow-list).

### 2026-11-20 — Ratchet on long boolean conditions
- What: `tools/check_bool_chains.py` (unit-tested, CI `changelog` job) counts `if` / `while` conditions in `src/` with four or more operands (three or more top-level `&&` / `||`, comments and string literals ignored). 114 conditions in 65 files are recorded in `tools/bool_chains_baseline.txt`; a file may not go above its count and a new file starts at zero, so the list only shrinks. The decision counts NULL-guard chains as violations; they are burned down by naming the predicate or moving it into a helper.
- Why: decision 2.c (no blanket exemption for NULL-guard chains; refactor with tests).

### 2026-11-20 — One shared system probe for the CPU model and the cache directory
- What: `core/sys_probe.c` (`TnSysProbe`: `getenv` and `fopen` behind a table, real by default) holds `tn_sys_cpu_model()` and `tn_sys_cache_dir()`. The two copies of the `/proc/cpuinfo` "model name" reader (`bw_cache.c`, `calibration.c`) and the environment lookup of the bandwidth cache path now call it; `tests/test_sys_probe.c` drives them with a fake environment and a fake `/proc/cpuinfo`, no real machine involved (model name, empty and short-buffer cases, `PZ_CACHE_DIR` / `XDG_CACHE_HOME` / `HOME` precedence). Also dropped includes that the earlier splits left unused in `attention.c` and `mla_attention.c`.
- Not done: `hardware_profile.c` still calls `sysconf`, `/proc/meminfo` and `popen` directly; the other lookups move behind the probe one at a time.
- Why: decision 11.a (inject a system probe into the hardware files; `sha256.c` and `text_file.c` stay as plain file-I/O utilities).

### 2026-11-20 — `simd_dispatch.h` split into core, vector and pre-quantised parts
- What: the one extern table is three headers: `math/simd_core_ops.h` (ternary matmul, packed matmul, unpack, RMSNorm, softmax), `math/simd_vec_ops.h` (element-wise kernels, SAXPY, the int4 KV rows and the INT8/INT4 classifier rows) and `math/simd_preq_ops.h` (the pre-quantised ternary path and `tn_simd_ternary_preq`). `simd_dispatch.h` keeps `tn_simd_init`, the backend name and the activation-numerics API and includes all three, so existing code is unchanged; 28 files under `src/` that use only some kernels now include only those headers. The dispatch pointers themselves are the same objects with the same names, so nothing changes at run time (no extra indirection).
- Verified: `make test` green on gcc and clang, `make dist` + `check_dist_isa`, include-layer, ISA-guard and header-guard checks, greedy output identical on SmolLM2, BitNet and DeepSeek-V2-Lite.
- Why: decision 10.d (split the dispatch header into narrow parts; the hot-path cost was checked by keeping the pointer table unchanged).

### 2026-11-20 — Functions back at or below their pre-grouping size
- What: the 22 functions and 4 files that the struct grouping had made 1-8 lines longer (longer member paths wrap at 100 columns) are back at or below their recorded size, with the baselines re-recorded at the real, lower values (complexity 405 entries, 28 files over 500 lines). Done by extraction, not by raising a baseline: `attention_project_qkv` / `attention_project_qkv_rows` (`attention_proj.c`), `project_qkv` (Qwen3-MoE), `mla_kq_scale`, `alloc_quantized_kv` and `run_kv_store_complete`, `alloc_dense_arrays` / `alloc_arch_arrays`, `load_layer_norm`, `check_lossy_head`, `load_lora`, `plan_layers`, `announce_act_quant`, `selfcheck_json`, `toggle_mode`, and for the image upload `write_image_temp_file` and `run_vision_for_message` (the vision fix keeps complexity 11 and its original size). The norm fields of `WeightsAttn` / `WeightsFfn` lost their redundant prefixes (`attn.norm`, `ffn.sub_norm`). Dead code removed on the way: two unused locals in the Qwen3.5 loader.
- Verified: `make test` green on gcc and clang, CMake build, format check, tool unit tests; greedy output identical to the previous build on SmolLM2, BitNet and DeepSeek-V2-Lite, interleaved tokens/s within noise on SmolLM2 and BitNet; the REPL toggles, `POST /v1/selfcheck` and `tests/e2e_vision_long_prompt.sh` (15,000-character message with an image, two concurrent image requests) give the same results as before.
- Why: Open decisions #14 (no baseline bump: extract helpers so every function stays at or below its original entry).

### 2026-11-20 — Nesting depth 3 joins the complexity ratchet
- What: `tools/check_complexity.py` also reads lizard's nesting depth (`-Ens`). A function over complexity 10, 100 lines or nesting 3 must be listed in `tools/complexity_baseline.txt` (now `key complexity lines nesting`, 409 entries, 41 of them new because of nesting only); a listed function may not grow in any of the three numbers; a new one fails. `tools/test_check_complexity.py` covers the nesting case.
- Why: decision Q3 / 20.c (nesting limit 3 enforced through lizard, existing offenders grandfathered).

### 2026-11-20 — Docstrings on every Python function, enforced
- What: all 172 missing public docstrings (modules, classes, methods, unit tests) were added; test methods get a sentence derived from their name. Ruff now selects `D100`-`D107` for every Python file, and `tools/check_docstrings.py` counts every `def` in `tools/` (private helpers, nested functions and tests included; dunder methods excepted), baseline 0. `tools/bench/test_bench.py` (507 lines) was split: the gate tests are in `test_bench_gate.py`, run by the same CI step. The text-mode `open()` calls already pass `encoding` (ruff `PLW1514` has been on since the Python hygiene commit), so the Windows-encoding half of the finding needed no change.
- Why: decision Q20 (docstrings for private helpers and tests too).

### 2026-11-20 — Duplicated-code ratchet
- What: `tools/check_duplication.py` (unit-tested, CI `changelog` job) normalises each source file (comments, blank and brace-only lines dropped), slides a 6-line window over it and counts the lines covered by a window that occurs elsewhere. Measured now: `src/` 8.02 % (the figure the finding quoted was 8.17 %), `webui/src` 16.77 %. Both are recorded in `tools/duplication_baseline.txt`; a higher share fails, and a share that fell by more than half a point fails until `--update` records it, so the number only goes down.
- Why: decision 41.e / 1.g / 45.c (blocking ratchet on duplication, existing debt grandfathered and burned down).

### 2026-11-20 — One shared table for the one-character string escapes
- What: `core/escape.c` (`tn_escape_simple`: `\" \\ \n \t \r \b \f`) replaces the two hand-written switches in `src/api/json_parse.c` (which keeps `\/` and `\uXXXX`) and `src/config/pz_config.c`. The two grammars stay separate (JSON and TOML differ), only the shared letters are one function. The config reader now also accepts `\r`, `\b` and `\f`, which TOML basic strings define; an unknown escape is still refused. `tests/test_escape.c` covers the table, JSON decoding and the TOML reader.
- Verified: `make test` green on gcc and clang, CMake build, complexity / size / include-layer ratchets.
- Why: decision 1.c (merge the shared escape-decoding helper; keep the two parsers separate and documented).

### 2026-11-20 — Added Markdown lines wrap at 80 columns
- What: `tools/check_md_width.py` (unit-tested, CI `changelog` job, full-history checkout) fails when a Markdown line a change adds is wider than 80 columns; existing text is left alone. Exempt: tables, headings, lines with a URL, link or HTML tag, fenced code, and the append-only logs (`CHANGELOG.md`, `docs/ai/change-trace.md`, `mistakes.md`, `decision-log.md`, `todo-register.md`). The 102 prose lines this branch had added to 15 other Markdown files were re-wrapped at 80 columns (text unchanged, `sync_ai_adapters.py --check` and the fence check still pass).
- Why: decision 30.c (80-column limit going forward on new and edited prose, no reflow of the existing 14k lines).

### 2026-11-20 — `--max-prompt-bytes`: one configurable cap on prompt size
- What: new flag `--max-prompt-bytes <N>` (default 1048576, 0 = no cap, max 1 GiB; `pz config set max-prompt-bytes`, `PZ_MAX_PROMPT_BYTES`, reported as `features.max_prompt_bytes` by `GET /v1/config`). `chat_request_acceptable()` in `http_chat.c` answers a request whose message text is longer than the cap with `400` naming the flag (it also holds the old empty-messages check). Together with the per-request buffer for image messages this replaces the old silent 8 KiB cut. The limit flags (queue size/timeout, rate, client timeout, connections, prompt bytes) are a table in the new `args_flags_limits.c`, reached from `args_parse_serving`; the settings schema moved out of `pz_config.c` into `pz_config_schema.c` (the file was over its size entry); `features_limits()` and `configure_limits()` keep the long functions at their recorded size. `tests/test_args_golden.c` and `tools/check_help_flags.py` also read table-style flags; the golden table was regenerated for the new field (4909 cases).
- Verified: `make test` green on gcc and clang; `tests/e2e_max_prompt_bytes.sh` (cap 200: 100 characters answered, 300 refused with 400 and the flag name; cap 0: 300 answered; `/v1/config` reports the value; added to the CI golden job); unit test of the flag's range checks; complexity, file-size, help-flag, struct and unit-test ratchets pass.
- Why: Open decisions #1 (user default: dynamic buffer plus a configurable safety cap with a clean error).

### 2026-11-20 — CI workflow fixes: Node pinned, invalid YAML repaired
- What: the `webui` job in `ci.yml` had a step name containing `: ` in a plain YAML scalar, so GitHub could not parse the whole workflow; the name is reworded. The job now runs `actions/setup-node` pinned to the v7.1.0 commit (949feb24...) with Node 22, the version the committed bundle is built with. New `tools/test_workflows_parse.py` (run in the `changelog` job) parses every YAML file under `.github/`.
- Why: Open decisions #4 (Node pin) and a workflow that could never have run.

### 2026-11-20 — `TransformerWeights` grouped into nine sub-structs; struct-width baseline empty
- What: `TransformerWeights` (88 direct fields) keeps the embedding tables, `rms_final_weight`, `layers_are_ternary` and `mamba` (5 direct members) and holds the rest as `attn` (`WeightsAttn`: wq..wo, scales, biases, per-layer types, input and sub norms), `ffn` (`WeightsFfn`), `cls` (`WeightsCls`: the BF16, ternary, INT8, INT4 and zero-copy quantized classifier), `moe` (`WeightsMoe`: gate and routed experts), `shared` (`WeightsShared`), `expert_quant` (`WeightsExpertQuant`), `mla` (`WeightsMla`), `q35` (`WeightsQwen35`) and `qwen3moe` (`WeightsQwen3Moe`); none has more than 17 fields. The `moe_`/`mla_`/`q35_`/`qwen3moe_`/`wcls_` prefixes became the group name (`w->attn.wq`, `w->cls.i8`, `w->moe.gate_w`, `w->mla.has_quant`). 1,327 uses in `src/` and the tests were rewritten from compiler errors. `tools/struct_fields_baseline.txt` is now empty: no struct in the repository has more than 25 direct fields. Six functions grew by 1-6 lines (longer paths wrap); their complexity entries were re-recorded.
- Verified: `make test` green on gcc and clang, `make debug` on both, `make dist` + `check_dist_isa`, CMake build; the previous and new builds print identical text for greedy generation on SmolLM2 (default, `--kv-type i8/i4`, `--classifier int8/int4`, `--act-quant float`), BitNet and DeepSeek-V2-Lite, identical perplexity on SmolLM2 and BitNet, and the same self-check result; interleaved A/B medians (before/after): SmolLM2 55.4/56.1, BitNet 18.9/18.8, DeepSeek-V2-Lite 1.21/1.16 tok/s, within noise.
- Also fixed on the way: `tools/bench_full.c` did not compile (`weights_map` gained a `MoEConfig` argument earlier) and `make build/tools/bench_full` did not link (C++ chat-template objects without `-lstdc++`); it builds again.
- Why: decision Q3 / 10.b (20-25 direct fields per struct).

### 2026-11-20 — `RunState` architecture and KV-storage state grouped
- What: `RunState` (39 direct fields) keeps the activation buffers, the generic KV cache, `rope_freq`, position and sliding-window state, `active_lora`, `mamba` and `kv_committed` (17 direct members) and moves the rest into four sub-structs: `mla` (`RunMla`: k_rope_cache, mla_rope_freq), `q35` (`RunQwen35`: key_cache, value_cache, conv_state, recur_state, rope_freq, scratch), `qwen3moe` (`RunQwen3Moe`: key_cache, value_cache, rope_freq, scratch) and `kvs` (`RunKvStore`: type, row_bytes, row_scales, key_cache_q, value_cache_q, key_scale, value_scale, offload_base, offload_bytes). The `q35_`/`qwen3moe_`/`kv_` prefixes became the group name (`s->q35.key_cache`, `s->kvs.type`). 204 uses rewritten from compiler errors; comments that named the old fields were updated. It leaves `tools/struct_fields_baseline.txt` (1 struct remains: `TransformerWeights`). Four functions grew by 1-3 lines (longer paths wrap); their complexity entries were re-recorded.
- Verified: `make test` green on gcc and clang, `make debug`, `make dist` + `check_dist_isa`; greedy output identical to the previous build on SmolLM2 (default, `--kv-type i8`, `--kv-type i4`, `--kv-offload`, a 64-token context), BitNet and DeepSeek-V2-Lite (MLA); interleaved A/B medians before/after: SmolLM2 56.6/60.5, BitNet 19.7/18.9, DeepSeek-V2-Lite 1.19/1.26 tok/s, within noise (offsets are compile-time constants). The Qwen3.5 / Qwen3-MoE / Mamba members are covered by the unit tests and the compiler only (no such model is available here).
- Why: decision Q3 / 10.b (20-25 direct fields per struct; hot-path structs need an A/B).

### 2026-11-20 — `GenSession` grouped into five sub-structs
- What: `GenSession` (41 direct fields) is `model` (`GenModel`: cfg, w, s, mc, tok, tp), `req` (`GenRequest`: gp, callback, sampler and watermark settings, max_tokens, json_mode, chat_stops), `prompt` (`GenPrompt`: tokens, offset, prefix and prompt caches), `sampling` (`GenSampling`: stop matcher, JSON automaton, RNG, history, log-probability sums) and `progress` (`GenProgress`: step counters, finish reason, timing, started/done). 246 uses in `src/transformer`, `src/api`, `src/cli` and the tests were rewritten from compiler errors. It leaves `tools/struct_fields_baseline.txt` (2 structs remain: `TransformerWeights`, `RunState`). Five functions in `gen_session.c` grew by 1-8 lines because the longer paths wrap; their complexity entries were re-recorded (complexity unchanged).
- Verified: `make test` green on gcc and clang; greedy output identical to the previous build on SmolLM2 and BitNet; interleaved A/B (5 runs each, 64 tokens, 4 threads): SmolLM2 59.2 (before) vs 64.4 (after) tok/s, BitNet 19.1 vs 19.8 tok/s medians, i.e. within noise (the field offsets are compile-time constants).
- Why: decision Q3 / 10.b (20-25 direct fields per struct; hot-path structs need an A/B).

### 2026-11-20 — `MoEConfig` MLA dimensions grouped
- What: `MoEConfig` (26 direct fields) now holds the five MLA dimensions as `mla` (`MlaDims`: `enabled`, `kv_lora_rank`, `qk_nope_head_dim`, `qk_rope_head_dim`, `v_head_dim`), 22 direct fields; 60 uses rewritten from compiler errors (`cfg->has_mla` became `cfg->mla.enabled`). It leaves `tools/struct_fields_baseline.txt` (3 structs remain: `TransformerWeights`, `GenSession`, `RunState`). `weights_map` grew by 2 lines (longer paths wrap); its complexity entry was re-recorded.
- Verified: `make test` green on gcc and clang; DeepSeek-V2-Lite Q2_K (MLA + MoE) generates the same text as the previous build (greedy, 12 tokens; only the version string and free-RAM lines differ).
- Why: decision Q3 / 10.c (20-25 direct fields per struct).

### 2026-11-20 — `ChatRequest` grouped into four sub-structs
- What: `ChatRequest` (27 direct fields) is `model`, `messages`, `num_messages`, `set_mask`, `cache_prompt`, `chat_template` plus `sampling` (`ChatSampling`, 9), `output` (`ChatOutput`, 6: max_tokens, stream, json_mode, ignore_eos, stop, n_stop), `watermark` (`ChatWatermark`, 4: enabled, key, gamma, delta) and `search` (`ChatSearch`: best_of, mcts). 70 uses in `src/api` and the tests were rewritten from compiler errors. It leaves `tools/struct_fields_baseline.txt` (4 structs remain: `TransformerWeights`, `GenSession`, `RunState`, `MoEConfig`).
- Verified: `make test` green on gcc and clang; the live server returns byte-identical replies (ids and timestamps removed) to the previous build for 13 request shapes: greedy, temperature/top_p/top_k/min_p/seed, the three penalties with `penalty_last_n`, `stop` as list and string, watermark, `best_of`, `mcts`, `json_object`, `ignore_eos` + `cache_prompt:false`, a request `chat_template`, `stream:true` and an invalid `temperature`.
- Also fixed on the way: an unused helper left behind in `grammar_json.c` (clang `-Wunused-function`), and a UBSan report in the INT4 classifier kernel (`buf + 0` on a NULL buffer when the row has no full block; now `block_sums_after`).
- Why: decision Q3 / 10.c (20-25 direct fields per struct).

### 2026-11-20 — `ServerConfig` grouped into seven sub-structs
- What: `ServerConfig` (34 direct fields) is `cors`, `auth`, `metrics`, `ui`, `vision`, `cache`, `limits`, `chat`, `numerics`, `search`, `gen_defaults`, `model_id` (`ServerUi`, `ServerVision`, `ServerCache`, `ServerLimits`, `ServerChat`, `ServerNumerics`, `ServerSearch`; none over 8 fields). 149 uses in `src/api`, `src/cli` and the tests were rewritten from compiler errors. It is removed from `tools/struct_fields_baseline.txt` (5 structs remain). Five functions grew by 1-3 lines because the longer member paths wrap; their complexity-baseline entries were re-recorded once.
- Verified: `make test` green on gcc and clang; `GET /v1/config` byte-identical to the previous build for default flags, `--parallel/--queue-size/--rate-limit` and `--mcts-max/--best-of-max/--max-connections/--queue-timeout/--api-key/--parallel-batch/--metrics` (only the free-RAM-derived `kv_budget_tokens` varies between any two runs).
- Why: decision Q3 / 10.c (20-25 direct fields per struct).

### 2026-11-20 — `CliArgs` grouped into ten sub-structs, struct-width ratchet
- What: `CliArgs` (109 direct fields) is ten cohesive structs (`input`, `sampling`, `eval`, `perf`, `update`, `server`, `output`, `search`, `watermark`, `dist`; none over 21 fields); all 537 uses in `src/cli`, `src/multimodal`, `include/api` and the tests were rewritten from compiler errors (`args->port` to `args->server.port`), the one field named like its group became `watermark.enabled`, and the 90-line default block of `parse_args` became one small function per group. `tools/check_struct_fields.py` (unit-tested, in CI) fails on a new struct over 25 fields and on growth of a listed one; 6 structs are recorded (`TransformerWeights` 88, `GenSession` 41, `RunState` 39, `ServerConfig` 34, `ChatRequest` 27, `MoEConfig` 26). Seven CLI functions grew by 1-3 lines because the longer member paths wrap; their complexity-baseline entries were re-recorded once.
- Why: decision Q3 / 5.a (20-25 direct fields per struct, decompose `CliArgs` by functional domain).
- Proof: `tests/test_args_golden.c` now digests the struct field by field (name order), so it no longer depends on layout; its golden table was regenerated from the previous commit's flat struct (built with `-DARGS_FLAT_LAYOUT`) and the grouped struct reproduces all 4864 cases (exit code, every printed byte and every field value, defaults included). `make test CC=gcc` and `CC=clang` (ASan + UBSan), `make debug`, format and all ratchets pass.
- Areas: `include/cli/args.h`, `src/cli/*`, `src/multimodal/vision_pipeline.c`, `include/api/server_config.h`, `tests/test_args*.c`, `tests/fixtures/args_golden.txt`, `tools/check_struct_fields.py`, `tools/struct_fields_baseline.txt`, `.github/workflows/ci.yml`.

### 2026-11-20 — `SettingsPanel.svelte` split into section components
- What: the 372-line settings component is 115 lines: `SamplingSection`, `TreeSearchSection`, `RepetitionSection`, `OutputSection`, `WatermarkSection`, `TemplateSection` and `ServerDefaultsSection` (which owns the save-as-server-defaults logic) each hold one group of controls and the code only that group uses; the panel lays them out and keeps the system prompt and the Updates section. Each component carries only the CSS rules its own markup uses (Svelte scopes styles per component, so a shared sheet would have restyled the unrelated `AccuracyCheck`, `PromptCacheStatus` and `UpdateStatus` children).
- Why: decision Q3 / 7.g (split into cohesive section sub-components, Svelte best practice).
- Proof: in Chromium against the real SmolLM2 model, the full Settings panel (scroll height removed) is pixel-identical to the previous bundle except the 92x10 px build-version string in the Updates section; page text of the Settings and Watermark panels, the streamed reply, and a settings round trip (untick Random seed, tick JSON mode, edit a field, reload, Reset: same stored overrides, same visible fields) are identical; `svelte-check` 0 errors / 0 warnings, ESLint, Prettier and 15 unit tests pass.
- Areas: `webui/src/lib/{SettingsPanel,*Section}.svelte`, `webui/src/lib/types.ts`, `src/api/webui_bundle_generated.c`.

### 2026-11-20 — Web UI moves to TypeScript
- What: `webui/src` is TypeScript: `main.ts`, `lib/{api,settings,update,markdown,safeUrl}.ts`, new `lib/types.ts` (the server's JSON shapes) and `lib/errors.ts`; the 12 Svelte components use `<script lang="ts">` with typed props and handlers. `tsconfig.json` is `strict`; `svelte.config.js` enables Vite's TypeScript preprocessing; ESLint uses typescript-eslint; `npm test` compiles `markdown.ts` and `safeUrl.ts` with `tsc` (output in the ignored `.test-build/`) and runs `node --test` on the result, so it works on any Node version. typescript 5.6.3 and typescript-eslint 8.14.0 are pinned.
- Why: decision Q20 (TypeScript migration of the web UI).
- Proof: `svelte-check` 0 errors / 0 warnings over 93 files, `tsc --noEmit`, ESLint and Prettier clean, the 15 unit tests pass. The built JS bundle is not byte-identical (93.54 to 93.89 kB; `errorText` replaces `e.message ?? String(e)` in nine places and the type guards add a few checks), which Q20 allows when the behavior is checked: in Chromium against the real SmolLM2 model the old and new bundle (both built into `pz` from the same commit) produce the same page text for the Settings and Watermark panels and the same streamed reply, no console errors, and pixel-identical screenshots of the settings and chat views. `src/api/webui_bundle_generated.c` is regenerated.
- Areas: `webui/**`, `src/api/webui_bundle_generated.c`, `.gitignore`, `.github/workflows/ci.yml`, `docs/ai/engineering-rules.md`.

### 2026-11-20 — complexity ratchet also covers the Python scripts
- What: `tools/check_complexity.py` now measures `tools/` and `tests/` (Python and C) as well as `src/`; 78 existing offenders there (mostly the bench `main()` functions, `make_screenshot`, `run_matrix`) are recorded in `tools/complexity_baseline.txt` (292 to 370 functions, recorded once) and may only shrink.
- Why: decision Q3 sets 100 lines / complexity 10 for every language; the gate only looked at the engine.
- Areas: `tools/check_complexity.py`, `tools/complexity_baseline.txt`, `docs/ai/engineering-rules.md`, `.github/workflows/ci.yml`.

### 2026-11-20 — Python type ratchet (`mypy --strict`) and complexity limit set to 10
- What: `tools/check_py_types.py` (unit tests in `tools/test_check_py_types.py`, config in `mypy.ini`) runs `mypy --strict` over every tracked `.py` file outside `benchmark_results/`; a file passes, or it is listed with its error count in `tools/py_types_baseline.txt` (59 files at the start, none left after the typing batches that followed), and the list may only shrink. The 20 gate scripts (`tools/check_*.py`, `tools/changelog.py`) are fully annotated; `changelog.py` now passes entries as an `Entry` dataclass instead of positional lists. The complexity gate limit moves from 15 to the decided 10 (baseline 170 to 292 functions, recorded once).
- Why: decisions Q3 (complexity 10) and Q20 (mypy `--strict` across all scripts); the gate keeps every file that is typed from losing its types.
- Proof: `mypy --strict` clean on the 20 files; `python3 -m unittest discover -s tools` 97 tests pass; `check_changelog`, `check_file_sizes` and the complexity gate give the same results as before apart from the lower limit.
- Areas: `tools/check_py_types.py`, `tools/test_check_py_types.py`, `tools/py_types_baseline.txt`, `mypy.ini`, `tools/check_*.py`, `tools/changelog.py`, `tools/check_complexity.py`, `tools/complexity_baseline.txt`, `.github/workflows/ci.yml`, `docs/ai/engineering-rules.md`.

### 2026-11-20 — complexity ratchet in CI
- What: `tools/check_complexity.py` (lizard 1.26.1; unit tests in `tools/test_check_complexity.py`) fails on a function in `src/` over complexity 15 or 100 lines unless it is in `tools/complexity_baseline.txt`, and on growth of a listed one; a CI step installs lizard and runs it. 170 existing offenders are recorded (largest first in `--update` output), the list may only shrink.
- Why: the limits in `engineering-rules.md` had no gate, so the splits in this series could be undone by the next large function.
- Areas: `tools/check_complexity.py`, `tools/test_check_complexity.py`, `tools/complexity_baseline.txt`, `.github/workflows/ci.yml`, `docs/ai/engineering-rules.md`.

### 2026-11-20 — `json_grammar_step` (289 lines, repeated if-chains) rebuilt from small state helpers
- What: the 37-state JSON pushdown automaton keeps its single `switch`, but each case is one short expression over helpers (`in_string`, `after_backslash`, `hex_digit`, `literal_byte`, `start_value`, `number_continues`, `set`); the two copies of the string escape machine (object key, string value) share the helpers. 289 to 117 lines.
- Why: the key and value string states, the three literal families and the number states each repeated the same if-chains.
- Proof: a differential harness (previous object with renamed symbols) compares every (state x byte 0-255 x root / non-root x four stack depths x three stack shapes) single step, the stack-overflow edge for every state and byte, 1.5 million random byte sequences over a JSON-biased alphabet and six documents (valid and invalid): 2,351,073 steps, 0 mismatches in state, stack pointer, stack contents and `finalize`. It caught one bug in a first draft (a `close_value()` argument evaluated eagerly popped the stack on every string byte). Speed: 3.0 vs 2.8 ns per byte (+4-9%), about 0.03 ms per generated token in JSON mode; JSON-mode generation on SmolLM2 66 vs 66 tok/s over three runs. `test_grammar_json` 71/71, `test_fsm`, `test_sampling`, `e2e_json_mode` 17/17 pass.
- Areas: `src/sampling/grammar_json.c`.

### 2026-11-20 — `speculative_generate_with_callback` (209 lines) split into phases; `--seed` honoured
- What: a `SpecRun` struct and `spec_supported`, `encode_prompt`, `round_buffers_alloc/free`, `prefill`, `draft_phase`, `verify_phase`, `accept_phase`, `emit_round`, `commit_round`; the function is the 76-line loop over them. New `seed` parameter on both entry points (negative = clock), passed from `--seed` in the CLI and REPL.
- Why: draft, verify, accept, emit and commit were one 200-line loop body; the seed was never passed in.
- Proof: a differential harness runs the previous and the new function on SmolLM2 as both verifier and draft (previous object with renamed symbols, clock pinned so seeds match) over 9 cases (temperature 0 to 1.2, speculative length 2 to 8, empty and one-token prompts, chat template): identical text in every case; `test_speculative` 20/20 (the new seed test fails on the old code); speed `[spec-gen]` 38.9-39.3 tok/s against 36.8 on the baseline binary.
- Areas: `src/speculative/spec_decode.c`, `include/speculative/spec_decode.h`, `src/cli/{repl,session_run}.c`, `tests/test_speculative.c`.

### 2026-11-20 — `tokenizer_load_from_gguf` (178 lines) split into one function per step
- What: `read_vocab`, `read_spm_scores`, `read_bpe_merges` (with `apply_merge`), `read_chat_template`, `read_bos_eos`, `collect_special_tokens` (with `grow_special_arrays`) and the 40-line loader that calls them in the original order.
- Why: one function parsed the vocab, the SentencePiece scores, the BPE merges, the template, the special-token list and the end-of-generation set, with the special-token growth nested six deep.
- Proof: a differential harness (previous object with renamed symbols, ASan + UBSan) compares every field of the loaded `Tokenizer` (vocab, scores bitwise, sorted index, template, ids, special tokens, EOG list) on SmolLM2 (49152 tokens, gpt2 BPE) and BitNet (128256 tokens) and on 9 synthetic headers (SentencePiece with / without scores and token types, mismatched score count, BPE with / without merges, add_bos on / off, llama3 and qwen2 pre-tokenizers, EOT id, missing and non-string token arrays): identical in every case, including the return codes; `test_tokenizer` 54/54, `test_pretokenize`, `test_chat_stops`, `test_prompt_injection`, `test_template_guard`, `test_batch_scheduler` pass; CLI one-shot / REPL / best-of runs unchanged.
- Areas: `src/tokenizer/tokenizer_gguf.c`.

### 2026-11-20 — `load_gguf_model` (186 lines) split into stages with one release function; truncated GGUF refused
- What: `load_gguf_model()` is now ~25 lines over `read_model_info`, `load_model_weights`, `report_model_bytes`, `size_context` and `alloc_run_state`; the nine hand-written failure cleanups are `release_to(out, stage)` / `release_state()` (every free is NULL-safe and the model starts zeroed). `weights_from_gguf()` calls `check_tensors_present()` first.
- Why: the function interleaved six stages with a copy of the cleanup at every exit, each slightly different (the weights-load failure path leaked the weight store).
- Proof: the 5 truncated-file and 1 corrupt-header cases, a missing file and a working `--draft-model` give identical stdout / stderr / exit status to the pre-series binary except the truncated ones that crashed (exit 139, now 1 with a message); ASan + UBSan + LeakSanitizer clean on all of them; the two loaders (`session_model`, `draft_model`, `prm`) and `make test` pass.
- Areas: `src/runtime/{model_load,gguf_loader}.c`, `tests/test_gguf_truncated.c`, `tests/e2e_cli_exit_status.sh`, `CHANGELOG.md`, `docs/ai/mistakes.md`.

### 2026-11-20 — `api_config_json` (372 lines) and `print_usage` (221 lines) split into one function per section
- What: `GET /v1/config`'s builder moved to `src/api/api_config_json.c` as `config_ui`, `config_model`, `config_defaults_{sampler,search,tail}`, `config_limits`, `config_runtime` (+ `runtime_act_quant`, `runtime_distributed`, `runtime_cache`), `config_features` (+ `features_parallel`) and `config_chat_template`; `api_info.c` 548 to 145 lines (`api_model_meta` / `api_vision_enabled` shared through `api/api_info.h`). `args_usage.c`'s `print_usage` calls one `usage_<section>` function per `--help` section.
- Why: each was one function writing a dozen unrelated sections in a row.
- Proof: `/v1/config` from a live SmolLM2 server is byte-identical to the previous commit's binary under ten flag sets (default, UI title / text logo, best-of and tree search, system prompt and sampler flags, watermark, JSON mode, CORS / metrics / cache off, act-quant / classifier, stop strings); the old and new `print_usage` print byte-identical text (212 lines, compiled side by side); `test_api_info` 39/39, `test_config_endpoint` 46/46, `test_openapi`, `test_api_server`, the openapi-route and help-flag checks pass.
- Areas: `src/api/{api_info,api_config_json}.c`, `include/api/api_info.h`, `src/cli/args_usage.c`, `CMakeLists.txt`, `tools/file_size_baseline.txt`.

### 2026-11-20 — Jinja `eval` (378 lines) split into one function per node type
- What: `chat_template_eval.cpp`'s `eval()` switch is now ~40 lines dispatching to `eval_getitem`, `eval_getslice`, `eval_getattr`, `eval_binop` (+ `binop_apply`), `eval_unop`, `eval_isdef`, `eval_call` (+ `eval_macro_call`); the filters, Python string methods and `namespace` / `range` moved to the new `chat_template_builtins.cpp` (`jinja_filter` over `filter_text` / `filter_value`, `jinja_string_method`, `jinja_call_*`). The two copies of the "argument i" lambda are one `call_arg()`. Largest function 53 lines (was 378).
- Why: one switch held every expression type, the 14 filters and the string methods, with cyclomatic complexity 188.
- Proof: the 144 renders of 18 real templates (4 message sets x 2 generation modes) and 3600 renders of 450 mutated templates give identical output hashes before and after; `test_chat_template` 24/24, `test_template_guard` 23/23, `test_prompt_injection` 11/11; CLI one-shot, REPL and best-of runs on SmolLM2 and BitNet (which render their GGUF templates) are identical to the previous commit.
- Areas: `src/tokenizer/chat_template_{eval,builtins}.cpp`, `chat_template_internal.hpp`, `CMakeLists.txt`, `.claude/INDEX.md`.

### 2026-11-20 — `moe_ffn_forward` split into routing, a fused try and the legacy expert paths
- What: the 300-line function is now ~60 lines over `moe_norm_and_route`, `prefetch_selected`, `moe_quantize_xb`, the fused try, and `moe_legacy_routed_batched` / `moe_legacy_routed_sequential` / `moe_legacy_shared` (new `moe_ffn_legacy.c`, helpers `batch_collect`, `batch_q4k_proj`, `batch_down_proj`, `expert_ffn_quantised`, `expert_ffn_ternary`, `shared_gate_up`); expert hit tracking moved to `moe_ffn_track.c` behind `moe_track_hit()`. `moe_ffn.c` 688 to 292 lines. The `--verbose` router line no longer prints a stray half line (`experts=[`) before the real one.
- Why: one function mixed routing, three expert strategies and the shared expert, with the Q4_K batched path nested 5 deep.
- Proof: a differential harness runs the old and new `moe_ffn_forward` (old object with renamed symbols) on 16 expert configurations x 2 shapes x 3 repeats (Q4_K, Q2_K, Q8_0, Q5_0, Q5_1, Q6_K, Q5_K, ternary packed; shared expert Q4_K and F32; SiLU and ReLU2) in the fused default and with `PZ_MOE_FUSED=0`: outputs (`x` and `xb2`) bit-identical in every case; per-call time within noise (legacy path, dim 1024 / hidden 512, 16 experts top 4: -2.7% to +0.5% over steady rounds). No real MoE model was available, so end-to-end MoE generation was not run.
- Areas: `src/transformer/moe_ffn*.c`, `include/transformer/moe_ffn_internal.h`, `CMakeLists.txt`, `tools/{file_size,mutable_statics}_baseline.txt`, `.claude/INDEX.md`.

### 2026-11-20 — GGUF weight loading split per architecture; the dense loader into small functions
- What: `gguf_loader.c` (1512 lines; `weights_from_gguf` alone 460 lines) is now the dispatcher plus the dense path as `dense_shape`, `load_dense_embedding`, `load_dense_layer`, `load_dense_output` and `set_inference_flags` (422 lines). The shared helpers moved to `gguf_load_util.c` (names `gguf_ld_*`, header `runtime/gguf_load_util.h`), the projection policy to `gguf_load_proj.c` (the old `LOAD_PROJ` macro is a function with `repack_i2s` / `repack_q4k_x8` helpers), and the four architecture loaders to `gguf_load_{deepseek2,qwen35,qwen3moe,mamba}.c`. The four if-blocks of the dispatcher are one `load_moe_family()` taking the loader and whether the dense BF16 head is used.
- Why: one 1500-line file held five loaders, and the dense one was a single function with a 100-line macro in its loop.
- Proof: with the helpers' old names mapped to the new ones, every helper function compiles to the identical instruction stream (`-O2`, inlining and IPA off); the four architecture loaders and the dispatcher differ only in register allocation (the callees are no longer in their translation unit). SmolLM2 and BitNet give the same perplexity (274.3610 and 201.4187) before and after, which touches every loaded tensor.
- Areas: `src/runtime/gguf_load*.c`, `include/runtime/gguf_load_util.h`, `CMakeLists.txt`, `tools/file_size_baseline.txt`, `.claude/INDEX.md`.

### 2026-11-20 — error exits of the CLI modes return 1
- What: `session_distributed`, `run_perplexity` (now returns a status), `run_watermark_detect` and `session_run_server` set `exit_code = 1` on their error branches; `tests/e2e_cli_exit_status.sh` plus a CI step.
- Why: they printed an error and exited 0 (see mistakes.md, 2026-11-20).
- Areas: `src/cli/session_{dist,run,server}.c`, `tests/e2e_cli_exit_status.sh`, `.github/workflows/ci.yml`, `CHANGELOG.md`.

### 2026-11-20 — `main()` split into a session and one function per phase
- What: `main()` (1063 lines, one function) is now 79 lines that create a `PzSession` (`include/cli/session.h`) and call `session_early_command`, `session_open_dump`, `session_detect_format`, `session_tune_hardware`, `session_load_model`, `session_setup_tokenizer`, `session_load_extras`, `session_apply_runtime_options`, `session_distributed`, `session_start_update_check`, `session_accuracy_checks`, `session_execute`, `session_finish` and `session_release` (files `src/cli/session_*.c`). Five copies of the hand-written cleanup on failure paths are one `session_release()`; the session is zero-initialised so it frees exactly what was set up. The `DistPlan` static became a session member (mutable statics 71 to 70).
- Why: one function mixing a dozen phases could not be read, tested or changed phase by phase, and each early return had its own, slightly different cleanup (the `--tokenizer` failure path never freed the MLA / Qwen state).
- Proof: 23 command lines (one-shot on SmolLM2 and BitNet, perplexity, self-check, plan, worker / remote / draft / LoRA / tokenizer / vision / native-model error paths, watermark, best-of, REPL, tensor dump, first-run calibration) give identical stdout, stderr and exit status against the pre-series binary (timings masked); the live server replies are byte-identical; the same cases under ASan + UBSan + LeakSanitizer report nothing; `make test` 39/39.
- Areas: `src/cli/{main,session_*}.c`, `include/cli/session.h`, `CMakeLists.txt`, `tools/{file_size,mutable_statics}_baseline.txt`, `.claude/INDEX.md`.

### 2026-11-20 — `handle_chat_completions` split into one function per step
- What: the 380-line handler is now 133 lines plus `chat_acquire_units`, `chat_build_prompt`, `chat_run_generation` and `chat_send_result`; the chat route moved to `src/api/http_chat.c` and the output state (`StreamState`, token callback, best-of / tree-search JSON) to `src/api/chat_stream.c`. `http_server.c` 1014 to 575 lines. Behaviour unchanged.
- Why: the function mixed parsing, queueing, prompt rendering, generation and reply writing, which made each hard to review and test on its own.
- Proof: with SmolLM2 the live server's replies (non-stream, stream, empty messages, bad JSON) are byte-identical to the pre-series binary once ids and timestamps are masked; `e2e_parallel` 6/6, `e2e_prompt_cache`, `e2e_json_mode` 17/17; `make test` 39/39.
- Areas: `src/api/{http_chat,chat_stream,http_server}.c`, `include/api/{chat_stream,http_routes}.h`, `CMakeLists.txt`, `tools/file_size_baseline.txt`.

### 2026-11-19 — Measurable code limits written into the engineering rules
- What: `engineering-rules.md` gains "Measurable limits": 500-line files (CI ratchet), 20-line functions, complexity 10, nesting 3, attached braces, and an untrusted-input checklist.
- Why: the limits were implicit; reviews (human and AI) need numbers to enforce. File size is the only one a CI gate enforces so far; the rest are review-time rules until a complexity gate exists.
- Areas: `docs/ai/engineering-rules.md`.

### 2026-11-18 — act-quant setting, accuracy probe, self-check (CLI, API, web UI)
- What: `TnActQuant` in `simd_dispatch.c`; `src/eval/selfcheck.c`; `--act-quant`, `--quality-tolerance`, `--self-check`, `--self-check-tokens` (args, `pz config` schema); startup fallback in `main.c`; `POST /v1/selfcheck`, `runtime` fields and saveable keys in `/v1/config`; `AccuracyCheck.svelte` and the regenerated bundle; `tests/test_selfcheck.c`.
- Why: numerics were a side effect of the SIMD tier and nothing judged a fast setting's accuracy; the gate found a quantised head giving wrong answers.
- Areas: `src/math/simd_dispatch.c`, `src/eval/selfcheck.c`, `src/cli/`, `src/api/`, `webui/src`, `docs/ai/decision-log.md`, `.claude/rules/config.md` (+ adapters), `README.md`, `docs/WEBUI_GUIDE.md`.

### 2026-11-18 — Tokenizer: deepseek-llm / deepseek-coder pre-tokenizers
- What: `PRETOK_DEEPSEEK_LLM` and `PRETOK_DEEPSEEK_CODER` in `src/tokenizer/pretokenize.c` and the header; unit tests in `tests/test_pretokenize.c`; mistakes.md entry; CHANGELOG `Fixed`.
- Why: DeepSeek-V2-Lite failed the benchmark correctness gate (PPL 11.5 vs 6.6); root cause was an unmapped pre-tokenizer name.
- Areas: `src/tokenizer/pretokenize.c`, `include/tokenizer/pretokenize.h`, `tests/test_pretokenize.c`, `docs/ai/mistakes.md`, `CHANGELOG.md`.

### 2026-11-18 — Classifier (LM head) kernels: one reduction per row, AVX-512 versions dispatched
- `include/math/cls_kernels.h` (new: contract, layout, shared scalar tails), `src/math/cls_kernels.c` (generic), `src/math/cls_kernels_avx512.c` (AVX-512, own flags; also CMake and `AVX512_TUS`), `include/math/simd_dispatch.h` + `src/math/simd_dispatch.c` (`tn_cls_i8_rows`, `tn_cls_i4_rows`), `src/math/parallel_matmul.c` (tasks call the pointers; ~125 lines of duplicated kernels removed).
- Tests/guards: `tests/test_cls_kernels.c`, `tools/check_dist_isa.sh` (kernels present in the portable binary).
- Why: mistakes.md 2026-11-18 (quantised heads slower than the BF16 default).

### 2026-11-18 — Activation quantiser: round to nearest, specification and oracle, NEON version, rounding lint
- `include/math/quantize_i8.h` (specification), `src/math/quantize_i8.c` (scalar oracle with `lrintf`, AVX2 `cvtps`, new AArch64 NEON `quantize_row_to_i8_neon`), `src/math/quantize_i8_avx512.c` (`cvtps`), `src/math/ternary_matmul_packed_dotprod.c` (calls the NEON version).
- Tests: `tests/test_quantize_i8_exact.c` (new: ties, tails, outliers, bit-exact tiers, half-step bound), `tests/test_simd_vnni.c` (bound `scale` -> `scale/2`). Guard: `tools/check_rounding.py` + CI step.
- Why: docs/rca/2026-11-18-ternary-output-correctness.md (BitNet perplexity 34.39 -> expected about 31.4).

### 2026-11-18 — tools/bench: benchmark and calibration test scripts
- `tools/bench/` (new): `benchlib.py`, `engines.json`, `models.json`, `hardware_profile.py`, `calibration_test.py`, `h2h_bench.py`, `build_compare.py`, `setup_engines.py`, `README.md`, `test_bench.py` (CI: Python tooling job). `Makefile`: `_HAS_AVX512VBMI` matches both cpuinfo spellings.

### 2026-11-18 — Portable binary parity, stage 1 (ternary path) and ISA-segregation guards
- `src/math/quantize_i8_avx512.c` (new, AVX-512 flags; also CMake), `src/math/ternary_matmul_packed_vnni_vbmi.c` (new: the VNNI kernel compiled with VBMI, `_vbmi` suffix), `src/math/ternary_matmul_packed_vnni.c` (`TN_VNNI_KERNEL` name macro), `include/math/bitunpack2_vnni.h`, `src/math/simd_dispatch.c/.h` (dispatch pointers `tn_quantize_act_i8`, `tn_sum_act_i8`, `tn_ternary_matmul_preq`; `_vbmi` binding on `cpu->avx512vbmi`), `src/math/parallel_matmul.c` (pre-quantised path without ISA guards), `Makefile` (`_HAS_AVX512VBMI`, per-file rule, variant id), `CMakeLists.txt`.
- Guards: `tools/check_isa_guards.py`, `tools/check_dist_isa.sh`, CI portable-build step. Tests: `tests/test_vnni_vbmi_parity.c`, `tests/test_simd_vnni.c` (dispatch accepts the `_vbmi` pair).

### 2026-11-18 — Honest SIMD tiers, evidence-based calibration, `--no-calibrate`
- `src/math/simd_dispatch.c` + header: `tn_simd_ternary_preq()`; `src/math/parallel_matmul.c`: both pre-quantising entry points consult it. `src/core/calibration.c` + header: interleaved paired rounds, pure `tn_calib_pick_simd` / `tn_calib_wins_needed`, physical-core preference for threads, `tn_calibration_isa_mask()` in the cache key, `TN_CALIB_VERSION` 4. `--no-calibrate`: `src/cli/args.c`, `include/cli/args.h`, `src/cli/main.c`, `src/config/pz_config.c` (`g_schema`).
- Tests: `tests/test_simd_tier_kernel.c` (characterisation: failed before the fix), `tests/test_calibration_pick.c` (chooser, noise rate, cache key). Docs: README, `--help`, `.claude/rules/config.md` and generated adapters, CHANGELOG, mistakes, decision-log.

### 2026-11-16 — BitNet silent-output fix: built-in corrected template and empty-reply diagnostics
- `src/tokenizer/template_guard.c` + `include/tokenizer/template_guard.h` (new; also in `CMakeLists.txt`): known-broken template detection and the corrected BitNet template; `src/cli/main.c` applies it after `--chat-template-file` and publishes `chat_template.source = "builtin"`; `src/transformer/gen_session.c` warns when the rendered prompt ends in EOS and when a chat generation ends with 0 tokens (`empty_stop` fields in `GenSession`).
- Tests: `tests/test_template_guard.c`. Docs: README, `docs/WEBUI_GUIDE.md`, `--chat-template-file` help, CHANGELOG, mistakes, decision-log.

### 2026-11-11 — Free the old text when a `content` key repeats
- `src/api/json_parse.c` releases the previous `msg->content` before parsing a repeated `content` key (last key wins); `tests/test_api_server.c` adds five duplicate-key cases that run under ASan/LSan in `make test`.
### 2026-11-11 — API: release the generation slot before the final response write
- `src/api/http_server.c` `handle_chat_completions`: `release_generation_slot()` now precedes
  `sse_write_done_ex()` / `send_response_ex()` (was after the frees, at function end), so strictly
  sequential clients no longer get a spurious 429; final-JSON OOM now answers 500 instead of an
  empty 200. 429-while-busy contract unchanged.
- Tests: `tests/e2e_api_concurrency.sh` gained sequential streaming (20, stop at `[DONE]`) and
  non-streaming (30) checks; CI golden-output job runs the script.
- Evidence: `benchmark_results/slot_release_race_2026-11-11/` (race experiment R1–R5, verification
  matrix, screenshots + transcripts).

### 2026-11-11 — AI instruction hygiene, session sync, generated rule adapters (PR #61)
- Context hygiene: `CLAUDE.md` 702 → 614 words, `AGENTS.md` 676 → 487 (GitNexus block moved to
  `.claude/GITNEXUS.md`); `.claude/rules/*.md` gained `paths:` front matter; blanket non-safety
  rules rewritten as reason + default (hard-rule words 74 → 20; safety rules stay strict);
  "Large tasks" section (user stories, checkpointed phases, `.claude/progress/<task>.md`).
- Session sync: `tools/git_sync_check.sh` + SessionStart hook; step 0 in the session-start
  checklist and the three tools' start-session adapters; push before stopping.
- Generated adapters: `tools/sync_ai_adapters.py` writes `.agents/rules` and
  `.github/instructions` from `.claude/rules`; CI step in the changelog job. Copilot `applyTo`
  now matches the Claude `paths:` (api + `webui/**`; config + installer/config sources; tests +
  `tools/screenshots/**`).

### 2026-11-09 — Preserve text in chat content arrays
- `src/api/json_parse.c` appends each text part to the message and keeps partially parsed messages available for cleanup.
- `test_api_server` covers multiple text parts, an image, and a trailing empty part in one request.

### 2026-10-22 — Parallel serving: `--parallel N` (Phase 23 stage 2b, step 2)
- New `api/batch_scheduler.{h,c}`; `transformer_forward_multi_ex` (logits row mask) +
  `transformer_forward_multi_supported`; GenSession `prepare/start`, `input_rows`, `needs_logits`;
  `run_state_kv_release` + `tn_mem_release`; `kv_strategy_bytes_per_token/budget_tokens`; GenQueue
  units/capacity; multi-entry cancel registry + shutdown; server start/stop (drain), `/v1/config
  features.parallel`, `/metrics` slot gauges, `pz config` `parallel`/`parallel-batch` (saveable from
  Settings → Server defaults). Fixes: stream write failure, shutdown use-after-free, best-of-max range.
- Tests: `test_batch_scheduler` (model-backed, TSan), `test_gen_queue` units, `test_cancel`
  concurrency, `test_api_info`, `tests/e2e_parallel.sh` (7 checks).

### 2026-10-22 — GenSession: generation as a step-wise state machine (Phase 23 stage 2b, step 1)
- `transformer/gen_session.{h,c}` (begin/input/consume/end) holds everything `generate_ex()`
  did; `generate_ex()` is now a 6-line driver loop, so the coming parallel API scheduler runs the
  same prompt, sampling, stop and stats code. Chat stops moved out of the shared Tokenizer
  (`tokenizer_chat_stops_new`, `tokenizer_is_eog(tok, id, stops)`, `FSMState.chat_stops`); prompt
  encode-failure message now says the prompt doesn't fit the context. Output byte-identical to the
  previous binary on 12 cases (greedy, seeded sampling, JSON, stops, raw, penalties, system prompt).

### 2026-10-22 — README: two unsourced claims checked against history and re-measured
- Dense claim "+32%/+4%/+15%" traced to the first 2026-06-21 SmolLM2-135M sweep (superseded by
  README's own best-of-3 table: +8/+2/−5/−4%). Re-measured same-host today (4-vCPU Xeon, best of 3,
  300 tok, fixed length): PZ vs llama.cpp +13/+18/+5/−3% at T=1..4 — shape confirmed, numbers
  replaced; raw logs `benchmark_results/h2h_smollm2_135m_2026-10-22/`.
- RAM table traced to the initial commit and PERFORMANCE_CEILING_REPORT §A1 (early build, i5);
  not testable here, kept and labelled with source/date.

### 2026-10-22 — Guided setup for non-technical users (Decision A)
- `pz_config_wizard_ex` + `STEPS` table, `cli/model_catalog` (catalog, recommendation, verified
  download), `core/sha256`, chat-page launch, installer hand-off wording; CMake sources; README,
  CHANGELOG, plan. `test_config_cmd` 39/39; live pty run with a real 2.2 GB download + verify.

### 2026-10-22 — Chat-mode end of turn from undeclared CONTROL tokens (Falcon3 `>>UNUSED_1<<`)
- `tokenizer_chat_stops_new()` / `tokenizer_is_eog()` (tokenizer_load.c; originally a setter on the Tokenizer, see GenSession entry); every generation loop
  uses `tokenizer_is_eog` (generate, spec_decode, fsm, reasoning, agent); `--ignore-eos` masks the
  chat stops too. `tests/test_chat_stops.c` (12). Falcon3 stops at "Paris" with no `--stop`;
  Qwen3 `<think>`, SmolLM2, golden, e2e unchanged.

### 2026-10-22 — Standing rule: review README before every major commit (DoD #7)
- engineering-rules DoD #7; docs adapters; CLAUDE.md/AGENTS.md/copilot entrypoints; review-and-verify
  checklists (Claude skill, Copilot prompt, Antigravity workflow). README itself updated by a
  separate review pass.

### 2026-10-22 — Standing release-maintenance rules; v0.1.0 triage
- `docs/RELEASING.md` § Maintaining published releases (immutability, notice-only note edits,
  fix triage, advisories, yanking, supported versions, pre/post-release checks, deprecations);
  engineering-rules § Releases; docs adapters; `SECURITY.md` supported versions; CLAUDE.md summary.
  v0.1.0 triage recorded in decision-log.

### 2026-10-22 — Prompt-injection fix (Decision B)
- `tokenizer_neutralize_control()` + placeholder decoding in `tokenizer_encode`, old reject guard
  removed (supersedes PR #44's relaxation, merged first so the owner's merge of #48 stays clean);
  `Tokenizer.special_is_control`; callers: `generate.c` (all template messages), `spec_decode.c`,
  API legacy formats (`http_server.c`, fail closed), `agent/output_inject.c` (tool output, RAG).
  `tests/test_prompt_injection.c` (11 checks; CI golden job step). Falcon3 chat still "Paris".

### 2026-10-22 — JSON mode always starts with { or [; seeded e2e test
- `sampling/grammar_json` root mode (`JSON_ST_ROOT`, `root` flag), `sampling/fsm` uses it and masks
  empty pieces; `tests/test_grammar_json.c` root tests, `tests/test_fsm.c` updated to the new
  contract; `tests/e2e_json_mode.sh` CLI cases get `--seed ${JSON_SEED:-42}`. Branch
  `claude/fix-json-mode-start` off master so master can take it alone.

### 2026-10-22 — Phase 40.4: install.sh
- `install.sh` (root), `tools/test_install.sh` (24 checks: install, discovery, upgrade, tampered
  archive, missing checksum entry, unsupported platform, version injection, --help piped,
  uninstall; dash + bash), CI job `installer` (shellcheck + test), release.yml ships `install.sh`
  (+ `SHA256SUMS` line), README Option A, RELEASING asset table, DoD #6 + config adapters.
  Real-repo check: v0.1.0 (old asset name) gets the "predates this installer" message.

### 2026-10-22 — Phase 40.3: value sources in /v1/config, save server defaults from the web UI
- `config/pz_config` provenance (`src`, `pz_config_mark_cli`, `pz_config_publish`), `cli/config_cmd`
  records it; `api/config_endpoint` (`config` block in `/v1/config`, `POST /v1/config/defaults`,
  cross-site guard), `json_fields` number-text/string-list helpers, `HttpRequest` Content-Type/Host,
  `--no-config-write` (+ schema key); web UI Settings → Server defaults; OpenAPI, WEBUI_GUIDE,
  plan. Fixed: schema rejected `repeat-last-n -1`. Tests `test_config_endpoint` (46), live curl,
  restart check, Playwright screenshots (light/dark).

### 2026-10-22 — Security-audit fuzzer fix
- `TN_SANITIZED` (core/platform.h); `main.c` opens the model before the hardware probe and skips
  first-run calibration (and any save) in sanitizer builds; `pz_config_prepare_argv` owns its
  returned argv (LeakSanitizer). Fuzzer on a fresh-HOME CMake ASan build: 2m16s → 0.97s, clean.

### 2026-10-21 — Phase 40.1/40.2: `pz config`
- `config/pz_config` + `cli/config_cmd`, main dispatch + argv merge, usage text, CMake sources,
  tests `test_pz_config` / `test_config_cmd`. gcc+clang release/test/debug, CMake, golden green;
  live precedence check (file 1 → env 2 → flag 3 threads).

### 2026-10-21 — Falcon3-1.58bit verified on our branch; CLI tokenization error message
- Falcon3-3B-Instruct-1.58bit (I2_S) generates coherently on our branch ("Paris", "Red, green,
  blue") — our stored-scale + interleaved I2_S decode is right for it (issues #41/#42). Its chat
  path fails in the injection guard (template writes <|user|> as plain text; not in vocab) —
  PR #44's tokenizer change fixes it (tested on a local branch, not merged pending the owner).
  The model ends turns with >>UNUSED_1<< (id 127), not its declared EOS: use --stop.
- `generate_ex` now reports a prompt it cannot tokenize instead of returning silently.

### 2026-10-21 — int4 KV AVX2/AVX-512 kernels
- New `include/math/kvq4_kernels.h`, `src/math/kvq4_avx{2,512}.c`; dispatch in simd_dispatch;
  kv_quant_ops uses `tn_kvq4_*`; Makefile AVX2/AVX512 TU lists + CMake PZ_DIST lists; test
  `test_i4_simd_kernels`. gcc+clang release/test/debug, dist, CMake, golden (f32 + i4) green.

### 2026-10-21 — Phase 40 planned; DoD #6; rea MCP; skill/tool map
- Plan Phase 40, engineering-rules DoD #6 + all adapters, `.mcp.json` rea, tool-sync-policy map.

### 2026-10-21 — CI fixes from dispatching every workflow on the branch
- macOS `posix_fallocate` → `F_PREALLOCATE`; `make coverage` → `run-tests` + lcov-2 unused-pattern
  handling; `fuzz_config.py` checks graceful rejection instead of timing out. Reproduced locally:
  coverage (lcov 2.0), security-audit CMake+ASan subset 8/8, fuzzer warm and cold cache.

### 2026-10-21 — Fix CI-only test_q2_0_matmul failure on VNNI runners
- `matmul_q2_0_uses_vnni()` (kernel TU decides; dispatcher + test use it). Reproduced CI's 32/35 with
  baseline flags, 35/35 after; gcc+clang `make test` green.

### 2026-10-21 — Build: `make test` sanitizes engine code; stamp tracks compiler + host ISA
- Makefile `test` → debug variant + `run-tests`; `VARIANT_ID` (variant, cc, `-march=native` ISA
  fingerprint, VNNI flags) in `build/.variant`. Found by a stale-object link failure after a VM
  CPU change. Verified gcc+clang release/test/debug green, 0 warnings, `nm` shows ASan in lib objects.
- Release archive also ships `CHANGELOG.md`; `/v1/update` release links + Settings → Updates live-checked.

### 2026-10-21 — Changelog guidance embedded in canonical docs
- New `docs/ai/changelog-guidance.md`; pointers from engineering-rules DoD #5, commit-log-guidance,
  session-start checklist, tool-sync-policy, RELEASING.md, all entrypoints and `docs` scoped rules;
  `update-changelog` skill/prompt/workflow; linter section-order + `[YANKED]` checks (10 tests);
  `CHANGELOG.md` entries rewritten to the rules (imperative, `**Breaking:**` for the rename).

### 2026-10-21 — CHANGELOG.md (Keep a Changelog), release notes from it, version links in the UI
- `CHANGELOG.md` (root; was `docs/CHANGELOG.md`), `tools/changelog.py` (check / notes) +
  `tools/test_changelog.py`, CI job `changelog`, release.yml `--notes-file`, `docs/RELEASING.md`
  § Versioning and the changelog, `update/release_links` + `tests/test_release_links.c`,
  `/v1/update release_notes_url/changelog_url`, Settings → Updates links, DoD #5 in all adapters.
- Rename audit follow-ups: `tests/monkey_tester.py` still looked for `./build/project-zero` (the
  old CMake target) and fell back to another binary; Phase 21 walkthrough's old model id example.

### 2026-10-21 — Phase 39: adaptive_ai_engine → pz
- Build (Makefile/CMake), `--version`, deprecation alias, tests/tools scripts, CI/release/templates,
  living docs + adapters renamed; historical records annotated. Per-group gates: gcc release
  build, `--version` + alias notice, `test_program_name`, golden "Paris", `golden_regression.sh`,
  `e2e_json_mode.sh`, workflow YAML parse.

### 2026-10-21 — superpowers + mattpocock/skills plugins enabled
- `.claude/settings.json` (new): official marketplace + both plugins at project scope; install
  notes for Copilot/Antigravity/Gemini/Codex in `tool-sync-policy.md`; adapters link to it.

### 2026-10-21 — MoE decode vs llama.cpp (DeepSeek-V2-Lite Q4_K_S)
- New: `transformer/moe_experts` (fused 2-dispatch experts), `math/q8_0_act` (Q8_0-activation
  Q5_0/Q5_1/Q8_0 dots, `WEIGHT_TYPE_Q5_0/Q5_1/Q8_0`), Q4_K `vpdpwssd` kernel, raw Q4_K/Q6_K LM head
  (`wcls_raw`), `load_proj_typed`, router gating/norm/scale from GGUF, `threadpool_dispatch_chunked`,
  faster Q6_K kernel; fixed VNNI self-test. Test: `tests/test_moe_experts.c` (also in TSAN_TESTS).
- Measured (Xeon 2.1 GHz, 4 vCPU, 64 tokens, runs with no disk re-reads; llama.cpp `-lm none`):
  T=1 base 2.46-2.51 / new 4.34-4.58 / llama 3.17-3.31; T=2 4.42-4.49 / 7.06-7.35 / 5.81-6.09;
  T=4 6.26-7.34 / 11.71-12.63 / 9.44-10.51 tok/s. RSS 12.0 -> 10.6 GB (llama 9.5).

### 2026-10-19 — 18-C decode-once Q4_K multi-token kernel
- `gemm8_q4k_x8_q8k_tokens()`: weight-side unpack once per super-block, all verify tokens reuse it;
  bit-identical; spec decode 6.70 → 7.56 tok/s (plain 14.0, so still not a win on this host).

### 2026-10-19 — LoRA (19-B): batched spec-decode path + Qwen3 attention
- Fixed: `--lora --draft-model` verified against the base model (batched path skipped LoRA).
- New: Qwen3 Q/K/V/O deltas; adapter header `q_dim` (`lora_load_ex`, converter `--q-dim`);
  load notice. Tests: `test_dense_batch_matches_sequential_with_lora`, `test_lora_load_q_dim`.

### 2026-10-19 — Phase 30 complete: PRM judge + step-level MCTS
- New: `reasoning/prm`, `reasoning/mcts`, `reasoning/mcts_options`; `GenerationParams.assistant_prefix`,
  `GenerationStats.hit_eos`; CLI `--mcts* --prm*`, request `"mcts"`, `/v1/config` mcts fields,
  web UI Settings → Tree search; `tests/test_mcts.c`.
- Verified: live CLI + API (stream and non-stream) with self-scoring and a GGUF judge.

### 2026-10-19 — Chat template from the front end; int4 KV cache
- New: API `"chat_template"` + `--no-request-template`, `/v1/config chat_template`, web UI Settings →
  Chat template (commit 18d7acd). `--kv-type i4` (`kvq_row_layout/kvq_store/kvq_dot_row/
  kvq_axpy_row`, `RunState.kv_row_bytes/kv_row_scales`), web UI "KV i4" tag.
- Faster: int8 KV dot (16-lane accumulators): 29 → 33.6 tok/s at ~1.9k context (f32 37).
- Verified: PPL i4 +6.2 % / +6.8 % (SmolLM2-135M / 1.7B), i8 ≤ 0.1 %; tests `test_kv_quant`,
  `test_forward_kv_i4_close_to_f32`, `test_request_params`, `test_api_info`.

### 2026-10-19 — Startup cost, GGUF stop tokens, chat-template override (commit e912a23)
- Why: head-to-head sweep (Addendum AL) showed decode parity but 3–4× the reference engines'
  wall time; BitNet chat answered nonsense / never stopped.
- New: `core/bw_cache` (per-host DRAM bandwidth, `PZ_BW_REPROBE`), `core/text_file`,
  `tokenizer_collect_eog()`, `--chat-template-file`, `docs/templates/bitnet-b1.58.jinja`,
  `tools/plot_sweep_svg.py`, `tests/test_startup_paths.c`.
- Fixed: O(merges×vocab) BPE merge lookup; bandwidth probe every start (2 GB RSS); full memset
  in `tn_aligned_calloc` (Linux: `MADV_DONTNEED`); per-field I2_S repack; GGUF `eos_list` empty.
- Verified: gcc+clang release/test/debug, TSan; outputs identical to the sweep on 3 models;
  golden Paris in chat mode on SmolLM2-135M/1.7B, Qwen2.5-0.5B, BitNet (with the template).

### 2026-10-19 — Reference-engine parity: I2_S, NEOX RoPE, pre-tokenizer, perplexity
- New: `core/gguf_i2s`, `GGUF_TYPE_I2_S`, `WEIGHT_TYPE_TERNARY`; `math/rope` NEOX +
  `rope_layout_for_arch` + `--rope-layout`; `tokenizer/pretokenize` (+ `Tokenizer.pretok_type`);
  `eval/perplexity` + `--perplexity --ppl-ctx --ppl-chunks`; `--raw-prompt`; `/v1/config
  runtime.rope_layout`; tests `test_gguf_i2s`, `test_pretokenize`.
- Fixed: sliding window auto-init in `transformer_forward*`; GGUF full-tensor bounds check;
  `gguf_meta_str` static-buffer reuse in the tokenizer loader.
- Verified: token-exact vs llama.cpp (8/8 × 4 models); PPL parity SmolLM2 63.84 vs 63.57;
  BitNet PPL 253.0 (PZ) vs 419.8 (bitnet.cpp) on identical tokens; golden Paris (SmolLM2,
  BitNet raw prompt). Reference engines built in `/home/user/ext` (not committed).

### 2026-10-18 — Block wordmark in the web UI (shared brand font)
- New: `brand/block_font` (glyphs moved out of `cli/banner.c`), `tests/test_block_font.c`
  (golden = `docs/design/brand/project-zero-wordmark.txt`), `/v1/config ui.logo` +
  `ui.logo_ascii`, `--ui-logo ascii|text`, `webui/src/lib/AsciiLogo.svelte` (top bar + empty
  state, transparent, accent-tinted), `docs/design/brand/` assets.
- Verified: served wordmark byte-identical to the reference ASCII; light/dark/mobile screenshots.

### 2026-10-18 — Full sequential sweep (Addendum AK, plan 34.3)
- `tools/bench_sweep_seq.py` (sequential, best-of-N, cooldowns, wait4 RSS/CPU, resumable) and
  `tools/make_sweep_screenshots.py --sweep/--hardware/--suite`; results, 20 screenshots, chart and
  system profile in `benchmark_results/sweep_2026-10-18/`; report addendum AK.

### 2026-10-18 — Phase 38: update notifications + calibration fix
- New: `update/semver`, `update/update_check`, `api/update_endpoint` (`GET /v1/update`,
  `POST /v1/update/check`), CLI `--check-update --no-update-check --update-interval
  --update-channel --update-repo --update-api`, web UI `UpdateBanner` + Settings → Updates,
  `tests/test_update_check.c` (TSAN_TESTS), `tools/screenshots/webui/update.spec.mjs`,
  `PZ_UPDATE_REPO` (Makefile/CMake), plan Phase 38.
- Fixed: calibration overriding the auto SIMD tier with noise ("scalar" on AVX-VNNI); JSON
  trailing-backslash over-read; CMake test working directory; CMake API source list.
- Verified: gcc+clang release/test/debug, TSan, CMake build + 77/77 ctest, golden Paris, live
  `--check-update` against this repo's Releases (v0.0.9 → v0.1.0 available, exit 3), live server
  `/v1/update`, UI screenshots light/dark + dismissal persistence.

### 2026-10-18 — Phase 31: disk-backed KV cache (--kv-offload)
- New: `memory/file_backed` (+ `tests/test_kv_offload.c`), `RunState.kv_offload_base/bytes`,
  `KVStrategyOptions.offload_dir` (disk-budgeted context cap), `run_state_kv_prefetch_layer`,
  `/v1/config runtime.kv_offload`, UI tag; CMake MEMORY_SOURCES.
- Verified: gcc+clang release/test/debug, TSan, golden Paris, identical output F32/i8 on/off disk,
  live server.

### 2026-10-18 — Phase 28: distributed pipeline inference
- New: `distributed/tensor_rpc` (framed TCP), `distributed/dist_plan` (parse, RAM planner,
  connect/INFO validation, worker loop, remote forward); flags `--rpc-worker --layers
  --rpc-bind-all --remote-layers --plan-layers`; forward-loop hook; `/v1/config
  runtime.distributed`; UI `dist N nodes` tag; `tests/test_tensor_rpc.c` (TSAN_TESTS); CMake
  DISTRIBUTED_SOURCES.
- Fixed: worker sliding-window init; prompt snapshots bypassed when distributed.
- Verified: gcc+clang release/test/debug, TSan, golden Paris, split == single md5, live server.

### 2026-10-18 — Fused Q6_K kernel (plan 37.17)
- New: `math/matmul_q6k` (+ `tests/test_q6k_matmul.c`), `WEIGHT_TYPE_Q6K`, loader/dispatch
  wiring (single + batched); added to the Makefile/CMake AVX2 TU lists.
- Verified: gcc+clang release/test/debug, TSan, dist build; SmolLM2-1.7B Q4_K_M 8.7 → 15.3 tok/s
  with the same greedy answer; golden Paris on both models.

### 2026-10-18 — Phase 18-B: batched Q4_K / Q4_K-x8 / F32 verify kernels
- New: `parallel_matmul_q4k_tokens`, `parallel_matmul_q4k_x8_tokens_preq`, `tn_matmul_f32_batch`;
  `tn_dense_matmul_dispatch_batch` uses them; `tests/test_q4k_batch_tokens.c` (bit-exact).
- Measured: spec decode 1.7B Q4_K_M + 135M draft 3.6 → 4.2 tok/s (identical output); still below
  plain decode (8.4) — compute-bound kernels; see plan 18-C.

### 2026-10-18 — Phase 23 stage 1: FIFO generation queue
- New: `api/gen_queue` (+ `tests/test_gen_queue.c`, added to TSAN_TESTS); `--queue-size`,
  `--queue-timeout`; chat handler parses before acquiring, streams `: queued N`; prompt-cache
  clear uses try-acquire; UI shows queue position; `/v1/config features.queue_size`.
- Verified: gcc+clang release/test/debug, TSan, live default-429 vs queued (both 122-chunk
  replies, one queue comment), two-tab browser drive, golden Paris.

### 2026-10-18 — Plan 8.5: int8 KV cache for the dense/GQA path
- New: `kv_cache/kv_quant_ops` (+ `tests/test_kv_quant.c`), `RunState.kv_type/key_cache_q/
  value_cache_q/key_scale/value_scale`, `KV_SCALE_IDX`, `--kv-type`, `/v1/config runtime.kv_type`;
  attention single + batched read/write branches; sizing accounts for int8; prompt store and
  tiled kernel gated to F32; startup line reports the real storage type.
- Verified: gcc+clang release/test/debug, TSan, golden Paris with both types, live server with
  i8 (prefix cache hit 36 tokens), ~10% decode gain at long context.

### 2026-10-18 — Phase 30 (first stage): best-of-N with likelihood scoring
- New: `sampling/logprob`, `reasoning/best_of`; `GenerationParams.compute_logprobs`,
  `GenerationStats.sum_logprob`; `--best-of`, `--best-of-max`; request `best_of`; response
  `best_of` object; `/v1/config` default/limit/feature; UI slider + footer note.
- Verified: unit tests (score modes, parse, log-sum-exp), gcc+clang test suites, live API (4
  candidates, 38/39 prompt tokens cached, streaming sends the winner), browser drive.

### 2026-10-18 — Phase 22-SSM: Mamba-1 support + vocabulary-driven chat format
- New: `transformer/mamba` (+ `tests/test_mamba.c`), `tools/mamba_reference.py`,
  `tests/e2e_mamba_reference.sh`; `MoEConfig.is_ssm` + `moe_is_recurrent()`;
  `TransformerWeights.mamba`, `RunState.mamba` (freed by the existing free functions);
  `weights_from_gguf_mamba()`; forward routing; `chat_template_detect_vocab/parse/name`,
  `--chat-format`, `/v1/models` `chat_format` + `recurrent`, UI tags.
- Fixed: arch-allowlisted MoEConfig population; empty-200 on un-tokenizable prompts.
- Verified: gcc+clang release/test/debug, TSan, golden Paris, numpy-reference e2e, prompt-cache
  e2e unchanged.

### 2026-10-18 — Phase 27: cache probe, tiled attention kernel, head-parallel attention
- New: `threading/cache_probe`, `transformer/attn_tiled` (+ `tests/test_cache_probe.c`),
  `tn_simd_backend_name()`; `attention.c` step 5 refactored into `attn_one_head()` dispatched
  over the pool (`attn_heads_task`); flags `--attn-kernel --attn-tile --attn-parallel-min-ctx`;
  `/v1/config` `runtime` block; UI model bar shows SIMD/threads/kernel; `test_forward` gains a
  parallel/tiled equivalence test and joins `TSAN_TESTS`.
- Verified: gcc+clang release/test/debug, TSan clean, golden Paris, A/B identical greedy output
  with 2.2× decode at ~1700 ctx.

### 2026-10-18 — Phase 26: multi-entry prompt snapshot store (LRU)
- New: `kv_cache/prompt_store` + `tests/test_prompt_store.c`; e2e interleaved-conversation check
  in `tests/e2e_prompt_cache.sh`; web UI `PromptCacheStatus.svelte`.
- Changed: `generate_ex()` (restore before the prompt loop, save after),
  `GenerationParams.prompt_store`, `ApiContext.prompt_store`, `--prompt-cache-mb`,
  `--prompt-cache-min-tokens`, `GET /v1/prompt_cache`, `POST /v1/prompt_cache/clear`
  (takes generation_mutex, 429 while busy), `/v1/config` `features.prompt_store`, OpenAPI.
- Verified: gcc+clang release/test/debug; golden Paris; e2e identical output with/without
  cache for sequential and interleaved conversations; browser shows stats and Clear works.

### 2026-10-18 — Phase 3.2 branchless scalar ternary matvec + debug→test link fix
- `src/math/ternary_matmul_branchless.c` (scalar dispatch target, 10× vs reference),
  `tests/test_ternary_branchless.c`; Makefile `SAN_LINK_FLAGS` for the two custom-linked tests.
- Verified: gcc+clang release/test/debug, plus debug→test order on both compilers.

### 2026-10-18 — Configurable context sizing + honest KV report
- `KVStrategyOptions` / `select_kv_strategy_ex()` / `kv_strategy_set_options()` /
  `kv_strategy_print()` in `kv_cache/kv_strategy`; `--ctx-size`, `--kv-ram-fraction`; both
  startup paths (native + GGUF) print the same honest line; scripts grepping "KV Strategy"
  also accept "KV cache:". Plan 2.4/2.5 marked done (as built), 8.5 opened.
- Verified: gcc+clang release/test/debug green (`test_kv_cache` 20/20 incl. new options test);
  CLI `--ctx-size 2048 --kv-ram-fraction 0.3` → "max context: 2048 … RAM budget 30%".

### 2026-10-18 — Phase 21.5: KV prefix reuse (context caching)
- New: `kv_cache/prefix_cache` (+ `tests/test_prefix_cache.c`), `tests/e2e_prompt_cache.sh`.
- Changed: `generate_ex()` (resume at the cached LCP, record forwarded tokens,
  `GenerationStats.cached_tokens`), `ApiContext.prefix_cache` (lazy, under generation_mutex),
  `ChatRequest.cache_prompt`, `ServerConfig.prompt_cache` / `--prompt-cache`, `/v1/config`
  (`defaults.cache_prompt`, `features.prompt_cache`), SSE/JSON usage
  `prompt_tokens_details.cached_tokens`, OpenAPI text, web UI toggle + "(N cached)" footer.
- Verified: gcc+clang release/test/debug green; golden Paris; e2e identical output on/off over
  3 turns; repeat 516-token request 8.6 s → 0.21 s; browser multi-turn shows cached tokens.

### 2026-10-18 — Phase 22-UI (front-end configurability) + Phase 33 (watermarking)
- Rationale: `decision-log.md` 2026-10-18; bugs found/fixed: `mistakes.md` 2026-10-18.
- New modules (each with its own test): `sampling/sampler_chain` (test_sampler_chain),
  `sampling/watermark` + `watermark_text` (test_watermark), `transformer/stop_seq`
  (test_stop_seq), `transformer/gen_params`, `api/request_params` + `api/json_fields`
  (test_request_params), `api/json_write`, `api/api_info` + `api/watermark_endpoint`
  (test_api_info).
- Changed: `generate.c` (`generate_ex()`, seed, history/system prompt, stop strings, stats),
  `constrained_sample.c` (`sample_constrained_chain()`), `json_parse.c` (new fields, `\u`
  decoding, null content), `http_server.c` (`/v1/config`, `/v1/watermark/detect`, real
  `/v1/models`, history forwarding, `current_pos` reset, usage/finish_reason), `sse_stream.c`
  (`*_ex` variants, input-sized token buffer), `openapi.c`, `server_config.*`, `args.*`,
  `main.c`, `repl.c`, `Makefile` (header deps), `CMakeLists.txt`, web UI (`SettingsPanel`,
  `RangeField`, `NumberField`, `WatermarkPanel`, `settings.js`, `App`, `ChatWindow`,
  `MessageBubble`, `ModelInfoPanel`, `api.js`; `SamplingControls` removed), regenerated
  `webui_bundle_generated.c`, `tools/screenshots/webui/chat.spec.mjs`.
- Verified: `make release/test/debug` green for gcc and clang (clean tree); golden "capital of
  France" → "Paris"; greedy output md5 identical to the previous commit; A/B tok/s within noise
  (3-run mean 86.8 base vs 85.6, SmolLM2-135M F16, 4 threads); live curl smoke of every new
  endpoint (multi-turn memory, stop strings incl. streaming, usage/finish_reason, watermark
  z=7.9 vs −2.2 plain, `\u00e9`); Playwright drive of the UI (settings, persistence badge,
  stop, watermark panel, dark mode, 390px width with no horizontal scroll, zero console errors).

### 2026-09-24 — Phase 19: LoRA adapters (hot-swappable low-rank fine-tunes)
- Full design rationale and deviations from the original plan stub: `docs/ai/decision-log.md`'s
  matching 2026-09-24 entry. The two bugs found and fixed during this phase (GQA `kv_dim`
  loader bug; a pre-existing, unrelated AVX-512VNNI CPUID-lies-on-virtualized-host bug found
  while verifying `make test`): `docs/ai/mistakes.md`'s two matching 2026-09-24 entries.
- New: `include/core/lora.h` + `src/core/lora_load.c` (`LoRAWeights`/`LoRAModule` structs,
  `lora_load()`/`lora_free()`, mmap-based `.lora.bin` loader mirroring
  `vision_weights_load.c`'s magic/header idiom); `include/math/lora_matmul.h` +
  `src/math/lora_matmul.c` (`lora_apply()`, format-agnostic F32 correction, thread-pool
  row-distributed, `tn_vec_dot()`-based); `tools/convert_lora.py` (HuggingFace PEFT adapter ->
  `.lora.bin`, no reshape/transpose needed since PEFT's own tensor layout already matches);
  `tests/test_lora.c` (`lora_apply()` unit correctness incl. disabled-LoRA edge cases,
  `.lora.bin` load-roundtrip, GQA `kv_dim` shape regression tests, `transformer_forward()`-level
  zero-behavior-change + real-effect tests).
- Changed: `include/core/run_state.h` (new `const LoRAWeights *active_lora;` field, zeroed by the
  existing `run_state_alloc_ex()` memset — zero-touched-call-sites for every existing caller);
  `src/transformer/attention.c`/`ffn.c` (single-token path only — one-line `lora_apply()` calls
  after each existing Q/K/V, O, gate/up, down dispatch block; no signature changes);
  `include/cli/args.h` + `src/cli/args.c` (`--lora <path>`, NULL/disabled by default, the only
  way to enable it — mirrors `--draft-model`'s own convention); `src/cli/main.c` (load/wire/free
  `lora`, mirroring the existing draft-model block's error-cleanup chain);
  `CMakeLists.txt` (`src/core/lora_load.c`/`src/math/lora_matmul.c` added to
  `CORE_SOURCES`/`MATH_SOURCES`; `Makefile` needed no change, auto-discovers via `find`).
- Verified: `make release/test/debug` green for gcc and clang (`test_lora` 184/184), a CMake
  sanity build, the existing golden-output check (`models/smollm2.gguf`, "What is the capital of
  France?", no `--lora`) confirming byte-identical output to before this phase, and a real
  end-to-end run against a downloaded HuggingFace PEFT LoRA adapter
  (`CTU-ai-lab/SmolLM2-135M-LoRA-Adapter`) on this project's own demo model — converts, loads,
  and generates coherently (that adapter's own `lora_B` tensors are all exactly zero, an
  untrained/placeholder adapter confirmed by inspecting the source safetensors directly, not a
  bug in this pipeline; the "LoRA measurably changes output" proof instead comes from
  `test_lora.c`'s synthetic nonzero-LoRA case).
- Scope: generic dense/GQA `attention_forward()`/`ffn_forward()` (single-token) only this pass —
  not MLA, not Qwen3-MoE, not Qwen3.5/3.6 hybrid, not MoE-FFN, not the batched speculative-decoding
  path. Documented as a follow-up ("Phase 19-B") in `IMPLEMENTATION_PLAN.md`, not silently dropped.

### 2026-09-24 — Phase 18 (speculative decoding) Stage 7: real-model benchmark + SIMD-accelerate the batched matmul kernels
- Full benchmark writeup (setup, correctness, the bug's before/after numbers, the full results
  and round-breakdown tables): `docs/reports/PHASE18_SPECULATIVE_DECODING_BENCHMARK_2026-09-24.md`.
  This entry stays the summary; that file is the detailed reference.
- What: downloaded two larger same-tokenizer siblings of the repo's existing demo model
  (`bartowski/SmolLM2-{360M,1.7B}-Instruct-GGUF`, F16, confirmed `vocab_size=49152`/gpt2 tokenizer
  matching `models/smollm2.gguf`) into `models/` (gitignored, not committed) to serve as verifiers,
  keeping the existing 135M model as draft -- the repo's only local model was already the smallest
  in its family, so no smaller sibling existed to use as draft (per Stage 5's own flagged
  limitation); flipped which role got downloaded instead.
- Correctness confirmed first: plain vs. speculative output byte-identical at `--temperature 0` on
  both pairs (135M+360M, 135M+1.7B) -- the real-model confirmation of Stage 5's synthetic
  greedy-equivalence proof. One ASan/UBSan smoke run with real (non-tiny-synthetic) tensor shapes
  came back clean -- the "real-model end-to-end check" Stage 5's own verification bar wanted and
  couldn't complete without a compatible model.
- Found and fixed a severe, real bug while benchmarking (full writeup in `mistakes.md`'s matching
  2026-09-24 entry): every Stage 1 batched-matmul kernel (`src/math/batched_matmul{,_f16,_classifier}.c`)
  was scalar-only, making the batched "verify" call *slower* than the sequential calls it replaces
  on real AVX-512 hardware -- speculative decoding was ~8-10x slower than plain generation before
  the fix. Rewrote all five kernels (ternary, F16, BF16, INT8, INT4) to dequantize each row to F32
  once per row then reuse the existing SIMD-dispatched `tn_vec_dot()` for the per-token dot
  products; also fixed `tests/test_batched_matmul.c` missing a `tn_simd_init()` call (caused a NULL
  function-pointer SEGV once the kernels started depending on it).
- Verified: `test_batched_matmul` 6/6 (unchanged numerical tolerance); full `make release/test/debug`
  green on gcc and clang; plain-vs-speculative output re-confirmed byte-identical on both real
  pairs after the fix. Step 25 ("verify batch") round cost dropped ~6.5x on the 360M pair
  (~790ms -> ~122ms); batching's savings vs. the sequential-equivalent cost grow with
  `spec_length` on the 1.7B pair (9%/33%/45% cheaper at spec_length 3/5/8).
- Benchmark result (honestly reported, matching Stage 5's own commitment): even after the fix,
  end-to-end throughput is still net *slower* than plain generation for both tested pairs on this
  4-core benchmark environment -- roughly 0.45-0.51x of plain for the 360M pair, 0.58-0.68x for the
  1.7B pair, across `--spec-length` 3/5/8. Root cause (not a further bug, a real characteristic of
  this workload/hardware combination): per-round draft-phase (sequential draft-model forwards) and
  corrective-commit overhead (one extra single-token forward per model per round) outweigh the
  now-real verify-batch savings at this core count (4) and these draft:verifier ratios and
  observed greedy acceptance rates (~37-65%, derived from `tokens_generated / step25.count`). The
  batched-verification mechanism itself is confirmed working as designed; whether it nets out
  ahead of plain generation depends on hardware (core count, memory-bandwidth pressure) and
  acceptance rate, consistent with the general literature on CPU speculative decoding.
- Why: user request, following up on Stage 5's flagged "no compatible draft model available"
  limitation -- "find a smaller draft model, test it, draw a detailed benchmark with and without."
- Areas: `models/` (new downloads, not committed), `src/math/batched_matmul.c`,
  `src/math/batched_matmul_f16.c`, `src/math/batched_matmul_classifier.c`,
  `include/math/batched_matmul.h`, `tests/test_batched_matmul.c`.

### 2026-09-24 — Phase 18 (speculative decoding) Stage 5.5: granular step-timing coverage everywhere, including the batched speculative path
- What: closes the `TN_STEP_TIMING=1` coverage gap found while answering the user's request for
  "full details in profile mode... the granulest steps" (see `mistakes.md`'s matching 2026-09-24
  entry for the investigation and root cause), and extends the same accounting into the
  batched/speculative path. Three parts, all reusing the existing `TN_STEP_TIMING=1` system
  (`include/core/step_timing.h`, `src/core/step_timing.c`) end to end — no new CLI flag, no new
  env var, no new reporting mechanism:
  1. `src/transformer/attention.c`'s `attention_forward()` (generic dense/GQA) and
     `src/transformer/qwen3moe_attention.c`'s `qwen3moe_attention_forward()` now carry the same
     `tn_step_timing_add()` brackets `mla_attention.c`/`qwen35_attention.c` already had, reusing
     the existing step IDs 4 (pre-attn RMSNorm), 5 (Q projection, covering QK-norm too), 9 (YaRN
     RoPE), 10 (KV cache write), 11 (attention score/softmax), 12 (post-attention output/residual).
  2. Every Phase 18 batched sub-function (`attention_forward_batch()` in `attention.c`,
     `mla_attention_forward_batch()` in `mla_attention.c`,
     `qwen3moe_attention_forward_batch()` in `qwen3moe_attention.c`, `ffn_forward_batch()` in
     `ffn.c`, `transformer_forward_batch()` in `forward.c`) now carries the same step IDs as its
     single-token counterpart, at **whole-batch-call granularity** (one measurement per
     architectural step spanning all `n_tokens` in the call, not per-token — per-token timing here
     would defeat the point of batching) so a user can directly compare "cost of this step per
     token, sequential vs. batched" from one report. Where a single-token step bracket covered
     work that a batched sub-function does in one fused per-token loop (e.g. `attention.c`'s
     original combined QK-norm+RoPE+KV-store loop), that loop was split into separate per-step
     loops (RoPE-only, then KV-store-only) so each step's bracket measures only its own work —
     a minimal, correctness-preserving restructuring (each token's writes are still independent
     across the split, same as before). `forward.c`'s `transformer_forward_batch()` header comment
     (previously: "Diagnostics ... are intentionally not threaded through this path") updated to
     describe the new coverage instead of its absence.
  3. Four new step IDs in `include/core/step_timing.h`/`src/core/step_timing.c`
     (`TN_STEP_24_SPEC_DRAFT_PHASE` .. `TN_STEP_27_SPEC_COMMIT`, `TN_STEP_COUNT` now 28) for
     speculative decoding's own round-level accounting, wired into
     `src/speculative/spec_decode.c`'s round loop: the `spec_length` sequential draft-model
     forward+sample calls → step 24; the `transformer_forward_batch()` verifier call → step 25;
     building the shifted `verify_check_logits` array + `accept_reject_round()` → step 26; the two
     corrective `transformer_forward()` commit calls (both models) → step 27. These deliberately
     overlap in wall-clock terms with steps 1-23 (a round's brackets still contain real
     Q-projection/RoPE/etc. time counted again under its own low-level step) — a second,
     complementary view of where a round's time goes, not a partition of it, exactly like existing
     brackets already coexist (step 14 doesn't exclude step 13's time).
- Verified: re-ran `TN_STEP_TIMING=1 ./adaptive_ai_engine --model models/smollm2.gguf --prompt
  "What is the capital of France?" --max-tokens 8 --temperature 0` — steps 4-12 now report real
  nonzero numbers (previously all exactly `0.000000ms`), confirming the concrete repro this stage
  fixes. Confirmed the four new speculative-decoding step IDs report nonzero values by running
  `TN_STEP_TIMING=1` against the `test_speculative` test binary directly (no compatible real
  `--draft-model` is available this session — see Stage 5's own entry above). Full bar: `make
  release/test/debug` green on gcc and clang (zero new warnings), plus a CMake sanity build, all
  clean. Since this stage's edits sit inside hot inference code, re-confirmed byte-identical golden
  output ("The capital of France is Paris.", 7 tokens) before/after on both compilers' debug
  (ASan/UBSan) builds and re-ran `test_forward_batch`/`test_speculative` (unaffected by pure-timing
  instrumentation) — proving the new brackets are a pure side-channel that changed no computed
  value, per this stage's own negative verification bar (it adds no new correctness contract of
  its own).
- Why: Stage 5.5 of the user-approved Phase 18 plan, added after the user explicitly asked for
  fuller profiling detail and selected "also instrument the new batched speculative-decoding path"
  when asked how far the fix should go.
- Areas: `include/core/step_timing.h`, `src/core/step_timing.c`, `src/transformer/attention.c`,
  `src/transformer/qwen3moe_attention.c`, `src/transformer/mla_attention.c`,
  `src/transformer/ffn.c`, `src/transformer/forward.c`, `src/speculative/spec_decode.c`.

### 2026-09-24 — Phase 18 (speculative decoding) Stage 5: draft loading + accept/reject loop, wired end-to-end
- What: `include/speculative/draft_model.h` + `src/speculative/draft_model.c` (new) —
  `DraftModel` struct and `draft_model_load()`, implemented entirely via Stage 3's
  `load_gguf_model(is_primary=false)` (zero duplicated GGUF-parsing code); refuses
  `has_linear_attn` draft models and vocab-size mismatches against the verifier at load time with
  a clear error message (draft and verifier must share a tokenizer for token-ID comparison to
  mean anything); best-effort loads the draft's own tokenizer (non-fatal on failure — only
  `vocab_size` is ever used for validation, decode always goes through the verifier's tokenizer).
  `include/speculative/accept_reject.h` + `src/speculative/accept_reject.c` (new) —
  `accept_reject_round()`: greedy path (checks each draft token against
  `sample_argmax(verify_check_logits[i])`, emitting the verifier's own argmax at the first
  mismatch or its bonus-token argmax if all accepted — by construction, teacher-forcing-equivalent
  to plain greedy generation, per Stage 2's batched/sequential equivalence proof) and stochastic
  path (`min(1, p_verifier/p_draft)` acceptance via `apply_temperature`+`softmax`, residual
  resampling `max(0, p_verifier - p_draft)` on reject via the same CDF walk
  `generate_with_callback` already uses for its non-top-p stochastic path).
  `include/speculative/spec_decode.h` + `src/speculative/spec_decode.c` (new) —
  `speculative_generate()`/`speculative_generate_with_callback()`, mirroring
  `generate()`/`generate_with_callback()`'s signatures plus `DraftModel *draft`/`int spec_length`.
  Refuses `mc->has_linear_attn` and nonzero `s->current_pos` (vision-prefill incompatibility) once
  at startup; reuses the existing prompt-encoding block verbatim for both models' prefill. Per
  round: draft phase (`spec_length` sequential draft-model forwards, saving raw pre-sampling
  logits), verify phase (one `transformer_forward_batch()` call), builds the shifted
  `verify_check_logits` array standard speculative-decoding verification requires (draft token `i`
  is checked against the verifier's prediction made *before* token `i` was fed, not after — row
  `i-1` of the batch output, or the carried-over last-verifier-logits for `i=0`) plus a separate
  `bonus_logits` pointer for the all-accepted case, calls `accept_reject_round()`, emits accepted
  + resampled/bonus tokens through the callback with the same per-token EOS-check/decode
  convention `generate_with_callback` uses, then runs one corrective `transformer_forward()` call
  on *both* models (not only the draft model, despite the original plan text only mentioning the
  draft side — worked out from first principles that the verifier's own KV cache also needs a
  correction commit whenever a draft token is rejected) at `pos + n_accept` feeding the
  just-decided token, before drafting the next round.
  `main.c`/`repl.c` — branch on `args.draft_model_path` at both existing `generate()`/
  `generate_with_callback()` call sites; the `else` branch is byte-identical to before.
- Found and fixed two real, pre-existing/unrelated bugs during this stage (see `mistakes.md`'s
  2026-09-24 entries for full writeups): `SpecBatchScratch.logits` (Stage 2) was a dead allocation
  never read or written by `transformer_forward_batch()` — removed the field entirely
  (`include/speculative/spec_scratch.h`, `src/speculative/spec_scratch.c`). More significantly,
  `generate_with_callback()`'s `total_steps = n_prompt + max_tokens` off-by-one silently generated
  `max_tokens + 1` tokens for every caller whenever `max_tokens` (not EOS) was the actual stopping
  condition — invisible on this repo's existing golden prompts (all EOS-terminated) but caught by
  this stage's own equivalence test, which deliberately disables EOS. Fixed in
  `src/transformer/generate.c` (`total_steps = n_prompt + max_tokens - 1`); this is a real,
  previously-shipped behavior change affecting `--max-tokens` semantics for the CLI, the REPL, and
  now the speculative path, all of which share this one function.
- New test `tests/test_speculative.c` (12 assertions) — 3 direct `accept_reject_round()` unit
  tests (all-accepted, rejects-at-first-mismatch, rejects-immediately), 1 full-pipeline greedy
  equivalence test (`speculative_generate()`'s output byte-identical to plain `generate()`'s, on
  independently-seeded tiny synthetic ternary draft + verifier models with EOS disabled — this is
  the test that caught the `generate.c` off-by-one), 1 vocab-mismatch startup-error test (real
  `models/smollm2.gguf`, skipped gracefully if the file is absent).
- Verified: `make release/test/debug` green on gcc and clang (zero new warnings), plus a CMake
  sanity build (`cmake --build`, all targets including `test_speculative`) — all clean, only
  pre-existing third-party (`stb_image_resize2.h`) and pre-existing test-file warnings present,
  nothing from this stage's files. Golden-output check (`models/smollm2.gguf`, "What is the
  capital of France?", `--max-tokens 16 --temperature 0`) unchanged on both compilers' debug
  (ASan/UBSan) builds: "The capital of France is Paris." at 7 tokens.
  Real-model end-to-end `--draft-model` check **not performed this stage**: the only model
  present in `models/` is `smollm2.gguf` itself (`Smollm2 135M 8k Lc100K Mix1 Ep2`, confirmed via
  its own GGUF metadata) — the SmolLM2 family's smallest published size is 135M, so no smaller
  same-tokenizer sibling exists to use as a draft model without downloading a same-size or larger
  model, which would demonstrate nothing about draft/verify speedup. Per the plan's own explicit
  instruction ("if none is readily available, flag this to the user rather than guessing a
  mismatched-vocab model"), this is flagged rather than worked around; correctness is otherwise
  fully covered by the synthetic-model equivalence test above, and the honest real-model
  speedup measurement remains outstanding pending a usable draft model.
- Why: Stage 5 of the user-approved Phase 18 plan.
- Areas: `include/speculative/{draft_model,accept_reject,spec_decode}.h`,
  `src/speculative/{draft_model,accept_reject,spec_decode}.c` (new), `src/cli/main.c`,
  `include/cli/repl.h`, `src/cli/repl.c`, `include/speculative/spec_scratch.h`,
  `src/speculative/spec_scratch.c`, `src/transformer/generate.c`, `tests/test_speculative.c` (new),
  `CMakeLists.txt`.

### 2026-09-22 — Phase 18 (speculative decoding) Stage 4: `--draft-model` / `--spec-length` CLI flags
- What: `include/cli/args.h` — `CliArgs.draft_model_path` (`char *`, default `NULL`) and
  `CliArgs.spec_length` (`int`, default 5). `src/cli/args.c` — `--draft-model <path>` (string flag,
  mirrors `--proj`'s pattern) and `--spec-length <N>` (validated int flag, mirrors `--port`'s
  pattern, rejecting `<= 0`), plus a new `"\nSpeculative decoding:\n"` `print_usage()` section
  documenting both flags, the draft/verifier tokenizer-match requirement, GGUF-only draft models,
  and the linear-attention-model refusal. `draft_model_path` defaults to `NULL` — the *only* way
  to enable speculative decoding is passing `--draft-model` explicitly; there is no default or
  embedded draft-model path, per the user's original hard requirement for this feature.
- New test `tests/test_args.c` (13 assertions) — no `parse_args()` test coverage existed at all
  before this stage; scoped here to the two new flags per the plan's Stage 4 requirement (a
  broader CLI-arg test sweep for the many pre-existing flags is a separate, real gap, out of scope
  for this change). Covers: flag sets the value, default when omitted, `--spec-length 0` and
  negative values rejected, missing value after either flag rejected.
- Verified: `make release/test/debug` green on gcc and clang, zero new warnings; `test_args` also
  builds and passes via the CMake test target (auto-discovered, no `CMakeLists.txt` change
  needed). No behavior change yet — `main.c` doesn't read `draft_model_path`/`spec_length` until
  Stage 5.
- Why: Stage 4 of the user-approved Phase 18 plan.
- Areas: `include/cli/args.h`, `src/cli/args.c`, `tests/test_args.c` (new).

### 2026-09-22 — Phase 18 (speculative decoding) Stage 3: factor GGUF model loading out of `main()`
- What: `include/cli/model_load.h` + `src/cli/model_load.c` (new) — `load_gguf_model()`, the
  GGUF-only half of main()'s old inline model-load block (mmap → GGUF header → Config/MoEConfig →
  weight alloc/load → KV-strategy sizing → RunState + MLA/Qwen3.5/Qwen3-MoE state allocation),
  returning a `LoadedModel` bundle. Takes `is_primary`: true (the verifier, main()'s only caller
  this stage) prints the usual load/config/profiler output and sizes the KV cache from free RAM;
  false (a future draft-model caller, Stage 5) loads silently and sizes context from a hint instead
  — a draft model never needs a large context, and `tn_hardware_profile_set_model_bytes()` must
  only ever reflect the verifier. `main.c`'s native raw-ternary `.bin` path is untouched in its own
  format-specific logic (config_read/weights_map) but now carries its own copy of the
  KV-strategy/RunState-allocation tail that used to be shared code after the format if/else —
  native `.bin` models have no draft-model use case, so `load_gguf_model()` doesn't cover them.
- Found and fixed a real, pre-existing latent bug while writing `loaded_model_free()`: its doc
  comment ("safe to call on a zeroed LoadedModel") requires `mapped_file_close()` to truly be
  safe on a zero-initialized `MappedFile` — but `mapped_file_close()`'s own existing doc comment
  already claimed exactly that, and it was FALSE: a zeroed struct has `fd == 0` (not -1) until
  `mapped_file_open()` has run, so `if (mf->fd >= 0) close(mf->fd)` would silently close fd 0
  (stdin). No existing call site ever triggered it (all guard on a prior successful open), making
  this session's `loaded_model_free()` the first real caller to rely on the promise. Fixed by
  gating the fd teardown on `mf->data` (only ever set together with `fd` on the single success
  path) in `src/memory/mapped_file.c`; added a regression test in `tests/test_mmap.c` that closes
  a zeroed `MappedFile` and asserts stdin's fd is still open afterward.
- Verified: golden-output equivalence — built the pre-Stage-3 commit (`69be1a5`) in a separate git
  worktree, ran the "What is the capital of France?" prompt (`--temperature 0`) against both
  binaries on the real SmolLM2-135M-Instruct GGUF demo model, diffed the full output with only
  hardware-measurement lines (free RAM/bandwidth/ceiling, which vary run-to-run regardless of
  code) excluded — zero differences, including the generated text itself
  ("The capital of France is Paris."). `make release/test/debug` green on gcc and clang, zero new
  warnings. CMake sanity build green (`project-zero` executable + all test targets).
- Why: Stage 3 of the user-approved Phase 18 plan — `load_gguf_model()` is what Stage 5's draft
  model loader will call (`is_primary=false`) to load a second, smaller GGUF model alongside the
  verifier with zero duplicated GGUF-parsing code.
- Areas: `include/cli/model_load.h` (new), `src/cli/model_load.c` (new), `src/cli/main.c`,
  `src/memory/mapped_file.c` (bugfix), `tests/test_mmap.c`, `CMakeLists.txt`.

### 2026-09-22 — Phase 18 (speculative decoding) Stage 2: `transformer_forward_batch()`
- What: `include/speculative/spec_scratch.h` + `src/speculative/spec_scratch.c` (new) — the
  `SpecBatchScratch` N-token-wide buffer bundle, owned entirely outside `RunState` so every
  existing single-token caller is untouched. `attention_forward_batch()` (`attention.c`, dispatches
  to `mla_attention_forward_batch()`/`qwen3moe_attention_forward_batch()`/a generic dense-GQA batch
  path, or refuses with the new `TN_ERR_UNSUPPORTED` for `has_linear_attn` models),
  `ffn_forward_batch()` (`ffn.c`, dense path fully batched, MoE path falls back to N sequential
  `moe_ffn_forward()` calls — documented limitation), and `transformer_forward_batch()`
  (`forward.c`) orchestrating embed → batched-layer-loop → per-token final RMSNorm → batched
  classifier matmul into a caller-owned `logits_out` buffer. `tn_dense_matmul_dispatch_batch()`
  added to `dense_matmul_dispatch.h` (F16 gets a real batch kernel; Q4_K/Q4_K_X8/Q2_0/F32 fall back
  to N sequential calls, matching Stage 1's documented scope).
- New test `tests/test_forward_batch.c` (23 assertions across 4 sub-tests): synthetic dense, MLA,
  and Qwen3-MoE (QK-norm) models, asserting `transformer_forward_batch()`'s output is
  bit-tolerance-identical to N sequential `transformer_forward()` calls (the teacher-forcing
  equivalence the whole feature depends on), plus a negative test confirming `has_linear_attn`
  models get a clean `TN_ERR_UNSUPPORTED` refusal, not a crash or silent wrong answer.
- Found and fixed a real, pre-existing production bug while debugging this test's Qwen3-MoE case:
  the AVX-512 8-wide tail of the BF16 (`parallel_matmul.c`) and F16 (`matmul_f16.c`) classifier
  matmul kernels silently dropped one of four horizontal-sum lanes for any `n` in `[8,15]` — see
  `docs/ai/mistakes.md`'s 2026-09-22 entry for the full root-cause writeup. Fixed both call sites;
  confirmed via full grep of every `_mm_movehl_ps` call site in `src/math/` that no other instance
  of the same bug pattern exists elsewhere. Also fixed a test-construction gap (all three synthetic
  models left `rope_yarn_attn_factor` at its zeroed default, degenerating RoPE to all-zero output
  in every test) so the equivalence tests actually exercise real RoPE rotation.
- Verified: `make release/test/debug` green on gcc and clang with zero new warnings; a `cmake
  --build` sanity pass confirms `CMakeLists.txt`'s new `SPECULATIVE_SOURCES` stays in sync. That
  same CMake pass also caught an unrelated, pre-existing bug: `src/math/ternary_matmul_lut_avx512bw.c`
  was missing from `CMakeLists.txt` entirely (present in the Makefile's `AVX512_TUS` since it was
  added, never ported to CMake), breaking the CMake build for `test_ternary_lut_avx512bw` — see
  `docs/ai/mistakes.md`'s 2026-09-22 entry. Fixed in the same pass.
- Why: Stage 2 of the user-approved Phase 18 plan — the load-bearing correctness proof (batched
  forward pass matches sequential forward pass, architecture-by-architecture) that Stages 3-6
  (CLI wiring, draft-model loading, accept/reject loop) build on.
- Areas: `include/speculative/spec_scratch.h` (new), `src/speculative/spec_scratch.c` (new),
  `include/transformer/forward.h`, `src/transformer/forward.c`, `include/transformer/attention.h`,
  `src/transformer/attention.c`, `include/transformer/mla_attention.h`,
  `src/transformer/mla_attention.c`, `include/transformer/qwen3moe_attention.h`,
  `src/transformer/qwen3moe_attention.c`, `include/transformer/ffn.h`, `src/transformer/ffn.c`,
  `include/transformer/dense_matmul_dispatch.h`, `include/core/error.h`, `src/core/error.c`,
  `src/math/parallel_matmul.c`, `src/math/matmul_f16.c` (bugfix), `tests/test_forward_batch.c`
  (new), `CMakeLists.txt`.

### 2026-09-22 — Phase 18 (speculative decoding) Stage 1: batched GEMM kernels
- What: `include/math/batched_matmul.h`, `src/math/batched_matmul.c` (ternary-packed),
  `src/math/batched_matmul_f16.c` (F16), `src/math/batched_matmul_classifier.c` (BF16/INT8/INT4).
  Each computes N candidate-token activations against one weight matrix in a single call instead
  of N separate single-vector calls, so each weight row is read from RAM once (stays resident in
  L1/L2 across the token loop) instead of N times -- the actual mechanism that makes speculative
  decoding's batched verify step cheaper than N normal forward-pass steps on this
  memory-bandwidth-bound engine. Portable C, correctness-first (no new ISA-tuned SIMD tiers this
  pass -- flagged as a documented Phase 18-B follow-up, matching the already-agreed
  MoE-FFN-batching and NEON-tier deferrals in this project's history).
- New test `tests/test_batched_matmul.c` (6 assertions): each batched kernel vs. N calls to its
  existing single-vector reference. Caught two real test-authoring bugs before they'd have masked
  real kernel bugs: (1) the ternary reference path initially called
  `parallel_ternary_matmul_packed()` without `tn_simd_init()` first, segfaulting on a NULL
  dispatch-table function pointer; (2) after fixing that, it still failed -- this dev machine has
  AVX-512 VNNI, so the dispatch-selected reference kernel quantizes activations to int8
  internally (~1% error vs. float32), which the batched kernel (plain float, no quantization)
  correctly does NOT match at a tight tolerance. Fixed by comparing against the exact float32
  scalar reference (`ternary_matmul_packed()`) directly, bypassing dispatch entirely -- the same
  fix `tests/test_packed_weights.c` already applied for the identical reason, per its own comment.
- Verified: `make release/test/debug` green on gcc and clang, zero new warnings; a `cmake --build`
  sanity pass confirms the three new files (added to `CMakeLists.txt`'s `MATH_SOURCES`) stay in
  sync with the Makefile's auto-discovery.
- Why: user chose Phase 18 (speculative decoding) as the next feature, explicitly requiring a
  real batched forward pass (not a sequential-verify scaffold) and a configurable
  `--draft-model` CLI path (never embedded). Full staged plan at
  `docs/architecture/IMPLEMENTATION_PLAN.md`'s Phase 18 section (to be updated at Stage 6) and
  the session's approved plan file. This is Stage 1 of 6.
- Areas: `include/math/batched_matmul.h` (new), `src/math/batched_matmul.c` (new),
  `src/math/batched_matmul_f16.c` (new), `src/math/batched_matmul_classifier.c` (new),
  `tests/test_batched_matmul.c` (new), `CMakeLists.txt`.

### 2026-09-21 — Implemented the missing plain-NEON ternary matmul kernel (Phase 3.5)
- What: `src/math/ternary_matmul_packed_neon.c` (new) — fused unpack+matmul for 2-bit packed
  ternary weights using plain NEON (`vld1q_f32`/`vaddq_f32`/`vsubq_f32`/`vceqq_s32`), filling a
  dispatch tier `simd_dispatch.c` had documented ("NEON — stub, always compiled for ARM") but
  never actually implemented. Wired into `include/math/ternary_matmul_packed.h`,
  `simd_dispatch.c`'s dispatch table (between ARM dotprod and scalar) and its two stale comments,
  and `CMakeLists.txt`'s `MATH_SOURCES`.
- Why: user's instruction to continue implementation-phase work on CPU ternary. Found by auditing
  `IMPLEMENTATION_PLAN.md`'s Phase 3 against the real `src/math/` tree and the dispatcher's own
  code — any ARMv8-A CPU without the dotprod extension (Raspberry Pi 4, older Graviton, most
  ARMv8.0/8.1 boards) was silently running the engine's hottest function at scalar (1 MAC/cycle)
  speed instead of the documented NEON tier (4 MACs/cycle).
- Verified: new `test_neon_packed_matmul_matches_scalar` in `tests/test_packed_weights.c` (mirrors
  the existing AVX2 direct-kernel test); compiles to an empty TU and SKIPs correctly on this
  x86_64-only dev environment; full release/test/debug green on gcc and clang; `cmake --build`
  sanity pass confirms CMake/Makefile stay in sync. Not verified on real ARM hardware this pass
  (flagged, not claimed) — see `mistakes.md` 2026-09-21 for full detail and the honest
  not-yet-verified-on-real-ARM caveat.
- Areas: `src/math/ternary_matmul_packed_neon.c` (new), `include/math/ternary_matmul_packed.h`,
  `src/math/simd_dispatch.c`, `CMakeLists.txt`, `tests/test_packed_weights.c`,
  `docs/architecture/IMPLEMENTATION_PLAN.md` (Phase 3.4/3.5 corrected to describe what actually
  shipped — the Phase 10.5 packed-weight design, not the original unpacked-`int8` one).

### 2026-09-21 — Fixed a macOS-only test portability bug (`/etc/hostname` doesn't exist there)
- What: re-triggering `ci.yml` after the RLIMIT_AS fix (below) still failed `Build & Test (macOS)`, this
  time in `test_cmd_exec_adversarial`'s `test_symlink_escape_now_blocked` — it hardcoded a symlink to
  `/etc/hostname` as an "outside CWD" target, but that file doesn't exist on macOS/XNU. The production
  `path_escapes_cwd_via_symlink()` check was correct throughout (a dangling symlink can't leak data); only
  the test's fixture assumption was wrong.
- Fixed: the test now `mkstemp()`s its own ephemeral outside-CWD target under `/tmp` instead of assuming a
  system path exists, and cleans it up. 69/69 assertions pass; full release/test/debug green on gcc and
  clang. See `mistakes.md` 2026-09-21 for full detail.

### 2026-09-21 — Corrected RLIMIT_AS defense-in-depth claim after a real macOS CI failure exposed it as false
- What: manually triggering `ci.yml` (`workflow_dispatch`, after the fix below) surfaced a real
  `Build & Test (macOS)` failure: `test_rlimit_as_actually_enforced` — the XNU kernel does not enforce
  `RLIMIT_AS` on macOS/Darwin, unlike Linux (confirmed via the sibling `RLIMIT_CPU` test passing on the
  same runner in the same run, isolating the gap to address-space limits specifically).
- Fixed: `src/agent/cmd_exec.c`'s comment on the `setrlimit(RLIMIT_AS, ...)` call no longer claims
  blanket "defense-in-depth" — it now states plainly that the 256 MiB cap is a no-op on macOS and the
  parent's cooperative timeout/SIGKILL loop is the only real backstop there. `tests/test_cmd_exec_rlimits.c`'s
  `test_rlimit_as_actually_enforced` now skips gracefully under `#ifdef __APPLE__` instead of burning 15s
  and real unbounded memory growth on CI to reconfirm a known, documented negative every run.
- Explicitly deferred (not silently dropped): a real Darwin memory watchdog (poll `task_info()`/
  `proc_pidinfo`, kill on RSS threshold) is a genuine architectural addition, flagged rather than built
  in this pass. See `mistakes.md` 2026-09-21 for full detail, including the meta-lesson that this
  Linux-only dev environment cannot catch macOS-kernel-specific gaps — only real CI on a macOS runner can.

### 2026-09-21 — TS-2.6 API concurrency verification; fixed ci.yml never actually running
- What: `tests/e2e_api_concurrency.sh` (TS-2.6) verifies the API server's `generation_mutex` trylock
  serialization (a second concurrent request gets 429 while the first is in flight, never blocks) and
  that `FSMState` (stack-local per call) never leaks grammar progress between sequential JSON-mode
  requests of different shapes. 6/6 assertions pass against a real model.
- Found and fixed: `ci.yml`'s push/PR triggers are scoped to `branches: [master, main]`, so it had never
  run for any commit pushed to this session's feature branch. Added `workflow_dispatch: {}` (additive,
  doesn't change the existing triggers) so it can be verified directly. See `mistakes.md` 2026-09-21.

### 2026-09-19 — TS-3.2/TS-3.3: closed PATH-hijacking gap, verified rlimits, documented TOCTOU
- What: `src/agent/cmd_exec.c` gains `resolve_trusted_path()` — allow-listed commands now resolve
  against a fixed `{/bin, /usr/bin}` list and exec via `execv()`, never the inherited `$PATH` via
  `execvp()` (closes the "PATH hijacking" known gap). Added `tests/test_cmd_exec_rlimits.c` (TS-3.3:
  white-box verification that RLIMIT_CPU/RLIMIT_AS are actually enforced by the OS, plus the
  timeout/truncation/zero-timeout cases reachable through `execute_command()` itself) and
  `tests/test_cmd_exec_gaps.c` (TS-3.2: live PATH-hijacking regression test, AUTO_APPROVE-doesn't-
  weaken-policy verification, and TOCTOU documented as an explicitly-deferred architectural gap, not
  silently dropped).
- Verified: 12 + 6 new assertions pass, all pre-existing `cmd_exec` tests still pass, full
  release/test/debug green on gcc and clang. See `mistakes.md` 2026-09-19 for full detail.

### 2026-09-19 — CI integration: wired today's test infrastructure into GitHub Actions
- What: `make coverage` (new Makefile target); `.github/workflows/ci.yml` gains a CMake build-check job,
  a golden-output-regression job (`tests/golden_regression.sh` + `tests/e2e_json_mode.sh` against a
  cached real model), and a coverage-report job; `.github/workflows/security_audit.yml`'s "Math Kernel
  Unit Tests" TODO stub is filled in (real `ctest` run) and it gains a TSan job; new
  `.github/workflows/nightly.yml` (scheduled) runs extended grammar differential fuzzing and the
  differential-dequant-vs-real-ggml test.
- Found and fixed along the way: `tools/fuzz_config.py`'s "Run Core Fuzzer" step had been a silent
  no-op (stale binary path, swallowed exception, exit 0) for an unknown period — see `mistakes.md`
  2026-09-19.
- Verified: every underlying command run and confirmed locally (GitHub Actions itself can't run in this
  environment); full `release`/`test`/`debug` still green on gcc and clang after the Makefile change.

### 2026-09-18 — TS-2.3/2.4: added E2E JSON-mode test (CLI matrix + API response_format + non-JSON regression)
- What: `tests/e2e_json_mode.sh` covers the CLI `--json` flag across temperature {0.0, 0.7, 1.5},
  max_tokens (including a forced-truncation case), JSON-friendly/adversarial/prompt-injection prompts;
  the API's `response_format:{"type":"json_object"}` for both streaming and non-streaming; and a
  non-JSON regression check on both the CLI and API paths. 17/17 pass against a real model. No
  production bugs -- two test-tool bugs found and fixed (see `mistakes.md` 2026-09-18): truncation
  detection needed `>=` not `==` against the reported token count, and the server-readiness poll needed
  a ~60s budget, not 10s.

### 2026-09-18 — TS-2.2: added a real-vocab (49152-token) token-masking correctness check; no production bugs, confirms fsm.c/grammar_json.c correct
- What: `tools/fsm_real_vocab_check.c` loads the real embedded tokenizer from a GGUF model file and
  drives `fsm_compute_token_mask`/`fsm_advance` through 18 realistic JSON documents (all number forms,
  strings with escapes/unicode, nested objects/arrays), checking every case from the test plan: the
  no-deadlock invariant, EOS gating (exact equivalence with a trial-finalize, not an assumed shape),
  the scratch-copy non-destructive invariant, and multi-byte/byte-level-BPE token consistency.
- Result: 637/637 assertions pass against a real 49152-token vocab (gcc and clang, no warnings) — this
  run found two false assumptions in the *test itself* (fixed), not in the production code. See
  `mistakes.md` 2026-09-18 for the two subtleties (number-grammar closeability without finalize; a
  mid-number position can be a legitimate EOS-eligible stopping point).

### 2026-09-18 — TS-2.1: added grammar differential fuzzer, found and fixed a real JSON leading-zero bug
- What: `tools/grammar_json_verdict.c` (batch C harness driving the real `json_grammar_step`/
  `json_grammar_finalize`) + `tools/fuzz_grammar_json.py` (generator + differential comparison against
  `json.loads`, plus a prefix-truncation asymmetry check). Immediately found that the PDA accepted
  leading-zero numbers (`"01"`, `"09"`) as valid JSON, which RFC 8259 forbids and `json.loads` correctly
  rejects. Fixed with a new `JSON_ST_NUM_INT_ZERO` state (`include/sampling/grammar.h`,
  `src/sampling/grammar_json.c`) that, unlike `JSON_ST_NUM_INT`, does not accept a further digit after a
  leading `0`. Added `test_leading_zero_numbers_rejected` regression test.
- Verified: 0 disagreements across ~61,000 fuzzed candidates (5 seeds), 0 prefix-asymmetry violations;
  end-to-end confirmed on a real model with `--json`; full release/test/debug green on gcc and clang.
  See `mistakes.md` 2026-09-18 for full RCA.

### 2026-09-18 — TS-3.1 sandbox adversarial corpus: fixed a real exit-code bug + closed the symlink-escape gap
- What: `tests/test_cmd_exec_adversarial.c` (TS-3.1) table-drives the full adversarial argument corpus
  from the test plan against `src/agent/cmd_exec.c`. Found and fixed two real issues along the way:
  (1) `execute_command()` could report exit code 0 for a command that actually failed, because the
  read loop's pipe-EOF branch broke out without ever calling `waitpid()` — fixed by reaping the child
  there too. (2) The documented "symlink escape" known gap (a relative name that is itself a symlink
  pointing outside the CWD bypassed the lexical `..`/absolute-path check) is now closed: added
  `path_escapes_cwd_via_symlink()`, a `realpath()`+`getcwd()` prefix check.
- Affected: `src/agent/cmd_exec.c`, `include/threading/thread_pool.h` unaffected (separate fix earlier
  today). Needed `_DEFAULT_SOURCE` for `realpath()` under strict `-std=c99` on clang (gcc didn't need it).
- Verified: `test_cmd_exec_adversarial` 69/69, `test_cmd_exec` 22/22, full release/test/debug green on
  gcc and clang. See `mistakes.md` 2026-09-18 for full detail.

### 2026-09-18 — TS-5.3: added `make test-tsan`, found and fixed a real thread-pool data race
- What: added `CFLAGS_TSAN`/`LDFLAGS_TSAN` and a `make test-tsan` target (`Makefile`) scoped to the
  thread pool, parallel matmul, and API server concurrency surfaces (`audit_threadpool_stress`,
  `test_threading`, `test_api_server`, `test_q4k_x8_matmul`, `test_q2_0_matmul`) — TSan was previously
  entirely missing from this project's sanitizer coverage.
- Found: `ThreadPool.shutdown` (`include/threading/thread_pool.h`) was a plain `bool` read without the
  mutex in `worker_entry()`'s lock-free spin fast path while written under the mutex in
  `threadpool_destroy()` — a real data race (undefined behavior, not just a TSan nag) that could in
  principle let an optimizing compiler hoist the read out of the spin loop and hang shutdown. Fixed by
  making it `atomic_bool` with explicit acquire/release ops at every site, matching the struct's
  existing atomics. See `mistakes.md` 2026-09-18 for full details.
- Verified: `make test-tsan` now reports 0 races on gcc and clang; full `release`/`test`/`debug` still
  green on both compilers after the fix.

### 2026-09-18 — TS-1.1 differential dequant testing vs real ggml: found and fixed a genuine IQ4_NL bug + a Makefile build-staleness bug
- What: built a pinned llama.cpp/ggml reference (`4fea119de30f6a923992780f6fd5ccb0bee5d47d`) and wrote
  `tools/difftest_dequant.c` (TS-1.1), which quantizes a deterministic tensor with ggml's real
  `ggml_quantize_chunk()` and compares ggml's real `dequantize_row_<type>()` against this repo's
  `gguf_dequant_<type>()` for bit-exact equality across all 20 non-trivial types.
- Found: `IQ4_NL` used interleaved-pair nibble packing instead of ggml's split-half layout (this repo's
  own `IQ4_XS` decoder already used the correct layout for the same codebook). Fixed in
  `src/core/gguf_quant.c`; added regression coverage in `tests/test_gguf_quant_new_formats.c`
  (`test_iq4_nl_single_block`). All 20 types now bit-exact; see `mistakes.md` 2026-09-18 for full RCA
  and its relation to the 2026-09-17 open degenerate-output bug.
- Found (while validating the fix via `make release && make test && make debug`): `make debug` run
  after `make release` silently links stale, non-sanitized objects (0 ASan/UBSan symbols) because
  `build/%.o` paths are shared across CFLAGS variants and Make only checks mtimes. Fixed in `Makefile`
  with a `build/.variant` stamp that forces a clean rebuild on variant switch. See `mistakes.md`
  2026-09-18 for details. Verified release/test/debug all green, gcc and clang.
- Added: `tests/test_gguf_geometry.c` (TS-1.2, byte-exact geometry assertions via the real
  `gguf_read_header()` parsing path, 153 assertions) and `tools/difftest_dequant.c` (not a `tests/*.c`
  file — depends on an external llama.cpp checkout at `/tmp/llama-ref`, run manually, not part of
  `make test`).
- Closed the 2026-09-17 open bug (dense llama-arch models with IQ4_NL/IQ4_XS/Q3_K weights producing
  degenerate repeating-token output): re-downloaded `bartowski/SmolLM2-135M-Instruct-GGUF`'s Q3_K_S and
  IQ4_XS variants (TS-4 repro) and re-ran the exact original prompts after the IQ4_NL fix — both now
  produce fully coherent, correct output at `--temperature 0` with no degeneration over 40 tokens. The
  nibble-packing bug was the entire root cause.

### 2026-09-17 — Agent sandbox hardening: argument-level exec policy (Tier 1 item 3)
- What: `src/agent/cmd_exec.c`'s allow-list only ever checked the command *name*
  (echo/ls/cat/pwd/uname/date/id), never its arguments -- `cat`/`ls` could read any file the
  process could read, and a deployment with `PROJECT_ZERO_AGENT_AUTO_APPROVE=1` set gets zero
  human review of that before it runs (see `user_approval.c`). Added
  `exec_policy_allows_args()`: confines `cat`/`ls` path arguments to the CWD subtree (no
  absolute paths, no `~`, no `..` traversal segment), restricts `date` to read-only forms (no
  args or `+FORMAT` only, blocking `-s`/`--set`). Added `setrlimit(RLIMIT_CPU/RLIMIT_AS)` in
  the forked child as defense-in-depth independent of the parent's own timeout loop.
- Correction to the architecture doc's own framing: `CPU_LLM_TERNARY_ENGINE.md` calls the
  current exec path "terrifyingly dangerous" and frames it as `popen()`-based; it's actually
  `fork()`+`execvp()` (no shell), so there was never a shell-metacharacter injection vector --
  the real, confirmed gap was argument-level path confinement, not shell injection. Corrected
  in `docs/architecture/IMPLEMENTATION_PLAN.md`'s Phase 14 section.
- Verification: 7 new assertions in `tests/test_cmd_exec.c` (path confinement, ".." detection
  including the "not actually traversal" edge cases like `"..."`/`"foo..bar.txt"`, the `date`
  restriction, confirming unrelated allow-listed commands aren't accidentally over-restricted,
  and an end-to-end check that `execute_command()` itself -- not just the policy function in
  isolation -- rejects `cat /etc/hostname`). Not verified via live LLM tool-call elicitation
  (coaxing a real small model into emitting a malicious `<exec>` tag deterministically isn't a
  reliable test) -- the security boundary itself is deterministic and fully covered by direct
  unit/integration tests of the sandbox.
- Why: user's `/goal` — Tier 1 item 3, completing all three Tier 1 items.
- Areas: `include/agent/cmd_exec.h`, `src/agent/cmd_exec.c`, `tests/test_cmd_exec.c`,
  `docs/architecture/IMPLEMENTATION_PLAN.md`.

### 2026-09-17 — Phase 20: Grammar-constrained JSON-mode decoding
- What: implemented grammar-constrained decoding for JSON output, wired into the CLI (`--json`
  flag, REPL `/json` toggle) and the API (`"response_format": {"type": "json_object"}`, matching
  OpenAI's actual request schema). Deliberately built a JSON-specific pushdown automaton
  instead of the plan's generic flat-FSM/BNF-compiler design — a flat FSM (no stack) cannot
  represent JSON's real, unbounded-nesting grammar without hard-coding a max depth, which the
  project's own "no hardcoding" rule exists to avoid. Full rationale and file map in
  `docs/architecture/IMPLEMENTATION_PLAN.md`'s Phase 20 section.
- Verified against a real downloaded model (`bartowski/SmolLM2-135M-Instruct-GGUF`, Q8_0), both
  via the CLI and the live API server: `response_format=json_object` produced
  `{"fruit_name": "apple", "fruit_color": "red", "fruit_calories": 500}` (clean, parses with
  `json.loads`), vs. the same prompt without it producing a stray ` ```json ` fence plus
  trailing prose that would break a naive parser.
- One related, deliberately-deferred observation from that testing: the CLI's startup
  banner/hardware-profile/model-config diagnostics print to stdout (not stderr), so
  `--json`'s own output is clean but piping `adaptive_ai_engine --json ... | jq` still needs to
  skip the banner first. Fixing that means auditing/redirecting many pre-existing `printf()`
  call sites in `src/cli/main.c` unrelated to this feature — flagged here rather than done as a
  drive-by change in this pass; the API path (already wired, returns clean structured JSON with
  no stdout concern at all) is the better-suited integration point for programmatic use anyway.
- Not wired into `src/agent/agent_loop.c` (which has its own, separate sampling cascade) --
  which part of an agentic turn should be JSON-constrained is a real design decision, not an
  oversight; left for a follow-up rather than guessed at.
- Why: user's `/goal` — Tier 1 item 2.
- Areas: `include/sampling/{grammar,fsm,constrained_sample}.h` (new),
  `src/sampling/{grammar_json,fsm,constrained_sample}.c` (new), `tests/{test_grammar_json,
  test_fsm}.c` (new, 47+25 assertions), `include/transformer/generate.h` + `src/transformer/
  generate.c` (new `json_mode` parameter), `include/cli/args.h` + `src/cli/{args,main,repl}.c`,
  `include/api/chat_request.h` + `src/api/{json_parse,http_server}.c`, `CMakeLists.txt`
  (SAMPLING_SOURCES), `docs/architecture/IMPLEMENTATION_PLAN.md`.

### 2026-09-17 — Phase 37 complete (all 16 GGUF quant sub-formats) + real-model test surfaced a new open bug
- What: implemented Q4_1, Q8_1, Q8_K, IQ2_XXS/IQ2_XS/IQ2_S, IQ3_XXS/IQ3_S, IQ1_S/IQ1_M, IQ4_XS dequant
  functions (`src/core/gguf_quant.c`), completed the `GGUFType` enum, extracted BF16 dequant, and fixed
  a real bug found along the way (`gguf_block_size(Q8_1)` in `gguf_reader.c` was 40 bytes, should be 36 —
  the plan doc's own "d fp32 + s fp32" field description was wrong, both are fp16). All codebook tables
  for the IQ-family (iq1s_grid, iq2xxs/xs/s_grid, iq3xxs/s_grid, ksigns_iq2xs) were extracted
  programmatically from a freshly-fetched copy of llama.cpp's `ggml-common.h`, not hand-transcribed, to
  avoid errors across ~2500 hex table entries. New `tests/test_gguf_quant_new_formats.c` (64 assertions,
  ground-truth hand-computed expected values, not self-consistency checks). Also corrected two
  IMPLEMENTATION_PLAN.md mismarks found along the way: 37.2 (Q3_K) and 37.9 (IQ4_NL) were already fully
  implemented but marked "pending" — same doc-lag pattern as the earlier progress-audit session.
- Real-model testing (per explicit user instruction to test every substep against downloaded models, not
  just synthetic fixtures): downloaded 4 variants of `bartowski/SmolLM2-135M-Instruct-GGUF` (Q8_0, Q4_0,
  Q3_K_S, IQ4_XS). Q8_0/Q4_0 work correctly; Q3_K_S/IQ4_XS produce degenerate repeating-token output.
  Spent significant additional effort proving the new dequant code is NOT the cause (bit-exact verified
  against real file bytes at multiple tensor positions, matching an independent reimplementation of
  llama.cpp's actual algorithms) before concluding the root cause is elsewhere and logging it as an open,
  unresolved bug rather than either silently shipping a false "tested and working" claim or burning
  unbounded further time chasing it single-session. Full writeup: `docs/ai/mistakes.md` 2026-09-17 entry.
- Why: user's `/goal` — "complete tier 1 [doc-hygiene items already done + Phase 37 + grammar decoding +
  agent sandbox hardening]. Continuously keep testing every substeps using models downloaded sequentially."
- Areas: `src/core/{gguf_quant,gguf_loader,gguf_reader}.c`, `include/core/{gguf_quant,gguf_reader}.h`,
  `tests/test_gguf_quant_new_formats.c` (new), `docs/architecture/IMPLEMENTATION_PLAN.md`,
  `docs/ai/mistakes.md`. Models downloaded to `models/` for testing, deleted after (not committed,
  `models/` is gitignored).

### 2026-09-17 — IMPLEMENTATION_PLAN.md doc-hygiene sweep (progress audit follow-up)
- What: a full architecture/implementation-plan progress audit (live `make release`/`make test`
  run + cross-referencing `docs/architecture/IMPLEMENTATION_PLAN.md` against actual `src/`/
  `tests/`/`tools/` contents and the companion `docs/architecture/CPU_LLM_TERNARY_ENGINE.md`)
  found the plan doc had stalled updating its header-level ✅ marks around Phase 16-S/K-5, even
  though Phases 10, 11, 12, 13, 15, 16-D, 16-E, 17 (correctness only — perf still open), 24
  (YaRN — the single biggest miss, fully shipped with zero prior acknowledgment), 34.2b, 34.5,
  and 35 were all implemented, tested, and in some cases already documented as done in
  `CPU_LLM_TERNARY_ENGINE.md`'s own "Implementation Record" sections. Added ✅ markers with
  evidence (file paths, test files, decision-log dates) to all 12 headers. Also found and fixed
  a genuine cross-doc inconsistency: `IMPLEMENTATION_PLAN.md`'s numeric "Phase 22" (unbuilt
  Mamba/RWKV state-space support) collided with `decision-log.md`/`mistakes.md`/
  `change-trace.md`'s own pervasive use of "Phase 22" (sub-phases 22.0-22.5) for the
  already-shipped Web UI & API/DX hardening work — renamed the plan doc's phase to "22-SSM"
  with an explicit disambiguation note pointing at the other three docs, rather than touching
  their historical entries. (One earlier claim from the audit subagent — that Phase 15's header
  had a mojibake character instead of a ✅ — was checked and found to be a false positive from
  reading raw UTF-8 bytes via `cat -A`/`grep`; the header already had a correct ✅, left as-is.)
- Why: `docs/ai/tool-sync-policy.md`/`.claude/rules/docs.md` call for proactively keeping
  `docs/ai/**` and related canonical docs synced with reality, without being asked per-instance;
  user explicitly asked for this sweep after reviewing the audit.
- Areas: `docs/architecture/IMPLEMENTATION_PLAN.md` only (doc-only change, no engine code
  touched). No new bugs found beyond what the audit's "known open risks" list already covered
  (MoE perf gap, Qwen3-8B dense throughput gap, issue #32 segfault, classifier re-benchmark,
  pre-2026-07-17 ceiling claims needing re-verification — all pre-existing and already tracked
  elsewhere, not introduced by this sweep).

### 2026-08-04 — DeepSeek MoE benchmark run: project-zero vs colibri vs llama.cpp
- What: user asked to run DeepSeek MoE on project-zero, colibri (`shifulegend/colibri`), and
  llama.cpp and report results. Found colibri has no DeepSeek-arch loader (only GLM-5.2/Inkling/
  Kimi K3/OLMoE, one engine per family — DeepSeek referenced only as prior-art in `colibri.c`)
  and project-zero has no OLMoE-arch loader (`gguf_loader.c`'s MoE dispatch only special-cases
  `deepseek2`/`qwen35`/`qwen3moe`; an `olmoe`-arch GGUF hard-fails in the generic dense loader).
  Ran two pairwise comparisons instead of one 3-way table, both anchored on llama.cpp: (1)
  DeepSeek-V2-Lite-Chat Q4_K_S on project-zero (4.07 tok/s avg) vs llama.cpp (12.87 tok/s), T=4;
  (2) OLMoE-1B-7B-0924-Instruct on colibri (0.63 tok/s avg, 0.31-0.90 range) vs llama.cpp
  (27.50 tok/s), T=4. Full methodology, raw logs, and caveats (different CPU than the standing
  `BENCHMARK_SUMMARY.md` record; colibri's streaming design is built for disk-resident
  100B+-scale models, not this 6.9B one) in `benchmark_results/deepseek_moe_2026-08-04/README.md`.
- Why: user request, made directly in this session.
- Areas: `benchmark_results/deepseek_moe_2026-08-04/**` (new). No engine code changed — this was
  a measurement run, not a fix; the memory-bandwidth-bound MoE gap remains the open item tracked
  in `README.md`'s Help Wanted table and `docs/DEEPSEEK_Q8_HANDOVER.md`.
- Branch: `claude/deepseek-moe-benchmarks-j15vh5`.

### 2026-07-24 — Documented: no Claude/AI signature/attribution unless explicitly asked
- What: added a rule to `docs/ai/commit-log-guidance.md` (canonical) and mirrored it into the
  entry adapters (`CLAUDE.md`, `.claude/rules/core.md`, `.github/copilot-instructions.md`,
  `gemini/GEMINI.md`, `AGENTS.md`) — no Claude/AI signature or attribution (commit trailers,
  code comments, generated artifacts) unless the user explicitly asks for it in that instance.
- Why: user request, made directly in this session.
- Areas: docs/ai/commit-log-guidance.md, CLAUDE.md, .claude/rules/core.md,
  .github/copilot-instructions.md, gemini/GEMINI.md, AGENTS.md.

### 2026-07-24 — Full threads×SIMD×classifier sweep report (repo-only) + INT4-slower RCA
- What: full 52-config sweep report (`docs/design/reports/sweep-2026-07-24.html` +
  `.template.html`), raw CSVs (`docs/design/reports/sweep_2026-07-24/`), 5 terminal screenshots
  (`docs/design/screenshots/sweep_2026-07-24/`) — all committed in-repo, no external hosting.
- Why: user asked for a full threads×SIMD×classifier sweep of both engines with terminal
  screenshots and a final infographic, following the earlier F16/BF16 RCA below.
- Also: caught and fixed two methodology bugs found while building this report — an early-EOS
  short-generation measurement bug (fixed by moving to a 251-real-token run per config) and a
  concurrent-capture CPU-contention bug — both in `mistakes.md`. Root-caused why INT4 classifier
  measures slower than INT8/BF16 (nibble-unpack cost without AVX-512 VBMI + classifier already
  being cache-resident, so INT4's bandwidth saving buys nothing) — full analysis in
  `decision-log.md`; added as a Help Wanted item in `README.md` rather than fixed this pass.
- Areas: `docs/design/reports/sweep-2026-07-24.*`, `docs/design/reports/sweep_2026-07-24/*.csv`,
  `docs/design/screenshots/sweep_2026-07-24/*.png`, `docs/ai/mistakes.md`,
  `docs/ai/decision-log.md`, `README.md` (Help Wanted table + benchmark section notes).

### 2026-07-24 — Fixed FMA-latency-bound F16/BF16 GEMV kernels after user-requested RCA
- What: `parallel_matmul_f16` (`src/math/matmul_f16.c`) and `parallel_matmul_bf16`
  (`src/math/parallel_matmul.c`) AVX2/AVX-512 paths rewritten from a single FMA accumulator per
  row to 4 independent accumulators, matching llama.cpp/ggml's `ggml_vec_dot_f16` structure.
- Why: user asked why project-zero measured behind llama.cpp on a SmolLM2-135M F16 comparison and
  asked for an RCA before any fix. Repeated measurement showed the single-sample gap was noise at
  T=2 but a real ~13% gap at T=1 (zero thread-dispatch overhead), traced to the single-accumulator
  FMA dependency chain being latency-bound rather than throughput-bound.
- Areas: `src/math/matmul_f16.c`, `src/math/parallel_matmul.c`; `docs/ai/decision-log.md`,
  `docs/ai/mistakes.md`; `docs/design/reports/pz-vs-llamacpp-smollm2.html` (in-repo comparison
  report, moved off external artifact hosting per explicit instruction — all deliverables now
  live in the repo, nothing outside).
- Verified: 5-rep before/after T=1 and T=2 measurement (see decision-log), golden output
  unchanged, full gcc+clang release/test/debug clean, ASan/UBSan-clean real-model run.
- Branch: `claude/pr31-branding-cli-discussion-mwwe12`.

### 2026-07-24 — CLI banner always prints; Qwen3-MoE GGUF loader support added; rename deferred to roadmap
- What: (1) `tn_banner_print()` now shows the "PROJECT ZERO" banner for every invocation
  (TTY or piped/redirected), animated only in a real terminal — new `tn_banner_format_plain()`,
  new `tests/test_banner.c`. (2) Added `qwen3moe` GGUF architecture support (fixes issue #32):
  `MoEConfig.has_qk_norm`, new `src/transformer/qwen3moe_attention.c` +
  `src/core/qwen3moe_run_state.c` (dedicated buffers/KV-cache, mirroring the `qwen35`/MLA
  independent-head-dim precedent), new `weights_from_gguf_qwen3moe()` loader, new
  `tests/test_gguf_loader_qwen3moe.c` (synthetic GGUF fixture + real forward-pass token).
  (3) Documented the `adaptive_ai_engine`→`projectzero` rename as a deferred item in
  `.github/ROADMAP.md` (not implemented — research-only per explicit instruction).
- Why: (1) branding must not depend on the CLI's invocation path (user request, traced to
  `tools/make_screenshot.py` rendering redirected-stdout captures that never had a banner to
  begin with). (2) jpsoto's bug report — `qwen3moe` fell through to the generic dense loader,
  which expects `ffn_gate.weight` instead of the MoE router+stacked-expert tensors this arch
  actually has. (3) scoped/estimated in an earlier discussion; explicitly deferred, not executed.
- Areas: `src/cli/banner.c`/`.h`, `src/cli/main.c`, `tests/test_banner.c`;
  `src/core/gguf_loader.c`, `include/core/moe_config.h`, `include/core/weights.h`,
  `src/core/weights.c`, `src/transformer/attention.c`, `src/transformer/qwen3moe_attention.c`
  (+header), `src/core/qwen3moe_run_state.c`, `include/core/run_state.h`, `CMakeLists.txt`,
  `tests/test_gguf_loader_qwen3moe.c`; `.github/ROADMAP.md`; `docs/ai/decision-log.md`,
  `docs/ai/mistakes.md`, `docs/ai/project-overview.md`, `docs/design/review-2026-07-15.md`.
- Verified: `make release && make test && make debug`, gcc and clang, clean tree each time — zero
  new warnings, ASan/UBSan clean, all tests pass including the two new test files. Real-model
  golden-output verification of the Qwen3-MoE fix against the actual reported file is a tracked,
  not-yet-done follow-up (see decision-log's 2026-07-24 entry) — disk/network constraints in this
  session.
- Branch: `claude/pr31-branding-cli-discussion-mwwe12`.

### 2026-07-18 — README front door: Bonsai-27B x86 comparison promoted to hero + quick start
- What: added a hero block under the intro — the sweep3 headline claim (4.2-4.8x vs PrismML's
  own fork, 2.97 vs 0.70 tok/s @ t4, config + drift caveat stated, links to captures and the
  full section) with a copy-paste quick start (clone/build/curl model/run); intro line now
  names the Bonsai result alongside the BitNet one; `#bonsai` anchor added. Also removed the
  "95% of DRAM bandwidth ceiling" clause from the hero bullets — that figure predates the
  2026-07-17 probe fix (bandwidth was measured ~3x low, so the utilization claim doesn't
  survive re-derivation; see CEILING_CALCULATION.md §2/§5).
- Why: the Bonsai comparison is the repo's strongest current, fully-documented result; the
  README's own claim+proof rules (2026-06-20/21 decisions) require the hero to be the best
  verifiable claim with config stated and no stale numbers.
- Areas: `README.md`.
- Branch: `claude/qwen-performance-drop-rca-pepnfp`.

### 2026-07-18 — 3-axis comparison sweep vs PrismML llama.cpp fork, screenshots + infographic
- What: 18 sequential same-session runs on Ternary-Bonsai-27B (60 tok, temp 0, one host):
  project-zero threads 0.96/1.73/2.50 + four t4 sentinels 2.73-3.12; SIMD@t4
  scalar/avx2/avx512f/vnni 2.82/3.05/2.88/3.08; classifier@t4 bf16/int8/int4 2.51/2.85/3.01.
  Fork (prism branch b1-79697f2): t1-t4 0.2/0.4/0.6/0.7 — project-zero 4.2-4.8x ahead at
  every thread count. Every run captured in a pty (screenshot PNG + raw bytes,
  `benchmark_results/sweep3_2026-07-18/`); capture tool gained opt-in PZ_CAPTURE_RAW_OUT.
  Infographic: `comparison.html` (published artifact) + `comparison_infographic.png`,
  README-linked. This host was host-A-class (L3 260 MiB, 41.9 GB/s fixed-probe).
- Fork gotchas recorded: rejects --no-conversation at runtime then loops printing prompts
  forever on closed stdin (produced a 5 GB log); needs -c 4096 (default 262K ctx = ~15 GB KV
  alloc, swap-thrash) and -st for one-shot runs.
- Process lesson (mistakes-grade, recorded here): a background llama-cli with no timeout sat
  swap-thrashing ~4 h while this session waited on its completion notification — long external
  runs need explicit timeouts and liveness checks (RSS/etime), and their output must be
  streamed/tee'd, never only piped to tail.
- Areas: `benchmark_results/sweep3_2026-07-18/**`, `tools/screenshots/cli/capture.mjs`,
  `README.md`.
- Branch: `claude/qwen-performance-drop-rca-pepnfp`.

### 2026-07-17 — Ceiling push round 2: instrumentation + two evidence-based reverts + KV-line fix
- What: wired step timing into the qwen35 hybrid path (steps 4-12 + new DeltaNet steps 22/23);
  attribution: ~91% Q2_0 matmul / 6.4% scalar recurrence / <3% rest. Tried and REVERTED on
  measurement: A3a wide non-VBMI unpack (kernel is load-bound, not compute-bound — neutral)
  and sub-64-row inline dispatch (pool splitting wins even at 48 rows — slightly negative).
  Fixed the "KV Strategy: Quantized I8" line for qwen35 (F32 reality) and the ceiling doc's
  KV bound it had corrupted (32 → 128 KB/pos). Standing result unchanged: 3.56 tok/s vs 6.0
  ceiling (59%); doc now states that materially exceeding ~60% single-stream requires
  batched/speculative decode, not more kernel tuning.
- Why: user asked to aim for the ceiling; both negative results are recorded per the plan's
  "a documented dead end is a deliverable" rule (full data in CEILING_CALCULATION.md §7,
  lessons in mistakes.md).
- Verification: gcc release 0 warnings, test_q2_0_matmul 35/35 after each change and after
  each revert; interleaved same-session end-to-end A/Bs for every perf-relevant decision.
- Areas: `src/transformer/qwen35_attention.c`, `include/core/step_timing.h`,
  `src/core/step_timing.c`, `src/math/matmul_q2_0_vnni.c` (net: comment only),
  `src/cli/main.c` (KV line), `docs/architecture/CEILING_CALCULATION.md`, `docs/ai/*`.
- Branch: `claude/qwen-performance-drop-rca-pepnfp`.

### 2026-07-17 — Ceiling spec + probe fix (~3x) + Q2_0 kernel optimization (+28% end-to-end)
- What: (1) `docs/architecture/CEILING_CALCULATION.md` — full spec/audit of the tok/s ceiling
  (probe methodology, 4 computation sites, per-model byte accounting, error bounds, bridging
  matrix). (2) Fixed `probe_dram_bandwidth()`'s ~3x accounting error (3 passes timed, 1 pass of
  bytes counted) + serialized volatile reads: same host 12.0 → 41.2 GB/s measured. (3) Optimized
  `dot_q2_0_row_vnni` (per-row float vector accumulator, F16C scales; `_ref` kept for A/B):
  micro-bench 1.32-1.68x (`tools/bench_q2_0`, `make bench-q2`), end-to-end 2.74/2.80 →
  3.56/3.54 tok/s (+28%), token-identical output, on the real downloaded 7.16 GB model.
  (4) calibration.c "Speed opt" line now prints computed values (was hardcoded "(INT8, ~+36%)").
  (5) Fixed stale 18B/64 block-layout comment in matmul_q2_0.h. Corrected README + RCA claims
  built on the broken probe numbers ("2.74 was at the bandwidth wall" → ~40% of true BW; honest
  ceiling ~6-7 tok/s, current utilization 59%).
- Why: user asked for detailed ceiling documentation, an independent review, and gap-bridging;
  the probe accounting bug surfaced during the planned probe improvement.
- Verification: clean gcc release/test 46/46 green (a mixed clang/gcc `build/` from earlier
  compiler cycling first produced a bogus `test_simd_vnni` link failure — the documented
  mtime-staleness Makefile trap; clean rebuild resolved it); clang compile-checks of changed
  TUs zero-warning; interleaved same-session model A/B ×2 rounds; `TN_STEP_TIMING=1` breakdowns.
- Areas: `src/core/hardware_profile.c`, `src/core/calibration.c`, `src/math/matmul_q2_0_vnni.c`,
  `include/math/matmul_q2_0.h`, `tools/bench_q2_0.c`, `Makefile`, `CMakeLists.txt`,
  `docs/architecture/CEILING_CALCULATION.md`, RCA report, README, mistakes.md.
- Branch: `claude/qwen-performance-drop-rca-pepnfp`.

### 2026-07-17 — Fix hardware profiler's hardcoded Data/token + ceiling; correct all ceiling-based claims
- What: `hardware_profile.c` computed `weight_bytes_per_tok`/`theoretical_ceiling` from
  compile-time BitNet-2B constants for every model (Ternary-Bonsai-27B: "1149 MB" instead of
  ~6.8 GB → ~6x-overstated ceiling; SmolLM2: 4.5x *under*stated). Added
  `tn_hardware_profile_set_model_bytes()` (recomputes bytes/ceiling/`model_fits_l3`/summary;
  `rebuild_summary()` extracted from the two duplicated snprintf blocks), called from `main.c`
  after GGUF weight load with real model sizes (embedding/head adjustment for Q2_0-native models,
  materialized-classifier aware; MoE overcounts, TODO). Startup box now labels its figure
  "(pre-load est.)"; corrected `[profile]` line prints post-load. Corrected the RCA report
  (§5 addendum: real ceilings, ~1.5–2x kernel headroom on host-B class, 2.74 tok/s was at host
  A's bandwidth wall) and the README's ceiling-derived claims.
- Why: found while answering "what changes reach the tok/s ceiling" — the target itself failed
  a dimensional sanity check; bug-fix policy requires fixing on discovery.
- Verification: gcc release + test 46/46 green; clang release/debug green (clang `make test`
  blocked by the container's missing clang ASan runtime — known, decision-log 2026-06-19);
  `make demo` end-to-end: corrected line prints, golden output ("Paris") intact.
- Areas: `src/core/hardware_profile.c`, `include/core/hardware_profile.h`, `src/cli/main.c`,
  `docs/ai/mistakes.md`, `docs/reports/RCA_QWEN_TOKS_DROP_2026-07.md`, `README.md`.
- Branch: `claude/qwen-performance-drop-rca-pepnfp`.

### 2026-07-17 — Consolidated RCA report for the 2.74 → ~1 tok/s Ternary-Bonsai drop
- What: Added `docs/reports/RCA_QWEN_TOKS_DROP_2026-07.md` — a single consolidated root-cause
  analysis of the post-classifier-work throughput drop, independently re-verifying the
  evidence already recorded in `mistakes.md`/`decision-log.md` (hot-path diff audit of
  `ce8e90d..HEAD`, the commit-bisection screenshots incl. the pre-VNNI control leg, and the
  host-A hardware profile recovered from git history via `git show 591333d:...pz_t4_peak.png`).
  Conclusion unchanged and now falsifiably documented in one place: host performance-profile
  change (L3 260→33 MiB, DRAM 16→~11-12 GB/s, first-touch stalls), not a code regression.
- Why: the question keeps being re-asked; scattered evidence made the answer look like an
  assertion rather than a proof. Report includes the restore/improve action plan
  (`--classifier int8/int4` same-session A/B; Q2_0 LM-head unpack profiling once a stable
  host is available).
- Areas: `docs/reports/RCA_QWEN_TOKS_DROP_2026-07.md`, README Qwen-section link.
- Branch: `claude/qwen-performance-drop-rca-pepnfp`.

### 2026-07-16 — Qwen 3.5/3.6 hybrid-attention support (Ternary-Bonsai-27B) + benchmark
- What: Full engine support for Qwen 3.5/3.6's hybrid Gated-DeltaNet/Gated-Attention
  architecture and PrismML's Q2_0 ternary GGUF packing — new
  `src/transformer/qwen35_attention.c`, `src/core/qwen35_run_state.c`, `src/math/matmul_q2_0.c`,
  `src/core/gguf_quant.c`'s `gguf_dequant_q2_0`, plus `MoEConfig`/`TransformerWeights`/`RunState`
  extensions (`has_linear_attn`, `q35_*` fields) mirroring the existing `has_mla` pattern. Ran the
  real downloaded `prism-ml/Ternary-Bonsai-27B-gguf` end-to-end and fixed 6 real bugs surfaced
  only by that real run (parser infinite loop, unexecuted macros, dotted-set namespace mutation,
  a whitespace-control lexer bug, an OOB cache write, and a transposed conv1d tensor read) — full
  writeup in `mistakes.md` (2026-07-16, "Qwen 3.6 integration: 6 real bugs"). Added
  `tests/test_chat_template.c` (18 cases). Built PrismML-Eng's `llama.cpp` fork (`prism` branch,
  group-128 Q2_0) as a benchmark/correctness comparator on the identical file.
- Why: task requested running this specific converted model in the engine, identifying other
  engines that can run it, and benchmarking against one of them.
- Areas: `src/transformer/`, `src/core/`, `src/math/`, `src/tokenizer/chat_template.cpp`,
  `include/`, `tests/test_chat_template.c`, `Makefile`, `CMakeLists.txt`, `docs/ai/mistakes.md`,
  `docs/ai/decision-log.md`.
- Result: gcc+clang release/test/debug all green; model produces coherent reasoning output
  matching the reference engine's continuation of the identical prompt token-for-token up to the
  point checked; project-zero's (unoptimized) Q2_0 kernel is markedly slower than the reference
  engine's on this 4-core host — see the benchmark artifact for the actual numbers.

### 2026-07-16 — Graceful --server shutdown (SIGINT/SIGTERM handler + flag-polling loop)
- What: `main.c`'s `--server` block used a bare `pause()` with no signal handler installed, so
  Ctrl+C (SIGINT) or `kill` (SIGTERM) used the default disposition — immediate process
  termination — meaning `pause()` never returned and `api_server_stop()` plus all of `main()`'s
  cleanup (`tokenizer_free`, `gguf_header_free`, `mapped_file_close`, `run_state_free`, etc.,
  several of them freshly added earlier the same day) was unreachable dead code in server mode.
  Added a `sigaction`-installed handler for SIGINT+SIGTERM that sets a
  `volatile sig_atomic_t g_shutdown_requested` flag (the only async-signal-safe action a handler
  can take), and replaced the bare `pause()` with `while (!g_shutdown_requested) pause();`.
  Scoped entirely inside the `--server` branch, installed right before the wait — REPL and
  one-shot `--prompt` Ctrl+C behavior (immediate kill) is unchanged.
- Making that dead code reachable for the first time immediately surfaced two more real,
  previously-latent bugs (documented in full in `docs/ai/mistakes.md`, 2026-07-16):
  1. `api_server_stop()`'s `close(ctx->server_fd)` alone doesn't reliably unblock the listener
     thread's concurrent blocking `accept()` on Linux — confirmed by an actual hang (process
     still running well past a generous timeout after SIGINT). Fixed by calling
     `shutdown(ctx->server_fd, SHUT_RDWR)` before `close()`.
  2. Testing the debug/ASan/UBSan build's server path for the first time (previously untestable —
     no reachable clean-shutdown path) surfaced a genuine unrelated UBSan finding: two GGUF
     metadata numeric-array reads in `src/tokenizer/tokenizer_gguf.c` (`scores`, `token_type`)
     did a raw pointer-cast-and-index over a zero-copy mmap pointer with no alignment guarantee
     — an unaligned load. Fixed via `memcpy` into a local, the same idiom already used elsewhere
     in this file (`str_cursor_next`) and in `gguf_reader.c`'s own scalar-field readers.
- Verification: all six gcc/clang × release/test/debug combinations green (clean `make clean`
  between each); golden "capital of France" output and tok/s unaffected; graceful SIGINT shutdown
  (exit code 0, "Shutting down..." printed, `api_server_stop()` actually runs) manually verified
  against gcc release, gcc debug (ASan/UBSan), and clang debug (ASan/UBSan) builds — no sanitizer
  errors in any of them, confirming the three fixes together.
- Affected files: `src/cli/main.c`, `src/api/http_server.c`, `src/tokenizer/tokenizer_gguf.c`,
  `docs/ai/mistakes.md`.

### 2026-07-16 — Animated GIF of the CLI banner reveal + shimmer for the README
- What: a single screenshot can't show the banner's slide-up reveal or its post-reveal shimmer,
  so added `tools/screenshots/cli/capture-gif.mjs` — a new sibling to `capture.mjs` that captures
  `script(1)`'s *timed* output (`--log-timing`, not just the final bytes) and replays it
  frame-by-frame through the same xterm.js/Playwright harness, screenshotting after every timed
  write, then encodes the frames into an animated GIF via the new `gifenc`/`pngjs` dev
  dependencies (pure-JS, no native deps — `pngjs` decodes each PNG screenshot back to raw RGBA
  for `gifenc` to palette-quantize and encode). Replay is trimmed to the chunk containing a
  configurable marker string (default `"Project Zero Engine"`, the line printed immediately
  after `tn_banner_print()` returns) so the GIF captures exactly the animation, not whatever
  prints next.
- Two real bugs found and fixed while building this (screenshot review caught both, same as the
  Phase 22.4 design-QA pattern): (1) the crop's row offset assumed `script(1)`'s own "Script
  started on ... [COMMAND=...]" header line always occupies exactly one terminal row — false;
  it wraps across a variable number of rows depending on the command's string length (long
  absolute paths push it past 100 columns easily), so a fixed "skip 1 row" offset cut into the
  banner. Fixed by detecting the banner's actual start row at runtime: do one non-timed full
  write of the whole animation slice into a throwaway page, then scan for the first row
  containing a `'#'` glyph column (the banner's own block-font content — the header line never
  contains one). (2) the crop's per-row pixel height was computed from `#term`'s own bounding
  box, which includes `capture.html`'s 16px CSS padding on all sides — dividing a padded box by
  the row count overestimates each row's height and throws the crop off by a visible row.
  Fixed by measuring `.xterm-screen` (the unpadded rendered-rows container) instead.
- Output: `docs/demo_banner_shimmer.gif` (14 frames: ~11 real animation frames at their actual
  45ms/90ms timings, plus 2 held frames on the settled state before the loop repeats), embedded
  in the README's UI/UX section above the existing static banner screenshot.
- Verification: visually confirmed by loading the actual generated GIF in a real (non-headless
  logic) browser page at multiple playback timestamps — an early frame shows the partial
  bottom-up reveal in progress, a late frame shows the fully legible, correctly-cropped
  "PROJECT ZERO" banner with no header-line leakage.
- Affected files: `tools/screenshots/cli/capture-gif.mjs` (new), `tools/screenshots/cli/
  package.json`, `tools/screenshots/cli/package-lock.json`, `docs/demo_banner_shimmer.gif` (new),
  `README.md`.

### 2026-07-16 — Fixed two real ASan leaks + added canonical bug-fix policy + web UI how-to guide
- What: the ~1.2MB ASan leak noticed during Phase 22.5 verification was fixed rather than left
  as a documented-but-unfixed finding. Root causes: (1) `tokenizer_free(&t)` in `src/cli/main.c`
  was gated on `args.tokenizer_path`, which is unset for the common GGUF-auto-load tokenizer
  path — now called unconditionally (safe: `t` is zeroed before either load path, and
  `tokenizer_free` no-ops cleanly on a zeroed struct). (2) `GGUFHeader`'s heap-allocated
  string-metadata copies had no free function at all — added `gguf_header_free()`
  (`src/core/gguf_reader.c`/`.h`), called from `main.c`'s cleanup path and both GGUF-parse-failure
  early returns. Verified clean (zero LeakSanitizer output) on both the one-shot `--prompt` and
  REPL paths after the fix, where both previously leaked on every run.
- Added `docs/ai/engineering-rules.md` § "Bug-fix policy" (any bug found gets fixed in the same
  pass, even pre-existing/unrelated ones — only large architectural fixes get deferred, and only
  with an explicit flag to the user). Synced to `CLAUDE.md`, `.claude/rules/core.md`,
  `.github/instructions/core.instructions.md`, `.agents/rules/core.md`. Recorded as a process
  decision in `docs/ai/decision-log.md` and the leak root-causes in `docs/ai/mistakes.md`
  (both 2026-07-16).
- Added `docs/WEBUI_GUIDE.md` — the how-to guide that was missing: starting the server/web UI,
  every web UI control (composer, Stop, Params sliders, theme toggle, image upload, model info
  panel), REPL commands (`/quit`, `/context`, `/think`, `/agent`, `/memory ...`), CLI flags
  (`--color`, `--web-ui`, `--static-dir`, `--cors*`, `--api-key`, `--metrics`), and an HTTP route
  reference table. Linked prominently from the top of the README's UI/UX section (previously
  that section was screenshots + short blurbs only, with no actual usage walkthrough).
- Verification: gcc + clang × release/test/debug all green; golden "capital of France" output
  and tok/s unaffected; fresh screenshots confirm the REPL (banner/spinner/shimmer) still
  renders correctly post-fix.
- Affected files: `src/cli/main.c`, `src/core/gguf_reader.c`, `include/core/gguf_reader.h`,
  `docs/ai/engineering-rules.md`, `CLAUDE.md`, `.claude/rules/core.md`,
  `.github/instructions/core.instructions.md`, `.agents/rules/core.md`,
  `docs/ai/decision-log.md`, `docs/ai/mistakes.md`, `docs/WEBUI_GUIDE.md` (new), `README.md`.

### 2026-07-16 — Phase 22.5 (continued): Live generation spinner + banner shimmer
- What: user asked for a "moving logo" like Claude Code's animated working indicator, on top of
  the one-time startup banner reveal. Added `tn_live_stats_spinner_frame()` (pure function of
  tick count, cycles through a standard 10-frame braille spinner) to `include/cli/live_stats.h`/
  `src/cli/live_stats.c`; `tn_live_stats_render()` gained a `color_enabled` parameter and now
  prepends the bold-cyan spinner glyph (distinct from the dim stats text and the green banner
  accent) before the `[N tok, X tok/s]` status line, advancing once per streamed token. Updated
  the one call site (`src/cli/repl.c`'s `ReplGenContext`/`repl_token_callback`) to thread
  `color_enabled` through. Also extended `tn_banner_print()` (`src/cli/banner.c`) with a bounded
  3-cycle dim/bold "shimmer" once the reveal finishes, rather than freezing instantly — capped at
  3 cycles (not indefinite) since the REPL blocks on stdin for the first prompt right after,
  so continuous animation would need a background thread, out of scope for a startup flourish.
- Added `tests/test_live_stats.c` (new — `live_stats.c` previously had no dedicated unit test)
  covering the new pure spinner-frame function: non-null/non-empty frames, period-10 cycling,
  variation across the cycle, and the existing tick/init counters. `tn_live_stats_render` itself
  remains manual/screenshot-verified only, same as the rest of this file's terminal-side-effect
  code.
- Verification: gcc + clang × release/test/debug all green (clean between each); golden
  "capital of France" output and tok/s unaffected; a pre-existing, unrelated ASan leak in
  `tokenizer_load_from_gguf`/`strdup` (~1.2MB, same byte/allocation count with and without this
  change) was confirmed present on the prior commit too — not introduced by this work. Screenshot
  at `docs/design/screenshots/07-cli-spinner-and-shimmer-2026-07-16T01-44-29Z.png` shows the
  spinner live during a streaming response; addendum in `docs/design/review-2026-07-15.md`.
- Affected files: `include/cli/live_stats.h`, `src/cli/live_stats.c`, `src/cli/repl.c`,
  `src/cli/banner.c`, `include/cli/banner.h`, `tests/test_live_stats.c` (new),
  `docs/design/review-2026-07-15.md`, `README.md`.

### 2026-07-16 — Phase 22.5: Animated ASCII-art CLI startup banner
- What: identified a remaining UI/UX gap — leading CLI/LLM tools (e.g. Claude Code) show an
  animated ASCII-art name banner on startup; project-zero had none. Added
  `include/cli/banner.h`/`src/cli/banner.c`: a hand-crafted 5-row block font (no figlet/external
  font dependency) covering the letters needed for "PROJECT ZERO", composed programmatically
  (`compose_banner`) so letter concatenation itself can't misalign — only the individual glyphs
  need to be correct. `tn_banner_print()` reveals the banner bottom-row-first over
  `GLYPH_ROWS` frames (~45ms/frame via `nanosleep`, not `usleep` — removed from POSIX.1-2008 and
  undeclared under this project's strict `_POSIX_C_SOURCE=200809L`), giving a "slide up into
  place" effect using only cursor-up + per-line clear (portable across real terminals and
  xterm.js). Wired into `src/cli/main.c`: shown for REPL and `--server` mode, suppressed for
  one-shot `--prompt` runs (matches Claude Code's own interactive-vs-scripted banner behavior),
  gated on `is_tty` so no escape codes ever leak into piped/redirected output. Registered
  `src/cli/banner.c` in `CMakeLists.txt`.
- Bug found and fixed during first real-terminal capture: the glyph separator was a literal
  `' '` character, but the row-printing function only treats `'.'` as blank (anything else prints
  as `'#'`) — every inter-letter gap rendered solid, garbling the banner. Fixed by using `'.'` as
  the separator. Full writeup in `docs/ai/mistakes.md` (2026-07-16).
- Verification: gcc + clang × release/test/debug all green (clean `make clean` between each,
  per the repeated stale-object lesson this project has hit before); golden "capital of
  France" output and tok/s unaffected (this is CLI-startup-only code, no generation-path
  changes); real terminal screenshot captured via `tools/screenshots/cli/capture.mjs` and
  hand-verified against the expected per-letter glyph layout — see
  `docs/design/screenshots/06-cli-startup-banner-2026-07-16T01-03-52Z.png` and the addendum in
  `docs/design/review-2026-07-15.md`.
- Affected files: `include/cli/banner.h`, `src/cli/banner.c` (new), `src/cli/main.c`,
  `CMakeLists.txt`, `docs/design/review-2026-07-15.md`, `README.md`.

### 2026-07-15 — Phase 22.4: Design QA, regression re-verification, README
- What: Wrote `docs/design/ui-ux-principles.md` (the checklist every UI/UX screenshot is graded
  against — best-practice checklist, explicit anti-patterns, a concrete "avoid the generic
  AI-generated look" list, symmetry/Gestalt principles). Built the screenshot capture tooling
  (`tools/screenshots/webui/chat.spec.mjs` — Playwright directly against a live server;
  `tools/screenshots/cli/capture.mjs` — `script(1)` + `@xterm/xterm` in a headless Playwright
  page, chosen over a hand-rolled ANSI-to-HTML converter so cursor movement/in-place updates
  render pixel-accurately). Captured and reviewed real screenshots of both the web UI (empty
  state, streaming, Stop button, sampling params, dark theme) and the CLI (color, markdown
  rendering, live tok/s) — full pass/fail writeup in `docs/design/review-2026-07-15.md`. Added a
  "UI/UX" section to `README.md` with the accepted screenshots.
- The design-QA pass caught two real issues, not just cosmetic nits — proof the gate does what
  it's meant to: (1) `webui/src/lib/ImageUpload.svelte` used a 📎 emoji as its only icon,
  violating the anti-pattern list I'd just written — replaced with an inline SVG. (2) A real bug:
  the REPL's live tok/s status line (`\r` + overwrite) was clobbering the actual streamed
  response text, since both wrote to the same terminal row with no forced newline between them —
  only visible in a real screenshot, not in any unit test. Fixed in `src/cli/live_stats.c` via
  save-cursor/jump-to-last-row/restore-cursor (full writeup in `docs/ai/mistakes.md`).
- Regression safety net (mandatory per the Phase 22 plan): re-ran golden-output checks (Paris/
  Berlin) on both the CLI and HTTP API paths after all Phase 22 structural changes (concurrency
  rearchitecture, vision-pipeline extraction, live-stats fix) — unchanged. Also caught and fixed
  a purely self-inflicted verification mistake twice during this phase: switching compiler/build
  type (e.g. `make debug CC=clang` → `make release CC=gcc`) without `make clean` in between
  leaves stale object files linked into what looks like a "release" build but is actually still
  ASan/UBSan-instrumented — always `make clean` between differing CC/build-type combinations.
- `npm audit` note carried over from 22.2 still applies (dev-dependency-only, SSR-specific
  advisories that don't apply to this static SPA).
- Verified: `make release/test/debug` green on gcc and clang after the `live_stats.c` fix; live
  end-to-end re-verification of the web UI (Playwright) and CLI (real terminal capture) with the
  fix applied, confirmed correct.
- Areas: `docs/design/{ui-ux-principles,review-2026-07-15}.md` (new), `docs/design/screenshots/`
  (new, 6 images), `tools/screenshots/**` (new), `src/cli/live_stats.c` (bug fix),
  `webui/src/lib/ImageUpload.svelte` (emoji→SVG fix), `README.md` (new UI/UX section),
  `docs/ai/mistakes.md`.
- Branch: `claude/project-zero-ui-ux-gaps-h54mdc`.

### 2026-07-15 — Phase 22.2: Web chat UI (Vite+Svelte, embedded bundle) + image upload
- What: Added `webui/` — a Vite+Svelte SPA (chat window, streaming responses, sampling
  controls, dark/light theme, model info, image upload) built via `npm --prefix webui run
  build`. The build output is embedded into the C binary as a generated, git-committed TU
  (`src/api/webui_bundle_generated.c`, produced by the new standalone tool
  `tools/gen_webui_bundle.c`) so ordinary `make release`/`cmake --build` never need Node —
  only `make webui-bundle` (opt-in, never in `all`/`release`/`test`) does. `GET /` and
  `GET /assets/*` are served by the new `src/api/static_assets.c` (falls back to `index.html`
  for unknown top-level GETs, i.e. client-side SPA routing; supports `--static-dir <path>` to
  serve from disk in dev mode instead of the embedded bundle). `GET /` now serves the UI instead
  of the old health-check-alias JSON — `GET /health` is unchanged and remains the real check.
  New flags: `--web-ui <auto|on|off>` (default auto), `--static-dir <path>`.
- Image upload: extended `chat_request`'s JSON parser (`src/api/json_parse.c`) to accept the
  OpenAI "content parts" array form (`[{"type":"text",...},{"type":"image_url",...}]`) alongside
  plain-string content, added a new `src/api/data_url.c` base64 `data:` URL decoder (none
  existed in the codebase before), and extracted `main.c`'s ~150-line inline vision block (Phase
  34) into a reusable `src/multimodal/vision_pipeline.c` — both the CLI (`--image`) and the
  HTTP API now call the same `vision_pipeline_run()`. The server decodes an uploaded image to a
  temp file, runs the vision pipeline, and injects the result into the KV cache before
  generation, exactly mirroring the CLI's `--image` behavior; gracefully degrades to text-only
  with a logged warning if the server has no `--vision`/`--proj` configured.
- Deliberate deviations from the original plan, both justified and documented here rather than
  silently assumed: (1) the plan's "web UI framework: llama.cpp uses SvelteKit" was matched with
  a **plain Vite+Svelte SPA** (no SvelteKit/SSR) since this server only needs static files — SSR
  would add machinery with no benefit here. (2) "load the vision model once at startup" was
  **not** implemented as a persistent in-memory model; `vision_model_load_encoder/projector` are
  `mmap`-based (confirmed by reading `vision_weights_load.c`), so reloading per-request is cheap
  (an mmap() call + OS page cache), and keeping `vision_pipeline_run()`'s combined load+run
  interface (matching the CLI's existing, already-tested pattern) was simpler and lower-risk than
  splitting load/run across the connection-thread boundary.
- `npm audit` flags 7 moderate/high advisories in the pinned Svelte 4 / Vite 5 dev-dependency
  tree; all are either dev-server-only (esbuild, not exposed since this is a static build with no
  dev server shipped) or Svelte SSR-specific (this is a pure client-side SPA, no SSR at all) — a
  deliberate, documented trade-off against a costly Svelte 5 rewrite for zero applicable benefit.
- Verified: real end-to-end Playwright testing (not just unit tests) against a live server —
  page load, sending a message, streaming response, Stop button (mid-generation cancel), sampling
  params panel, dark/light theme toggle all confirmed working via screenshots. `curl`/`curl --raw`
  confirmed `GET /`, `/assets/*`, `--web-ui off` (404s), and `--static-dir` dev-mode serving.
  Golden output (Paris/Berlin) re-verified unaffected by the vision-pipeline extraction on both
  the CLI and (new) HTTP API paths. Image upload's graceful-degradation path (no
  `--vision`/`--proj` configured) verified end-to-end with a real base64 PNG; the full
  image-understanding path is *not* end-to-end verified in this environment (no vision.bin/
  projector.bin/vision-capable GGUF available to download) — the extracted logic is otherwise
  unchanged from the already-tested CLI code path (`tests/test_vision_components.c`,
  `test_vision_e2e.c`), so this is a scoped, disclosed gap, not a silent one.
- `make release/test/debug` green on gcc and clang throughout. New tests:
  `tests/test_static_assets.c` (hand-written fake manifest, not the real bundle — keeps
  `make test` Node-free), `tests/test_data_url.c`, and content-parts-parsing cases added to
  `tests/test_api_server.c`.
- Areas: `webui/**` (new), `tools/gen_webui_bundle.c` (new), `src/api/{static_assets,data_url,
  webui_bundle_generated}.c` + `include/api/{static_assets,data_url,webui_bundle}.h` (new),
  `src/multimodal/vision_pipeline.c` + `include/multimodal/vision_pipeline.h` (new, extracted
  from `main.c`), `src/api/{json_parse,http_server}.c`/`include/api/{chat_request,server_config}.h`
  (content-parts parsing, vision wiring), `src/cli/{args,main}.c`/`include/cli/args.h` (new
  flags), `CMakeLists.txt` (new sources), `Makefile` (`webui-bundle` target), `.gitignore`
  (`webui/node_modules/`, `webui/dist/`).
- Branch: `claude/project-zero-ui-ux-gaps-h54mdc`.

### 2026-07-15 — Phase 22.3: CLI/REPL polish (color, progress, live tok/s, markdown)
- What: Added `--color <auto|always|never>` (respects `NO_COLOR`), a coarse 4-stage model-load
  progress indicator (TTY in-place `\r` updates, plain one-line-per-stage otherwise), a live
  tok/s indicator updated per-token during REPL generation, and incremental markdown rendering
  (bold, inline code, fenced code blocks) for REPL output — handling constructs whose delimiters
  are split across separate streamed token pieces (e.g. `"**bo"` + `"ld**"`). Regrouped
  `--help` output into sections (Model & Generation / Hardware / Server / Multimodal / Memory &
  RAG / Output) with worked examples. Only the REPL path is affected — the one-shot `--prompt`
  path and the HTTP API's SSE callback are untouched, matching the plan's scoping.
- A manual TTY smoke test (via `script`) surfaced a real UX rough edge in the first cut of the
  markdown renderer: an unterminated code fence (common whenever `max_tokens` cuts generation off
  mid-block) buffered the ENTIRE rest of the response until the final flush, defeating live
  streaming. Fixed with a bounded safety valve (`MD_MAX_PENDING_UNCLOSED`, 4 KiB) — an opening
  marker that hasn't found its close within that many buffered bytes is flushed as plain text
  instead of waiting indefinitely, covered by a new test
  (`test_unclosed_fence_eventually_flushes_without_waiting_for_end`).
- Why: closes the CLI-polish gap vs. leading engines (colored output, progress bars, live stats,
  markdown rendering) identified in the original UI/UX audit.
- Areas: `src/cli/{color,progress,live_stats,md_render}.c` + matching headers (new),
  `src/cli/{args,main,repl}.c`/`include/cli/args.h` (new `--color` flag, progress-stage hooks,
  REPL composite callback), `CMakeLists.txt` (four new CLI sources registered),
  `tests/test_{color,progress,md_render}.c` (new).
- Result: `make release/test/debug` green on gcc and clang; new unit tests cover color
  resolution, progress-line formatting, and markdown rendering (including the split-delimiter
  and unclosed-construct edge cases); manual REPL smoke test under a real pty (`script`)
  confirmed live progress stages, live tok/s updates, and markdown styling all render correctly;
  one-shot `--prompt` golden output (Paris, 64 tok/s) unaffected.
- Branch: `claude/project-zero-ui-ux-gaps-h54mdc`.

### 2026-07-15 — Phase 22.1: HTTP API hardening + concurrency rearchitecture
- What: Added CORS (`--cors`/`--cors-origin`), optional API-key auth (`--api-key`), `/metrics`
  (Prometheus text exposition, `--metrics`), `/docs` + `/openapi.json` (static OpenAPI 3.0 +
  hand-rolled docs page, no Swagger-UI dependency), and `POST /v1/chat/completions/cancel`
  (stop an in-flight generation). Rearchitected `http_server.c` from one serial listener thread
  to a detached-per-connection-thread model, with a `generation_mutex` serializing only the
  actual `generate_with_callback` calls (a second concurrent chat request gets `429` immediately
  rather than blocking). `generate_with_callback`'s `TokenCallback` now returns `int` (0 =
  continue, nonzero = stop early) so cancellation can actually halt the generation loop, not just
  the client's view of it. Raised `HTTP_MAX_BODY_BYTES` 512 KiB → 8 MiB ahead of Phase 22.2's
  image uploads.
- Real end-to-end testing (live server + `curl`/`curl --raw` against the SmolLM2-135M demo
  model) surfaced and fixed four pre-existing HTTP protocol bugs the "untested socket layer"
  label had been masking — see `docs/ai/mistakes.md` (2026-07-15 entry) for the full list
  (recv-loop hang on bodyless GETs, `Content-Length: 0` sent before the real non-streaming body,
  a false `Transfer-Encoding: chunked` claim over unframed bytes, and no `SIGPIPE` handling).
  Also fixed a bug introduced by the new cancel feature itself: the id registered internally was
  the raw id, but clients only ever see the `"chatcmpl-"`-prefixed id in the stream, so a client
  echoing it back to the cancel endpoint would never match — fixed by registering under the same
  public, prefixed id the client observes.
- Why: closes the biggest UI/UX gap vs. leading engines (CORS/auth/metrics/docs/cancel) and is a
  prerequisite for Phase 22.2's web UI (needs real CORS + a working stop button).
- Areas: `src/api/{server_config,cors,auth,metrics,openapi,cancel,http_server,sse_stream}.c` +
  matching headers, `src/transformer/generate.c`/`include/transformer/generate.h` (callback
  return type), `src/cli/{args.c,main.c}`/`include/cli/args.h` (new flags), `CMakeLists.txt`
  (six new API sources registered), `tests/test_{cors,auth,metrics,cancel,openapi}.c` (new).
- Result: `make release/test/debug` green on gcc and clang (ASan/UBSan); a ThreadSanitizer build
  of the full engine showed zero race warnings under concurrent traffic (metrics/models/health/
  docs requests firing while a generation held the mutex, correctly getting `429` for concurrent
  generation attempts); golden output ("Paris"/"Berlin") unchanged through both the CLI and the
  now-hardened API; manual verification of CORS allow/deny, auth 401/200, streaming, non-
  streaming, and mid-stream cancellation all confirmed working via live curl sessions.
- Branch: `claude/project-zero-ui-ux-gaps-h54mdc`.

### 2026-07-15 — Phase 22.0: docs groundwork for Web UI & API/DX hardening
- What: Recorded the Phase 22 plan (web chat UI via Vite+Svelte embedded in the binary, HTTP API
  hardening with a concurrency rearchitecture, CLI/REPL polish, mandatory design-QA + regression
  screenshots) before any code changes. Justified and documented the `api` scope in
  `tool-sync-policy.md` (adapter files to be added once 22.1 lands).
- Why: `docs/ai/**` is canonical and updated before code per policy; this is a large multi-phase
  effort and needs the decision trail written down first.
- Areas: `docs/ai/decision-log.md`, `docs/ai/project-overview.md`, `docs/ai/tool-sync-policy.md`.
- Branch: `claude/project-zero-ui-ux-gaps-h54mdc`.

### 2026-06-19 — Portable `make dist` build + GitHub Release pipeline
- What: Added a portable distribution build and a release workflow that attaches a prebuilt
  x86-64 Linux binary to a GitHub Release. New `make dist` target compiles the bulk at
  `-march=x86-64-v2` with per-file SIMD ISA flags (AVX2/AVX-512/VNNI) so runtime `simd_dispatch`
  lights up the best tier on the host; `simd_dispatch.c` is compiled at the baseline with
  `-DTN_FORCE_DISPATCH_ALL` (new guard, no SIMD codegen there) so all branches are present;
  static `-static-libstdc++ -static-libgcc` leaves only libc/libm deps. Added a `--version`/`-v`
  flag (works without `--model`) and a `-DPZ_VERSION` build stamp (banner no longer hardcodes
  "Phase 16"). CMake gains an off-by-default `PZ_DIST` option mirroring the Makefile.
- Why: user asked for a prebuilt x86-64 binary on a GitHub Release, tested thoroughly; the
  existing `-march=native` release is not distributable on varied CPUs.
- Areas: `Makefile` (dist target, per-TU ISA rules, version stamp), `src/math/simd_dispatch.c`
  (`TN_FORCE_DISPATCH_ALL`), `src/cli/{args.c,main.c}` + `include/cli/args.h` (`--version`),
  `CMakeLists.txt` (`PZ_DIST`, `PZ_VERSION`), `.github/workflows/release.yml` (new),
  `.github/workflows/ci.yml` (dist build-check), `docs/RELEASING.md` (new).
- Result: gcc release/test(46)/debug/dist and clang release/debug/dist green; portable binary
  links only libc/libm; golden output (France→Paris, Germany→Berlin) correct across
  scalar/avx2/avx512f/vnni and T=1/2/8 on the SmolLM2-135M F16 model.
- Commit/PR: on branch `claude/x86-64-github-release-8xduj2`.

### 2026-06-14 — Docs reflect dense GGUF support (SmolLM2 + generic loader)
- What: README, ROADMAP, and project-overview said the engine runs only BitNet and
  DeepSeek-V2-Lite, but the benchmark docs (`.claude/BENCHMARK_SUMMARY.md`,
  `docs/PERFORMANCE_CEILING_REPORT.md`) already benchmark **SmolLM2-135M-Instruct F16**
  (dense GGUF) up to 83.79 tok/s, and `config_from_gguf()` in `src/core/gguf_loader.c` is
  architecture-agnostic. Added a third support tier: dense GGUF transformers (Llama-family)
  via the generic loader, with SmolLM2 as the verified model and other architectures flagged
  as loads-but-untested. MoE/MLA acceleration remains DeepSeek-V2-specific.
- Why: docs understated actual, already-tested capability; user asked for the correct picture.
- Areas: `README.md` (intro, new "Dense GGUF Models" section, footer), `.github/ROADMAP.md`
  (perf snapshot), `docs/ai/project-overview.md` (Purpose). Lean adapters (AGENTS/copilot/
  GEMINI/CLAUDE) left as-is per tool-sync-policy — they describe the targeted/special-cased
  architectures, not an exhaustive model list. Historical benchmark addenda left untouched.
- Branch: `claude/readme-llm-support-docs-3tg13v`.

### 2026-06-14 — README accuracy pass + repo best-practices + docs reorg
- What: (1) Corrected README intro to match canonical scope (BitNet + DeepSeek-V2-Lite
  GGUF + vision/agentic/RAG), kept "written in C", reframed Python as temporary
  dev/test tooling (zero-Python goal), added LLM-agnostic goal. (2) Reconciled the
  Phase 21 HTTP API claim to 🔄 partial/experimental across README, ROADMAP, and
  project-overview (it is real and wired but serial/loopback-only/untested-in-CI).
  (3) Added community-health files: `.github/CODEOWNERS`, `.github/dependabot.yml`,
  `.github/ISSUE_TEMPLATE/config.yml`, `.editorconfig`, `CITATION.cff`. (4) Moved 27
  archival/design/report `.md` files out of the repo root into
  `docs/{architecture,phases,reports,weight-loading}/` and `docs/`, leaving 8 entry-point
  docs at root; rewrote all inbound markdown links path-aware and fixed 4 dangling links
  (verified 0 dangling repo-wide).
- Why: README/roadmap/overview contradicted each other and the tree; root had 35 `.md`
  files hurting discoverability; repo was missing standard GitHub best-practice files.
- Areas: `README.md`, `.github/ROADMAP.md`, `docs/ai/project-overview.md`, `.editorconfig`,
  `.github/CODEOWNERS`, `.github/dependabot.yml`, `.github/ISSUE_TEMPLATE/config.yml`,
  `CITATION.cff`, and `docs/{architecture,phases,reports,weight-loading}/**`.
- Branch: `claude/readme-accuracy-review-y9jk7u`.

### 2026-06-07 — Document branch-hygiene convention
- What: Added a "Version control & branch hygiene" section to `engineering-rules.md` (delete
  merged branches; enable auto-delete-head-branches; avoid flag/placeholder branches; don't
  commit artifacts/models/logs).
- Why: post-merge cleanup surfaced redundant branches; this sandbox's git proxy blocks ref
  deletion, so the convention + the repo auto-delete setting prevent future accumulation.
- Areas: `docs/ai/engineering-rules.md`. Canonical-only (adapters stay lean per tool-sync-policy).

### 2026-06-07 — Cross-tool AI development system
- What: Added `docs/ai/**` canonical docs + Claude/Copilot/Antigravity adapters.
- Why: one source of truth; continuity across Claude Code, GitHub Copilot, Antigravity.
- Areas: `docs/ai/`, `CLAUDE.md`, `.claude/rules/`, `.claude/skills/`, `.github/`, `AGENTS.md`,
  `gemini/GEMINI.md`, `.agents/`.
- Commit/PR: (this change) — see commit checkpoints in PR to `master`.

### 2026-06-07 — Green CI + regression verification (PR #6, merged `cb9fa52`)
- What: Fixed the CI cascade and verified no regression across SmolLM2/BitNet/DeepSeek.
- Why: CI had never run to completion; ensure merge-safety and no regression.
- Areas: `tests/test_blackbox.c`, `tests/audit_sliding_window_crash.c`,
  `tests/test_vision_components.c`, `Makefile`, `src/core/run_state.c`,
  `docs/REGRESSION_VERIFICATION_2026-06-07.md`.
- Result: all 7 CI checks green on PR #6 and on `master`; secrets scan clean (215 commits).

### 2026-10-07 — `safe_alloc` foundation + Q2_0 batch-matmul allocation carve
- What: new `include/memory/safe_alloc.h`, `src/memory/safe_alloc.c`,
  `tests/test_safe_alloc.c`; `run_state.c` now uses the shared `tn_alloc_too_large()`;
  `matmul_q2_0_vnni.c` carves one checked allocation instead of five `malloc`s;
  `generate.c` uses `tn_safe_malloc` for the required prompt-token buffer.
- Why: deterministic OOM trapping (macOS over-commit) + fewer hot-path allocations, per
  `engineering-rules.md` (trap absurd allocations; reuse existing helpers).
- Areas: `include/memory/`, `src/memory/`, `src/core/run_state.c`,
  `src/math/matmul_q2_0_vnni.c`, `src/transformer/generate.c`, `tests/test_safe_alloc.c`.
- Verified: `make release` clean for gcc and clang; `test_safe_alloc` 40/40 under ASan/UBSan.

### 2026-10-29 — Reader-facing docs rewritten to the owner's style rule
- What: `docs/BENCHMARK.md` rewritten (one section per machine, tables, links to data; investigation
  narratives replaced by links to `mistakes.md` and the RCA report); "real" removed from README,
  WEBUI_GUIDE and benchmark-folder READMEs; 2026-10-22 single-run screenshot numbers no longer
  shown in place of best-of-3; rule added as DoD #7 "Reader-facing docs style".
- Why: owner review — every line must say something the reader needs.
- Areas: `README.md`, `docs/BENCHMARK.md`, `docs/WEBUI_GUIDE.md`, `benchmark_results/*/README.md`,
  `docs/ai/engineering-rules.md`, `.claude/rules/docs.md`, `AGENTS.md`, `.github/copilot-instructions.md`.
