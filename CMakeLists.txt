cmake_minimum_required(VERSION 3.12)
project(project_zero C CXX)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# Architecture auto-detection
# Prevents ARM builds from receiving x86 SIMD flags (and vice versa).
# ---------------------------------------------------------------------------
if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64|AMD64|i[3-6]86)")
    set(DEFAULT_AVX2   ON)
    set(DEFAULT_AVX512 OFF)
    set(DEFAULT_NEON   OFF)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "(arm|aarch64|ARM64)")
    set(DEFAULT_AVX2   OFF)
    set(DEFAULT_AVX512 OFF)
    set(DEFAULT_NEON   ON)
else()
    set(DEFAULT_AVX2   OFF)
    set(DEFAULT_AVX512 OFF)
    set(DEFAULT_NEON   OFF)
endif()

option(ENABLE_AVX2   "Enable AVX2 SIMD kernels"    ${DEFAULT_AVX2})
option(ENABLE_AVX512 "Enable AVX-512 SIMD kernels"  ${DEFAULT_AVX512})
# Portable distribution build — mirrors the Makefile `dist` target: x86-64-v2
# baseline with per-file SIMD ISA so AVX2/AVX-512/VNNI light up at RUNTIME via
# simd_dispatch, plus static libstdc++/libgcc. The Makefile remains canonical
# for releases; this keeps CMake in sync (config rule). OFF by default so the
# security-audit CI (plain cmake) is unaffected.
option(PZ_DIST "Portable x86-64 distribution build (static libstdc++, runtime SIMD dispatch)" OFF)

# Version string baked into the binary (parity with the Makefile). main.c
# stringifies it; falls back to "dev" when git is unavailable.
execute_process(COMMAND git describe --tags --always --dirty
                WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
                OUTPUT_VARIABLE PZ_VERSION OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT PZ_VERSION)
    set(PZ_VERSION "dev")
endif()
add_compile_definitions(PZ_VERSION=${PZ_VERSION})
# Phase 38: forks/packagers point update notifications at their own releases.
set(PZ_UPDATE_REPO "" CACHE STRING "owner/name whose GitHub Releases drive update notices (empty = upstream)")
if(PZ_UPDATE_REPO)
    add_compile_definitions(PZ_UPDATE_REPO=${PZ_UPDATE_REPO})
endif()

# In the portable build the SIMD kernels carry their own ISA per-file, so keep
# the GLOBAL flags at the baseline (no project-wide -mavx2/-mavx512).
if(PZ_DIST)
    set(ENABLE_AVX2 OFF)
    set(ENABLE_AVX512 OFF)
endif()
option(ENABLE_NEON   "Enable ARM NEON SIMD kernels"  ${DEFAULT_NEON})
option(ENABLE_TESTS  "Build unit tests"              ON)

# ---------------------------------------------------------------------------
# Platform detection
# ---------------------------------------------------------------------------
if(WIN32)
    add_definitions(-DTN_WIN32=1 -DTN_POSIX=0)
else()
    add_definitions(-DTN_WIN32=0 -DTN_POSIX=1 -D_GNU_SOURCE)
endif()

# ---------------------------------------------------------------------------
# Include directories
# ---------------------------------------------------------------------------
include_directories(${CMAKE_SOURCE_DIR}/include)

# ---------------------------------------------------------------------------
# Threading (portable — works on Linux, macOS, Alpine, MinGW, MSVC)
# ---------------------------------------------------------------------------
# Windows threads are the platform layer's (_beginthreadex, SRWLOCK): no pthread library there,
# so a MinGW binary does not pick up libwinpthread-1.dll.
if(NOT WIN32)
    find_package(Threads REQUIRED)
    set(PZ_THREAD_LIB Threads::Threads)
else()
    set(PZ_THREAD_LIB "")
endif()

# ---------------------------------------------------------------------------
# Compiler flags
# ---------------------------------------------------------------------------
if(MSVC)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} /W4")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W4")
    set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} /O2 /DNDEBUG")
    set(CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG} /Od /Zi")
    if(ENABLE_AVX2)
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} /arch:AVX2")
    elseif(ENABLE_AVX512)
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} /arch:AVX512")
    endif()
else()
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wall -Wextra -Wpedantic")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra") # the chat-template engine is C++17
    # Elara Audit: Added OS-level stack protection, PIE, and Fortify Source
    # PIE and relro are ELF concepts: a MinGW (PE) build gets neither
    if(NOT WIN32)
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fstack-protector-strong -fPIE")
    endif()
    # -z,relro,-z,now are Linux ld-only; macOS ld ignores / rejects them
    if(NOT APPLE AND NOT WIN32)
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -pie -Wl,-z,relro,-z,now")
    endif()

    set(CMAKE_C_FLAGS_RELEASE "-O3 -march=native -DNDEBUG -D_FORTIFY_SOURCE=2")
    set(CMAKE_C_FLAGS_DEBUG "-g -O0 -fsanitize=address -fsanitize=undefined")
    set(CMAKE_EXE_LINKER_FLAGS_DEBUG "-fsanitize=address -fsanitize=undefined")
    if(ENABLE_AVX2)
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -mavx2 -mfma -mf16c")
    endif()
    if(ENABLE_AVX512)
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -mavx512f -mavx512bw")
    endif()
    if(ENABLE_NEON)
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -mfpu=neon")
    endif()
    if(WIN32)
        # MinGW-w64: no -march=native (it is usually a cross build, and the host CPU says nothing
        # about the target); the ISA comes from ENABLE_AVX2 above. Static runtimes keep pz.exe
        # free of libgcc/libstdc++ DLLs.
        set(CMAKE_C_FLAGS_RELEASE "-O3 -DNDEBUG")
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -static -static-libgcc -static-libstdc++")
    endif()
    if(PZ_DIST)
        set(CMAKE_C_FLAGS_RELEASE "-O3 -march=x86-64-v2 -mtune=generic -DNDEBUG -D_FORTIFY_SOURCE=2")
    endif()
endif()

# ---------------------------------------------------------------------------
# Source files — explicit listing
#
# REGISTER: Every time a new .c file is created under src/, it MUST be added
# to the appropriate list below. Failing to do so will cause link errors.
#
# Current count: 55 source files (last updated: Phase 21)
# ---------------------------------------------------------------------------
set(CORE_SOURCES
    src/core/config.c
    src/core/debug.c
    src/core/log.c
    src/core/error.c
    src/core/escape.c
    src/core/model_format.c
    src/core/sys_probe.c
    src/core/gguf_quant.c
    src/core/gguf_quant_k.c
    src/core/gguf_quant_iq.c
    src/runtime/hardware_profile.c
    src/runtime/hw_projection.c
    src/runtime/bw_probe.c
    src/core/bw_cache.c
    src/core/fs_util.c
    src/core/sha256.c
    src/core/text_file.c
    src/runtime/calibration.c
    src/runtime/calib_bench.c
    src/runtime/calib_run.c
    src/runtime/mla_run_state.c
    src/core/moe_config.c
    src/core/moe_weights.c
    src/runtime/qwen35_run_state.c
    src/runtime/qwen3moe_run_state.c
    src/runtime/run_state.c
    src/core/step_timing.c
    src/runtime/weights.c
    src/runtime/weights_map.c
    src/core/unpack.c
    src/core/unpack_avx2.c
    src/core/gguf_reader.c
    src/core/gguf_i2s.c
    src/runtime/gguf_loader.c
    src/runtime/gguf_load_util.c
    src/runtime/gguf_load_proj.c
    src/runtime/gguf_load_embedding.c
    src/runtime/gguf_load_deepseek2.c
    src/runtime/gguf_load_qwen35.c
    src/runtime/gguf_load_q35_prism.c
    src/runtime/gguf_load_mtp.c
    src/runtime/qwen35_ckpt.c
    src/runtime/gguf_load_qwen3moe.c
    src/runtime/gguf_load_mamba.c
    src/runtime/mamba_state.c
    src/runtime/spec_scratch.c
    src/runtime/gguf_config.c
    src/runtime/lora_load.c
    src/runtime/lora_gguf.c
)

set(MATH_SOURCES
    src/core/cpu_features.c
    src/math/elementwise.c
    src/math/elementwise_avx2.c
    src/math/elementwise_avx512.c
    src/math/matmul_f16.c
    src/math/matmul_q4k.c
    src/math/matmul_q4k_x8.c
    src/math/matmul_q2k.c
    src/math/matmul_q5_0.c
    src/math/matmul_q5_1.c
    src/math/matmul_q8_0.c
    src/math/matmul_q5k.c
    src/math/matmul_q6k.c
    src/math/q8_0_act.c
    src/math/hadamard.c
    src/math/matmul_q2_0.c
    src/math/matmul_q2_0_vnni.c
    src/math/matmul_q2_0_rows_vnni.c
    src/math/parallel_matmul.c
    src/math/quantize_i8.c
    src/math/quantize_i8_avx512.c
    src/math/ternary_matmul_packed_vnni_vbmi.c
    src/math/rmsnorm.c
    src/math/rmsnorm_avx2.c
    src/math/rmsnorm_avx512.c
    src/math/rope.c
    src/math/simd_dispatch.c
    src/math/softmax.c
    src/math/softmax_avx2.c
    src/math/softmax_avx512.c
    src/math/ternary_matmul_avx2.c
    src/math/ternary_matmul_scalar.c
    src/math/ternary_matmul_branchless.c
    src/math/ternary_matmul_packed.c
    src/math/ternary_matmul_packed_avx2.c
    src/math/ternary_matmul_packed_avx512.c
    src/math/ternary_matmul_packed_vnni.c
    src/math/ternary_matmul_packed_avx_vnni.c
    src/math/ternary_matmul_packed_dotprod.c
    src/math/ternary_matmul_packed_vnni256.c
    src/math/ternary_matmul_packed_neon.c
    src/math/batched_matmul.c
    src/math/batched_matmul_f16.c
    src/math/batched_matmul_classifier.c
    src/math/lora_matmul.c
)

set(MULTIMODAL_SOURCES
    src/multimodal/image_load.c
    src/multimodal/patch_extract.c
    src/multimodal/mmproj_gguf.c
    src/multimodal/vision_bridge.c
    src/multimodal/vision_encoder.c
    src/multimodal/vision_projector.c
    src/multimodal/vision_weights_load.c
    src/multimodal/vision_pipeline.c
)

set(MEMORY_SOURCES
    src/memory/aligned_alloc.c
    src/memory/mapped_file.c
    src/memory/file_backed.c
    src/memory/safe_alloc.c
    src/memory/free_ram.c
    src/memory/tls_scratch.c
)

set(THREADING_SOURCES
    src/threading/cpu_probe.c
    src/threading/cpuinfo_cores.c
    src/threading/thread_pool.c
    src/threading/cache_probe.c
)

# Platform layer (issue #92): one implementation per OS behind include/platform/*.h. Phase 1
# is threads and processor counts; phase 2 adds sockets, child processes and the tn_sys helpers;
# phase 3 adds files and directories (tn_fs), the clock, signal and home-directory helpers, and
# (Windows only) tn_compat.c, POSIX functions the C runtime lacks for call sites not yet migrated.
if(WIN32)
    set(PLATFORM_SOURCES
        src/platform/win32/tn_thread.c
        src/platform/win32/tn_sys.c
        src/platform/win32/tn_socket.c
        src/platform/win32/tn_process.c
        src/platform/win32/tn_fs.c
        src/platform/win32/tn_compat.c
    )
else()
    set(PLATFORM_SOURCES
        src/platform/posix/tn_thread.c
        src/platform/posix/tn_sys.c
        src/platform/posix/tn_socket.c
        src/platform/posix/tn_process.c
        src/platform/posix/tn_fs.c
    )
endif()

set(TOKENIZER_SOURCES
    src/tokenizer/chat_template.cpp
    src/tokenizer/chat_template_lex.cpp
    src/tokenizer/chat_template_parse.cpp
    src/tokenizer/chat_template_parse_expr.cpp
    src/tokenizer/chat_template_eval.cpp
    src/tokenizer/chat_template_builtins.cpp
    src/tokenizer/chat_template_exec.cpp
    src/tokenizer/chat_template_json.cpp
    src/tokenizer/template_guard.c
    src/tokenizer/tokenizer_load.c
    src/tokenizer/tokenizer_encode.c
    src/tokenizer/bpe_segment.c
    src/tokenizer/pretokenize.c
    src/tokenizer/pretok_classes.c
    src/tokenizer/tokenizer_decode.c
    src/tokenizer/tokenizer_gguf.c
)

set(TRANSFORMER_SOURCES
    src/transformer/embedding.c
    src/transformer/attention.c
    src/transformer/attn_flat_kv.c
    src/transformer/attention_proj.c
    src/transformer/ffn.c
    src/transformer/forward.c
    src/transformer/forward_head.c
    src/transformer/generate.c
    src/transformer/gen_session.c
    src/transformer/gen_prompt.c
    src/transformer/gen_parts.c
    src/transformer/gen_session_debug.c
    src/transformer/mla_attention.c
    src/transformer/moe_ffn.c
    src/transformer/moe_ffn_legacy.c
    src/transformer/moe_ffn_track.c
    src/transformer/moe_experts.c
    src/transformer/moe_router.c
    src/transformer/qwen35_attention.c
    src/transformer/qwen35_batch.c
    src/transformer/mtp_draft.c
    src/transformer/qwen35_lora.c
    src/transformer/qwen3moe_attention.c
    src/transformer/gen_params.c
    src/transformer/stop_seq.c
    src/transformer/attn_tiled.c
    src/transformer/mamba.c
    src/transformer/dist_worker.c
)

set(SAMPLING_SOURCES
    src/sampling/rng.c
    src/sampling/argmax.c
    src/sampling/temperature.c
    src/sampling/top_p.c
    src/sampling/top_k.c
    src/sampling/grammar_json.c
    src/sampling/fsm.c
    src/sampling/constrained_sample.c
    src/sampling/sampler_chain.c
    src/sampling/watermark.c
    src/sampling/watermark_text.c
    src/sampling/logprob.c
    src/sampling/schema_grammar.c
)

set(KV_CACHE_SOURCES
    src/kv_cache/kv_compress.c
    src/kv_cache/sliding_window.c
    src/kv_cache/kv_strategy.c
    src/kv_cache/prefix_cache.c
    src/runtime/prompt_store.c
    src/kv_cache/kv_quant_ops.c
    src/math/kvq4_avx2.c
    src/math/kvq4_avx512.c
    src/math/cls_kernels.c
    src/math/cls_kernels_avx512.c
)

set(SPECULATIVE_SOURCES
    src/speculative/draft_model.c
    src/speculative/accept_reject.c
    src/speculative/spec_decode.c
    src/speculative/mtp_decode.c
)

set(REASONING_SOURCES
    src/reasoning/thought_filter.c
    src/reasoning/prompt_inject.c
    src/reasoning/best_of.c
    src/reasoning/prm.c
    src/reasoning/mcts.c
    src/reasoning/mcts_options.c
)

set(CLI_SOURCES
    src/cli/args.c
    src/cli/args_usage.c
    src/cli/args_table.c
    src/cli/args_flags_generation.c
    src/cli/args_flags_memory.c
    src/cli/args_flags_serving.c
    src/cli/args_flags_limits.c
    src/cli/args_flags_search.c
    src/cli/args_flags_behavior.c
    src/cli/args_flags_extras.c
    src/cli/arg_values.c
    src/cli/program_name.c
    src/cli/config_cmd.c
    src/cli/config_wizard.c
    src/cli/model_catalog.c
    src/cli/http_fetch.c
    src/cli/model_ref.c
    src/cli/model_pull.c
    src/cli/model_list.c
    src/catalog/catalog_parse.c
    src/catalog/catalog_lookup.c
    src/catalog/catalog_fit.c
    src/catalog/catalog_store.c
    src/catalog/catalog_view.c
    src/catalog/catalog_view_json.c
    src/catalog/catalog_view_card.c
    src/catalog/catalog_search.c
    src/catalog/catalog_cpu.c
    src/catalog/catalog_names.c
    src/cli/catalog_cmd.c
    src/cli/catalog_repl.c
    src/catalog/catalog_snapshot_generated.c
    src/config/pz_config.c
    src/config/pz_config_validate.c
    src/config/pz_config_parse.c
    src/config/pz_config_schema.c
    src/core/timer.c
    src/cli/preflight.c
    src/cli/repl.c
    src/cli/session_checks.c
    src/cli/session_dist.c
    src/cli/session_extras.c
    src/cli/session_image.c
    src/cli/session_meta.c
    src/cli/session_model.c
    src/cli/session_mtp.c
    src/cli/session_repl_empty.c
    src/cli/session_run.c
    src/cli/session_runtime.c
    src/cli/session_server.c
    src/cli/session_startup.c
    src/cli/session_tokenizer.c
    src/cli/color.c
    src/core/progress.c
    src/cli/live_stats.c
    src/cli/md_render.c
    src/cli/banner.c
    src/runtime/model_load.c
)

set(API_SOURCES
    src/api/chat_response_format.c
    src/api/chat_tools_force.c
    src/api/chat_tools_output.c
    src/api/chat_tools_parse.c
    src/api/chat_tools_prompt.c
    src/api/chat_tools_reply.c
    src/api/chat_unsupported.c
    src/json/json_dom.c
    src/api/json_schema_compile.c
    src/api/chat_compile.c
    src/api/embeddings_request.c
    src/api/embeddings_response.c
    src/api/http_admit.c
    src/api/http_completions.c
    src/api/http_embeddings.c
    src/api/http_connection.c
    src/api/http_server.c
    src/api/http_headers.c
    src/api/json_parse.c
    src/json/json_scan.c
    src/api/chat_request_parse.c
    src/api/net_io.c
    src/api/http_response.c
    src/api/chat_stream.c
    src/api/http_chat.c
    src/api/http_routes.c
    src/api/http_request.c
    src/api/chat_image.c
    src/api/rate_limit.c
    src/api/sse_stream.c
    src/api/server_config.c
    src/api/cors.c
    src/api/auth.c
    src/api/metrics.c
    src/api/model_endpoint.c
    src/api/catalog_endpoint.c
    src/api/catalog_endpoint_json.c
    src/api/catalog_job_explain.c
    src/api/catalog_jobs.c
    src/api/catalog_jobs_json.c
    src/api/openapi.c
    src/api/cancel.c
    src/api/static_assets.c
    src/api/webui_bundle_generated.c
    src/api/data_url.c
    src/json/json_write.c
    src/api/request_params.c
    src/api/api_info.c
    src/api/api_config_json.c
    src/api/config_runtime_json.c
    src/api/watermark_endpoint.c
    src/api/selfcheck_endpoint.c
    src/api/config_endpoint.c
    src/api/update_endpoint.c
    src/api/gen_queue.c
    src/api/batch_kv.c
    src/api/batch_scheduler.c
    src/api/batch_slots.c
)

set(RAG_SOURCES
    src/rag/auto_retrieve.c
    src/rag/auto_save.c
    src/rag/embedder.c
    src/rag/memory_search.c
    src/rag/similarity.c
    src/rag/file_copy.c
    src/rag/vector_db.c
)

set(DISTRIBUTED_SOURCES
    src/distributed/tensor_rpc.c
    src/distributed/dist_plan.c
)

set(EVAL_SOURCES
    src/eval/perplexity.c
    src/eval/selfcheck.c
)

set(BRAND_SOURCES
    src/brand/block_font.c
)

set(UPDATE_SOURCES
    src/update/release_links.c
    src/update/semver.c
    src/update/update_check.c
    src/update/update_transport.c
    src/update/update_json.c
    src/update/update_service.c
)

set(AGENT_SOURCES
    src/agent/agent_loop.c
    src/agent/cmd_exec.c
    src/transformer/output_inject.c
    src/agent/tool_interceptor.c
    src/agent/user_approval.c
)

set(SOURCES
    ${CORE_SOURCES}
    ${MATH_SOURCES}
    ${MULTIMODAL_SOURCES}
    ${MEMORY_SOURCES}
    ${THREADING_SOURCES}
    ${PLATFORM_SOURCES}
    ${TOKENIZER_SOURCES}
    ${TRANSFORMER_SOURCES}
    ${SAMPLING_SOURCES}
    ${KV_CACHE_SOURCES}
    ${SPECULATIVE_SOURCES}
    ${REASONING_SOURCES}
    ${CLI_SOURCES}
    ${API_SOURCES}
    ${RAG_SOURCES}
    ${AGENT_SOURCES}
    ${DISTRIBUTED_SOURCES}
    ${UPDATE_SOURCES}
    ${BRAND_SOURCES}
    ${EVAL_SOURCES}
)

# ---------------------------------------------------------------------------
# Main target
# ---------------------------------------------------------------------------
# libm is a separate library on POSIX only; Windows (MSVC and MinGW-w64) has it in the C runtime
# and links Winsock2 instead.
if(WIN32)
    set(PZ_MATH_LIB ws2_32) # no libm on Windows; Winsock2 for platform/tn_socket
else()
    set(PZ_MATH_LIB m)
endif()

add_executable(pz src/cli/main.c ${SOURCES})
target_link_libraries(pz PRIVATE ${PZ_THREAD_LIB} ${PZ_MATH_LIB})

# Portable multiversioning (mirrors the Makefile `dist` per-file ISA rules):
# each SIMD kernel TU carries its own ISA; simd_dispatch.c stays at the baseline
# but forces all runtime branches present; the binary statically links the C++
# runtime so only libc/libm are needed at run time.
if(PZ_DIST AND NOT MSVC)
    set(PZ_AVX2_SRCS
        src/math/ternary_matmul_avx2.c src/math/ternary_matmul_packed_avx2.c
        src/math/elementwise_avx2.c src/math/rmsnorm_avx2.c src/math/softmax_avx2.c
        src/core/unpack_avx2.c
        src/math/matmul_q4k.c src/math/matmul_q4k_x8.c src/math/matmul_q2k.c src/math/matmul_q8_0.c
        src/math/matmul_q5_0.c src/math/matmul_q5_1.c src/math/matmul_q5k.c src/math/matmul_q6k.c
        src/math/matmul_f16.c src/math/quantize_i8.c src/math/parallel_matmul.c
        src/math/q8_0_act.c src/math/kvq4_avx2.c src/math/cls_kernels.c)
    set(PZ_AVX512_SRCS
        src/math/ternary_matmul_packed_avx512.c
        src/math/elementwise_avx512.c src/math/quantize_i8_avx512.c
        src/math/rmsnorm_avx512.c src/math/softmax_avx512.c src/math/kvq4_avx512.c src/math/cls_kernels_avx512.c)
    set_source_files_properties(${PZ_AVX2_SRCS} PROPERTIES
        COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(${PZ_AVX512_SRCS} PROPERTIES
        COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq")
    # -mf16c on matmul_q2_0_vnni.c: _mm_cvtph_ps in the optimized row dot
    # (mirrors the Makefile per-file rule, 2026-07-17)
    set_source_files_properties(src/math/ternary_matmul_packed_vnni.c
        src/math/ternary_matmul_packed_vnni256.c PROPERTIES
        COMPILE_OPTIONS "-mavx512vnni;-mavx512vl")
    set_source_files_properties(src/math/matmul_q2_0_vnni.c src/math/matmul_q2_0_rows_vnni.c PROPERTIES
        COMPILE_OPTIONS "-mavx512vnni;-mavx512vl;-mf16c")
    # The same VNNI ternary kernels with the VBMI unpack (suffix _vbmi); -mavx512vbmi only
    # here, so VBMI instructions exist only in code bound on a CPU with verified VBMI.
    set_source_files_properties(src/math/ternary_matmul_packed_vnni_vbmi.c PROPERTIES
        COMPILE_OPTIONS "-mavx512vnni;-mavx512vbmi;-mavx512vl")
    set_source_files_properties(src/math/ternary_matmul_packed_avx_vnni.c PROPERTIES
        COMPILE_OPTIONS "-mavxvnni")
    set_source_files_properties(src/math/simd_dispatch.c src/runtime/calibration.c PROPERTIES
        COMPILE_DEFINITIONS "TN_FORCE_DISPATCH_ALL")
    target_link_options(pz PRIVATE -static-libstdc++ -static-libgcc)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(ENABLE_TESTS)
    enable_testing()

    # Library sources = all sources minus cli/main.c (no main.c exists yet)
    set(LIB_SOURCES ${SOURCES})
    list(FILTER LIB_SOURCES EXCLUDE REGEX ".*cli/main\\.c$")

    file(GLOB TEST_SOURCES CONFIGURE_DEPENDS "tests/*.c")
    foreach(TEST_SRC ${TEST_SOURCES})
        get_filename_component(TEST_NAME ${TEST_SRC} NAME_WE)
        add_executable(${TEST_NAME} ${TEST_SRC} ${LIB_SOURCES})
        target_link_libraries(${TEST_NAME} PRIVATE ${PZ_THREAD_LIB} ${PZ_MATH_LIB})
        # Always build tests with debug flags for sanitizer coverage
        target_compile_options(${TEST_NAME} PRIVATE
            $<$<NOT:$<C_COMPILER_ID:MSVC>>:-g -O0 -fsanitize=address -fsanitize=undefined>
        )
        target_link_options(${TEST_NAME} PRIVATE
            $<$<NOT:$<C_COMPILER_ID:MSVC>>:-fsanitize=address -fsanitize=undefined>
        )
        # Tests read repo-relative assets (README.md, tests/assets/...) exactly like
        # `make test`, which runs from the source root.
        add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    endforeach()
endif()
