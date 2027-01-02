ninfer_add_test(ninfer_qwen3_5_loading_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading_real.cpp"
  LIBRARIES ninfer_model_loading)

ninfer_add_test(ninfer_qwen3_5_loading_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading.cpp"
  LIBRARIES ninfer_model_loading)

ninfer_add_test(ninfer_qwen3_5_frontend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_core ninfer::json)

ninfer_add_test(ninfer_qwen3_5_dsv4_tokenizer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dsv4_tokenizer.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_loading ninfer::json)

ninfer_add_test(ninfer_qwen3_5_inkling2_tokenizer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_inkling2_tokenizer.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_loading ninfer::json)

# Muse Glimmer 1.5's frontend (docs/maintainer/glimmer-model.md, "Frontend"), host only. STANDALONE: each compiles
# the frontend sources it exercises, which the bundled ninfer_tests also links through the model runtime.
# The tokenizer test compares with the real files only when NINFER_GLIMMER_TOKENIZER_DIR names them.
ninfer_add_test(ninfer_glimmer_tokenizer_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_glimmer_tokenizer.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/tokenizer.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/glimmer_output.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/framed_output.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_text ninfer::json)

# The NemoChonk tokenizer test compares with the converted files only when NINFER_NEMOCHONK_TOKENIZER_DIR names them.
ninfer_add_test(ninfer_nemochonk_tokenizer_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nemochonk_tokenizer.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/tokenizer.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_text ninfer::json)

ninfer_add_test(ninfer_mistral5_chat_template_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mistral5_chat_template.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/chat_template.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/prompt_layout.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/preparation_control.cpp"
          "${PROJECT_SOURCE_DIR}/src/runtime/engine/public_types.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_jinja ninfer_text ninfer::json)

ninfer_add_test(ninfer_glimmer_chat_template_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_glimmer_chat_template.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/chat_template.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/prompt_layout.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/preparation_control.cpp"
          "${PROJECT_SOURCE_DIR}/src/runtime/engine/public_types.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_jinja ninfer_text ninfer::json)

ninfer_add_test(ninfer_glimmer_output_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_glimmer_output.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/glimmer_output.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/framed_output.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/mistral_output.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/output_session.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/reasoning_loop.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/tool_call_parser.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/tool_contract.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/tokenizer.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_grammar ninfer_text ninfer::json)

ninfer_add_test(ninfer_qwen3_5_nanbeige_tokenizer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nanbeige_tokenizer.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_loading ninfer::json)

# Mistral 5 (NemoChonk) output decoding, host only; compares with the converted tokenizer only when
# NINFER_NEMOCHONK_TOKENIZER_DIR names it, and uses a toy tokenizer otherwise.
ninfer_add_test(ninfer_mistral5_output_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mistral5_output.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/mistral_output.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/framed_output.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/glimmer_output.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/output_session.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/reasoning_loop.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/tool_call_parser.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/tool_contract.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/tokenizer.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_grammar ninfer_text ninfer::json)

# A test of the whole Frontend on the host: STANDALONE with the frontend sources, so it builds without the kernels.
function(ninfer_add_frontend_test name source)
  set(_ninfer_frontend "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend")
  ninfer_add_test(${name}
    STANDALONE
    SOURCES "${source}"
            "${_ninfer_frontend}/frontend.cpp" "${_ninfer_frontend}/output_session.cpp"
            "${_ninfer_frontend}/reasoning_loop.cpp" "${_ninfer_frontend}/chat_template.cpp"
            "${_ninfer_frontend}/preparation_control.cpp" "${_ninfer_frontend}/bundled_templates.cpp"
            "${_ninfer_frontend}/prompt_layout.cpp" "${_ninfer_frontend}/digest.cpp" "${_ninfer_frontend}/graft.cpp"
            "${_ninfer_frontend}/control_vector.cpp" "${_ninfer_frontend}/processor.cpp"
            "${_ninfer_frontend}/media_cache.cpp" "${_ninfer_frontend}/tool_call_parser.cpp"
            "${_ninfer_frontend}/glimmer_grammar.cpp" "${_ninfer_frontend}/glimmer_output.cpp" "${_ninfer_frontend}/framed_output.cpp"
            "${_ninfer_frontend}/mistral_output.cpp" "${_ninfer_frontend}/tool_contract.cpp"
            "${_ninfer_frontend}/tool_grammar.cpp" "${_ninfer_frontend}/tokenizer.cpp"
            "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/config.cpp"
            "${PROJECT_SOURCE_DIR}/src/models/registry.cpp"
            "${PROJECT_SOURCE_DIR}/src/runtime/engine/public_types.cpp"
    NEEDS_SOURCE_DIR
    LIBRARIES ninfer_media_decode ninfer_jinja ninfer_grammar ninfer_xgrammar ninfer_text ninfer_core ninfer_artifact
              ninfer::json)
  if(TARGET ${name})
    include(${PROJECT_SOURCE_DIR}/cmake/EmbedFile.cmake)
    target_include_directories(${name} PRIVATE "${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp")
    target_include_directories(${name} SYSTEM PRIVATE
      "${PROJECT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson")
    ninfer_embed_file(${name} "${PROJECT_SOURCE_DIR}/tools/chat_templates/qwen3_6.jinja"
                      qwen3_6_chat_template)
    ninfer_embed_file(${name} "${PROJECT_SOURCE_DIR}/tools/chat_templates/qwen3_8.jinja"
                      qwen3_8_chat_template)
  endif()
endfunction()

# The Frontend for NemoChonk (Mistral 5) on the host: prompts against mistral_common's ids, the model card's
# sampling, and output sessions. Compares with the converted tokenizer only when NINFER_NEMOCHONK_TOKENIZER_DIR
# names it.
ninfer_add_frontend_test(ninfer_nemochonk_frontend_test "${CMAKE_CURRENT_LIST_DIR}/test_nemochonk_frontend.cpp")

# Muse Glimmer's constrained output (glimmer_grammar.h), through the Frontend and its output session.
ninfer_add_frontend_test(ninfer_glimmer_constraints_test "${CMAKE_CURRENT_LIST_DIR}/test_glimmer_constraints.cpp")

ninfer_add_test(ninfer_qwen3_5_graft_loader_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_graft_loader.cpp"
  LIBRARIES ninfer_engine ninfer_core ninfer::json)

# PEFT LoRA adapter loading: name mapping, scale, dtypes, refusals, q_proj split, rotated basis
# (CPU only).
ninfer_add_test(ninfer_qwen3_5_lora_loader_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora_loader.cpp"
  LIBRARIES ninfer_model_loading ninfer::json)
# The dense-model control-vector reader (GLP and llama.cpp layouts): CPU only. With
# NINFER_TEST_CONTROL_VECTOR set it also reads that real file against Qwen3.8-27B's shape.
ninfer_add_test(ninfer_qwen3_5_control_vector_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_control_vector.cpp"
  LIBRARIES ninfer_engine ninfer_core)

# KV value means files: round trip, malformed-file refusals, the bundled means' geometry and the
# requests that resolve to no centring (CPU only).
ninfer_add_test(ninfer_qwen3_5_value_centring_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_value_centring.cpp"
  LIBRARIES ninfer_model_runtime)

# KV transform files: reading, malformed-file refusals and the caches they refuse (CPU only).
ninfer_add_test(ninfer_qwen3_5_kv_transform_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kv_transform.cpp"
  LIBRARIES ninfer_model_runtime)

# The reasoning-loop guard's repeated-passage measure (CPU only).
ninfer_add_test(ninfer_qwen3_5_reasoning_loop_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_reasoning_loop.cpp"
  LIBRARIES ninfer_model_runtime)

ninfer_add_test(ninfer_qwen3_5_runtime_mechanisms_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_runtime_mechanisms.cpp"
  LIBRARIES ninfer_engine ninfer_core ninfer::json)

ninfer_add_test(ninfer_qwen3_5_state_image_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_state_image.cpp"
  LIBRARIES ninfer_engine ninfer_core)

ninfer_add_test(ninfer_qwen3_5_state_image_layout_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_state_image_layout.cpp"
  LIBRARIES ninfer_engine ninfer_core)

ninfer_add_test(ninfer_qwen3_5_context_store_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_context_store.cpp"
  LIBRARIES ninfer_engine ninfer_core)

ninfer_add_test(ninfer_qwen3_5_native_transactions_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_native_transactions.cpp"
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_core)
# The same transactions with a speculative backend's second KV pool, State image and decode rounds
# (argument: the backend). DFlash v1 is not registered: the 27B artifact carries no `dflash`
# component, so `ninfer_tests ninfer_qwen3_5_native_transactions_test dflash` runs only against an
# artifact that has one.
ninfer_test_command(ninfer_qwen3_5_native_transactions_command
  ninfer_qwen3_5_native_transactions_test)
add_test(NAME ninfer_qwen3_5_native_transactions_mtp_test
  COMMAND ${ninfer_qwen3_5_native_transactions_command} mtp)
add_test(NAME ninfer_qwen3_5_native_transactions_dflash2_test
  COMMAND ${ninfer_qwen3_5_native_transactions_command} dflash2)

# The pause path's Host accounting on a real Program with MTP's second KV pool (#427):
# pause_host_bytes per pool, pause_snapshot_fits and the real pause agree on shaped Host arenas
# (mixed page strides, image and pages contending for one run, the snapshot reserve) and with shared
# pages; each saved snapshot restores to the unpaused request's token. Argument `dflash` (an
# artifact with a DFlash drafter, e.g. Qwen3.6-35B-A3B) adds masked-draft normalization.
ninfer_add_test(ninfer_qwen3_5_pause_fit_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_pause_fit_real.cpp"
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_core)

# --admission-fit-check on a real Program (#347): live reservations, pages lent from the pool,
# optional capture tails and per-source answers, each at a one-page boundary of a 14-page pool.
ninfer_add_test(ninfer_qwen3_5_admission_fit_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_admission_fit_real.cpp"
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_core)

ninfer_add_test(ninfer_qwen3_5_prefix_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_prefix_real.cpp"
  LIBRARIES ninfer_engine)

ninfer_add_test(ninfer_qwen3_5_context_store_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_context_store_real.cpp"
  LIBRARIES ninfer_engine ninfer_s3_object_store)

ninfer_add_test(ninfer_qwen3_5_preemption_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_preemption_real.cpp"
  LIBRARIES ninfer_engine ninfer::json)

ninfer_add_test(ninfer_qwen3_5_recovery_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_recovery_real.cpp"
  LIBRARIES ninfer_engine)

ninfer_add_test(ninfer_qwen3_5_grammar_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_grammar_real.cpp"
  LIBRARIES ninfer_engine ninfer::json)

ninfer_add_test(ninfer_qwen3_5_tools_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_tools_real.cpp"
  LIBRARIES ninfer_engine ninfer::json)

ninfer_add_test(ninfer_qwen3_5_score_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_score_real.cpp"
  LIBRARIES ninfer_engine)

# Standalone: the symbol wrapping must not reach any other test.
ninfer_add_test(ninfer_qwen3_5_registered_host_memory_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_registered_host_memory.cpp"
  LIBRARIES ninfer_model_runtime ninfer_engine)
if(NOT MSVC)
  target_compile_definitions(ninfer_qwen3_5_registered_host_memory_test PRIVATE NINFER_TEST_LINK_WRAP=1)
  target_link_options(ninfer_qwen3_5_registered_host_memory_test PRIVATE
    "LINKER:--wrap=cudaHostAlloc"
    "LINKER:--wrap=cudaHostRegister")
endif()

ninfer_add_test(ninfer_qwen3_5_vision_workspace_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_workspace.cpp"
  LIBRARIES ninfer_model_runtime ninfer_engine)

# Muse Glimmer 1.5's tower on the real artifact against transformers' FP32 forward. Needs
# NINFER_GLIMMER_VISION_GOLDEN, the output of tools/glimmer/vision_golden.py.
ninfer_add_test(ninfer_qwen3_5_glimmer_vision_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_glimmer_vision_real.cpp"
  LIBRARIES ninfer_model_runtime ninfer_engine)

ninfer_add_test(ninfer_qwen3_5_vision_overlay_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_vision_overlay_real.cpp"
  LIBRARIES ninfer_engine)

# k=7 graph=1 optimized=1 batch=2 kv=int8 vision=0 state_slots=1. The argv fallbacks are k=15,
# batch=8 and 3 state slots, which want about 6.3 GB of runtime reservation and cannot fit beside the
# 20.4 GB artifact on a 24 GB card. This configuration exercises the same DFlash2 accept/rollback
# path and fits, so the test is coverage rather than a standing failure.
ninfer_add_test(ninfer_qwen3_5_dflash2_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_dflash2_real.cpp"
  LIBRARIES ninfer_engine
  TEST_ARGS 7 1 1 2 int8 0 1)
# The same with an rk4v4 cache, where Qwen3.8-27B's rounds verify draft trees (--draft-tree auto):
# with CUDA Graph replay, and eagerly.
ninfer_test_command(ninfer_qwen3_5_dflash2_real_command ninfer_qwen3_5_dflash2_real_test)
add_test(NAME ninfer_qwen3_5_dflash2_tree_real_test
  COMMAND ${ninfer_qwen3_5_dflash2_real_command} 7 1 1 2 rk4v4 0 1)
add_test(NAME ninfer_qwen3_5_dflash2_tree_eager_real_test
  COMMAND ${ninfer_qwen3_5_dflash2_real_command} 7 0 1 2 rk4v4 0 1)

# Adaptive draft window (--adaptive-draft-tokens 3) through the Engine: both neural round widths run
# with CUDA Graph replay (argument 1) and eagerly (argument 0), a new request starts on the
# configured window, and two lanes share one window per round.
ninfer_add_test(ninfer_qwen3_5_adaptive_draft_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_adaptive_draft_real.cpp"
  LIBRARIES ninfer_engine
  TEST_ARGS 1)
ninfer_test_command(ninfer_qwen3_5_adaptive_draft_real_command
  ninfer_qwen3_5_adaptive_draft_real_test)
add_test(NAME ninfer_qwen3_5_adaptive_draft_eager_real_test
  COMMAND ${ninfer_qwen3_5_adaptive_draft_real_command} 0)

# MTP drafts by batch width (--mtp-batch-drafts 3,1,0) through the Engine, with CUDA Graph replay
# (argument 1) and eagerly (argument 0): each width runs its window, and a lane that decoded in
# plain rounds drafts as well afterwards as a lane that was alone throughout.
ninfer_add_test(ninfer_qwen3_5_mtp_batch_window_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_mtp_batch_window_real.cpp"
  LIBRARIES ninfer_engine
  TEST_ARGS 1)
ninfer_test_command(ninfer_qwen3_5_mtp_batch_window_real_command
  ninfer_qwen3_5_mtp_batch_window_real_test)
add_test(NAME ninfer_qwen3_5_mtp_batch_window_eager_real_test
  COMMAND ${ninfer_qwen3_5_mtp_batch_window_real_command} 0)

# Sixteen lanes (--max-concurrency 16) through the Engine: a drafting width above eight requests is
# refused, and sixteen counting requests at once each agree with their solo output.
ninfer_add_test(ninfer_qwen3_5_wide_batch_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_wide_batch_real.cpp"
  LIBRARIES ninfer_engine)

# N-gram copy rounds beside DFlash2: copy exactness against non-speculative greedy, lifecycle,
# context-store restore, a constrained copy, a copying lane beside a drafting lane and preemption
# of copying lanes.
ninfer_add_test(ninfer_qwen3_5_ngram_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_ngram_real.cpp"
  LIBRARIES ninfer_engine ninfer::json)
# The same copies beside MTP, which drafts and verifies through its own round code.
ninfer_test_command(ninfer_qwen3_5_ngram_real_command ninfer_qwen3_5_ngram_real_test)
add_test(NAME ninfer_qwen3_5_mtp_ngram_real_test
  COMMAND ${ninfer_qwen3_5_ngram_real_command} mtp)

# Token log-probabilities under ordinary, MTP and DFlash2 + n-gram decoding: one aligned entry per
# generated token, greedy tokens equal their own top alternative (which ties each speculative verify
# column to its licensed token), and a logprob request beside a plain one.
ninfer_add_test(ninfer_qwen3_5_logprobs_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_logprobs_real.cpp"
  LIBRARIES ninfer_engine)

ninfer_add_test(ninfer_qwen3_5_dflash_prefill_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash_prefill_real.cpp"
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_core)

ninfer_add_test(ninfer_qwen3_5_moe_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_moe_real.cpp"
  LIBRARIES ninfer_engine)

ninfer_add_test(ninfer_qwen3_5_dflash_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_dflash_real.cpp"
  LIBRARIES ninfer_engine)

# Draft-head context rows (--draft-context-rows) on a real artifact: greedy ids unchanged with the
# option on, one and two requests at a time, with both acceptance rates reported.
# NINFER_CONTEXT_ROWS_SPEC selects mtp (default), dflash or dflash2.
ninfer_add_test(ninfer_qwen3_5_context_rows_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_context_rows_real.cpp"
  LIBRARIES ninfer_engine)

# Captures the 27B's own KV/state after a real prompt prefix into graft containers, then checks that
# the installed direct graft reproduces the replayed prefix's greedy output across backends,
# concurrency and cache pressure. NINFER_TEST_GRAFT_REFERENCE=<phantom-kv prefill_kv container> also
# compares the captured tensors with an independently produced (HF) graft for layout agreement.
ninfer_add_test(ninfer_qwen3_5_graft_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_graft_real.cpp"
  LIBRARIES ninfer_engine ninfer_model_runtime ninfer_model_loading ninfer_core ninfer::json)
# LoRA adapters on the 27B: a zero-B adapter is exact, base rounds are unchanged, and with
# NINFER_TEST_LORA a real adapter is stable across graphs, MTP and mixed rounds and keeps its own
# cache identity (NINFER_TEST_LORA_REFERENCE compares with a PEFT run).
ninfer_add_test(ninfer_qwen3_5_lora_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_lora_real.cpp"
  LIBRARIES ninfer_engine ninfer::json)

# The same for Muse Glimmer 1.5, which has its own LoRA sites and no MTP: ordinary and DFlash2 with
# n-gram copies, and prefix-cache separation and reuse. Needs NINFER_TEST_LORA as well.
ninfer_add_test(ninfer_qwen3_5_glimmer_lora_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_glimmer_lora_real.cpp"
  LIBRARIES ninfer_engine ninfer::json)

# Batched prefill (--prefill-batch-tokens): eight concurrent prompts, ordinary and MTP, against
# solo prefill; a second wave reuses cached prefixes and runs through capture frontiers.
ninfer_add_test(ninfer_qwen3_5_prefill_batch_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_prefill_batch_real.cpp"
  LIBRARIES ninfer_engine)

# Control vectors (GGUF --graft) on the 27B: a zero additive vector selected is bit-identical to the
# base, and a loaded but unselected vector changes nothing. NINFER_TEST_CONTROL_VECTOR=<GGUF> also
# checks the real vector's output under graphs on/off, MTP and a concurrent base request.
ninfer_add_test(ninfer_qwen3_5_control_vector_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_control_vector_real.cpp"
  LIBRARIES ninfer_engine)
# KV value centring (--kv-value-means) on the 27B: zero means are bit-identical to none on plain
# decode and MTP, the bundled means are found and graph-invariant, mismatched files are refused,
# and a scoring capture writes a well-formed means file.
ninfer_add_test(ninfer_qwen3_5_value_centring_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_value_centring_real.cpp"
  LIBRARIES ninfer_engine)
ninfer_add_test(ninfer_qwen3_5_stages_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_stages_real.cpp"
  LIBRARIES ninfer_engine)

# Model suspend: greedy output must be identical across a suspend and resume (plain, pinned snapshot,
# host weight copy, two stages, MTP), prefix reuse must survive it, and a model held suspended must
# refuse requests. Reads device memory back to the card before and after, so it needs the GPU alone.
ninfer_add_test(ninfer_qwen3_5_suspend_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_suspend_real.cpp"
  LIBRARIES ninfer_engine ${NINFER_CUDART_TARGET})

ninfer_add_test(ninfer_tool_call_parser_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../../test_tool_call_parser.cpp"
  LIBRARIES ninfer_engine ninfer::json)

ninfer_add_test(ninfer_qwen3_5_visual_scatter_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_visual_scatter.cpp"
  LIBRARIES ninfer_engine ninfer_core)

# The context store under the launchers' DFlash2 profile (K=7, draft head, rk4v4, FP16 GDN state),
# without and with n-gram copy drafting: the stored StateImages carry the draft's local rings, and
# every restored continuation must match the warm control's output and speculation exactly.
ninfer_test_command(ninfer_qwen3_5_context_store_real_command
  ninfer_qwen3_5_context_store_real_test)
add_test(NAME ninfer_qwen3_5_context_store_dflash2_real_test
  COMMAND ${ninfer_qwen3_5_context_store_real_command})
set_tests_properties(ninfer_qwen3_5_context_store_dflash2_real_test PROPERTIES
  ENVIRONMENT "NINFER_STORE_REAL_SPEC=dflash2")
add_test(NAME ninfer_qwen3_5_context_store_ngram_real_test
  COMMAND ${ninfer_qwen3_5_context_store_real_command})
set_tests_properties(ninfer_qwen3_5_context_store_ngram_real_test PROPERTIES
  ENVIRONMENT "NINFER_STORE_REAL_SPEC=dflash2-ngram")

ninfer_test_command(ninfer_qwen3_5_prefix_real_command
  ninfer_qwen3_5_prefix_real_test)
add_test(NAME ninfer_qwen3_5_agent_continuation_real_test
  COMMAND ${ninfer_qwen3_5_prefix_real_command})
set_tests_properties(ninfer_qwen3_5_agent_continuation_real_test PROPERTIES
  ENVIRONMENT "NINFER_PREFIX_REAL_SCENARIO=agent-continuation")
add_test(NAME ninfer_qwen3_5_lossy_prefill_real_test
  COMMAND ${ninfer_qwen3_5_prefix_real_command})
set_tests_properties(ninfer_qwen3_5_lossy_prefill_real_test PROPERTIES
  ENVIRONMENT "NINFER_PREFIX_REAL_SCENARIO=lossy")
# The summary strategy (--lossy-prefill-strategy summary): a cold 40K agent session is summarised
# and its follow-up turn reuses the summarised prompt (lossy_summary_follow_up_turn_reuses).
add_test(NAME ninfer_qwen3_5_lossy_summary_real_test
  COMMAND ${ninfer_qwen3_5_prefix_real_command})
set_tests_properties(ninfer_qwen3_5_lossy_summary_real_test PROPERTIES
  ENVIRONMENT "NINFER_PREFIX_REAL_SCENARIO=lossy-summary")

# Speculative decoding after a lossy long-prompt prefill (40K prompt, rk4v4, keep 0.2): 128 greedy
# tokens with MTP or DFlash2 must equal the same lossy prefill decoded without speculation.
# The program is bundled without a ctest of its own: only the two named tests below run it.
# A host-only tree (no CUDA compiler) cannot link it, like ninfer_add_test's exclusion; the two tests
# below still exist there and are labelled gpu.
if(NOT NINFER_HOST_ONLY)
  ninfer_bundle_program(ninfer_tests ninfer_qwen3_5_lossy_spec_real_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_lossy_spec_real.cpp"
    LIBRARIES ninfer_engine)
  ninfer_test_includes(ninfer_qwen3_5_lossy_spec_real_test)
endif()
ninfer_bundle_command(ninfer_qwen3_5_lossy_spec_real_command ninfer_tests
  ninfer_qwen3_5_lossy_spec_real_test)
add_test(NAME ninfer_qwen3_5_dflash2_after_lossy_real_test
  COMMAND ${ninfer_qwen3_5_lossy_spec_real_command})
set_tests_properties(ninfer_qwen3_5_dflash2_after_lossy_real_test PROPERTIES
  ENVIRONMENT "NINFER_LOSSY_SPEC_REAL=dflash2")
add_test(NAME ninfer_qwen3_5_mtp_after_lossy_real_test
  COMMAND ${ninfer_qwen3_5_lossy_spec_real_command})
set_tests_properties(ninfer_qwen3_5_mtp_after_lossy_real_test PROPERTIES
  ENVIRONMENT "NINFER_LOSSY_SPEC_REAL=mtp")

# scout_a4_kept_overlap: the int4 lossy scout (--lossy-prefill-scout-a4) against the int8 one on 32K
# and 100K haystack prompts (rk4v4, max_context 110592): kept-block Jaccard over the score-chosen
# blocks >= 0.9, and both keep the pass key.
ninfer_add_test(ninfer_qwen3_5_scout_a4_kept_overlap_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_scout_a4_real.cpp"
  LIBRARIES ninfer_engine)

# A real-model test owns the single GPU while its artifact is resident.
set(ninfer_qwen3_5_real_tests
  ninfer_qwen3_5_loading_real_test
  ninfer_qwen3_5_native_transactions_test
  ninfer_qwen3_5_pause_fit_real_test
  ninfer_qwen3_5_admission_fit_real_test
  ninfer_qwen3_5_native_transactions_mtp_test
  ninfer_qwen3_5_native_transactions_dflash2_test
  ninfer_qwen3_5_prefix_real_test
  ninfer_qwen3_5_agent_continuation_real_test
  ninfer_qwen3_5_lossy_prefill_real_test
  ninfer_qwen3_5_lossy_summary_real_test
  ninfer_qwen3_5_dflash2_after_lossy_real_test
  ninfer_qwen3_5_mtp_after_lossy_real_test
  ninfer_qwen3_5_scout_a4_kept_overlap_real_test
  ninfer_qwen3_5_context_store_real_test
  ninfer_qwen3_5_context_store_dflash2_real_test
  ninfer_qwen3_5_context_store_ngram_real_test
  ninfer_qwen3_5_preemption_real_test
  ninfer_qwen3_5_recovery_real_test
  ninfer_qwen3_5_grammar_real_test
  ninfer_qwen3_5_tools_real_test
  ninfer_qwen3_5_score_real_test
  ninfer_qwen3_5_registered_host_memory_test
  ninfer_qwen3_5_vision_workspace_test
  ninfer_qwen3_5_glimmer_vision_real_test
  ninfer_qwen3_5_vision_overlay_real_test
  ninfer_qwen3_5_dflash2_real_test
  ninfer_qwen3_5_dflash2_tree_real_test
  ninfer_qwen3_5_dflash2_tree_eager_real_test
  ninfer_qwen3_5_adaptive_draft_real_test
  ninfer_qwen3_5_adaptive_draft_eager_real_test
  ninfer_qwen3_5_mtp_batch_window_real_test
  ninfer_qwen3_5_mtp_batch_window_eager_real_test
  ninfer_qwen3_5_wide_batch_real_test
  ninfer_qwen3_5_ngram_real_test
  ninfer_qwen3_5_mtp_ngram_real_test
  ninfer_qwen3_5_logprobs_real_test
  ninfer_qwen3_5_context_rows_real_test
  ninfer_qwen3_5_dflash_prefill_real_test
  ninfer_qwen3_5_moe_real_test
  ninfer_qwen3_5_dflash_real_test
  ninfer_qwen3_5_graft_real_test
  ninfer_qwen3_5_lora_real_test
  ninfer_qwen3_5_glimmer_lora_real_test
  ninfer_qwen3_5_prefill_batch_real_test
  ninfer_qwen3_5_control_vector_real_test
  ninfer_qwen3_5_value_centring_real_test
  ninfer_qwen3_5_stages_real_test
  ninfer_qwen3_5_suspend_real_test)
set_tests_properties(${ninfer_qwen3_5_real_tests} PROPERTIES
  SKIP_RETURN_CODE 77
  RUN_SERIAL TRUE
  LABELS "gpu;real")

set_tests_properties(
  ninfer_qwen3_5_state_image_test
  ninfer_qwen3_5_context_store_test
  ninfer_qwen3_5_visual_scatter_test
  PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu")

ninfer_add_test(ninfer_qwen3_5_mtp_graph_profiles_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_graph_profiles.cpp"
  LIBRARIES ninfer_model_runtime ninfer_ops)

ninfer_add_test(ninfer_qwen3_5_speculative_round_shapes_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_speculative_round_shapes.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core)

ninfer_add_test(ninfer_qwen3_5_mlp_a8_decode_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mlp_a8_decode_wiring.cpp"
  LIBRARIES ninfer_model_runtime ninfer_ops)

# The int4 lossy scout's host-side wiring: which matrices go int4, its scratch planning, and every
# other Op refusing the policy.
ninfer_add_test(ninfer_qwen3_5_scout_a4_wiring_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_scout_a4_wiring.cpp"
  LIBRARIES ninfer_model_runtime ninfer_ops)

# Token selection for lossy long-prefill. selection.cpp is compiled into the test directly, so it
# links no kernel library and runs in a host-only tree.
ninfer_add_test(ninfer_qwen3_5_lossy_selection_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lossy_selection.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/program/lossy/selection.cpp"
  LIBRARIES ninfer_core)

# Prompt compaction and gap maps for lossy long-prefill. gap_map.cpp and the prefix digests it
# reuses live in ninfer_model_runtime, so this links that library (and through it the kernels); it is
# cpu-labelled but not host-only.
ninfer_add_test(ninfer_qwen3_5_lossy_gap_map_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lossy_gap_map.cpp"
  LIBRARIES ninfer_model_runtime)

# Lossy-prefill scout arithmetic: GDN layers below the filter layer, scratch sizes, query rows per
# chunk and state slots (header only, links no kernel).
ninfer_add_test(ninfer_qwen3_5_lossy_scout_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lossy_scout_plan.cpp"
  LIBRARIES ninfer_core)

# The lossy-prefill phase rules of one lane: steps, the pause/capture window, M and forced
# tokens (header only, links no kernel).
ninfer_add_test(ninfer_qwen3_5_lossy_flow_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lossy_flow.cpp"
  LIBRARIES ninfer_core)

# Lossy prefill's M for real OpenAI and Anthropic traffic: translator, Frontend, the M rule.
ninfer_add_test(ninfer_qwen3_5_lossy_exact_end_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lossy_exact_end.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_serve ninfer_engine ninfer_core ninfer::json)

# Whether a text prompt's RoPE positions are slot + rope_delta (header only, links no kernel).
ninfer_add_test(ninfer_qwen3_5_text_positions_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_text_positions.cpp"
  LIBRARIES ninfer_core)

# Overlay Vision staging for MTP prefill chunks, including a chunk that ends right before an image
# (header only, links no kernel).
ninfer_add_test(ninfer_qwen3_5_overlay_staging_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_overlay_staging.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_qwen3_5_ngram_proposer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_proposer.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_qwen3_5_draft_window_policy_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_draft_window_policy.cpp"
  LIBRARIES ninfer_core)

# The draft head's context rows (--draft-context-rows): the per-round id set and the head formats
# the option runs with (CPU only).
ninfer_add_test(ninfer_qwen3_5_context_rows_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_context_rows.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core)
# Host only: the columns a prefill chunk's GDN layers are cut at, with more than eight state-split
# boundaries in one chunk (#656).
ninfer_add_test(ninfer_qwen3_5_prefill_state_cuts_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefill_state_cuts.cpp")
# STANDALONE: the Python schema oracle drives this probe by executable path.
ninfer_add_test(ninfer_qwen3_5_tool_constraints_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tool_constraints.cpp"
  LIBRARIES ninfer_model_runtime ninfer_grammar ninfer::json)

add_test(NAME ninfer_qwen3_5_tool_schema_oracle_test
  COMMAND ${CMAKE_COMMAND} -E env
    "PYTHONUTF8=1" "NINFER_TOOL_PROBE=$<TARGET_FILE:ninfer_qwen3_5_tool_constraints_test>"
    ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/test_tool_schema.py")


ninfer_add_test(ninfer_qwen3_5_minicpm5_tokenizer_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_minicpm5_tokenizer.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/tokenizer.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_text ninfer::json)
