# Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
#
# NemoChonk-Nano-95B-A7B runtime, version one (docs/maintainer/nemochonk-model.md, "Runtime").

# The options it serves and refuses and the device memory refusals (runtime/engine/nemochonk_plan.h; header only).
ninfer_add_test(ninfer_nemochonk_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_plan.cpp"
  LIBRARIES ninfer_runtime_support)

# The Program's lane logic (models/dsv4/program, shared with DeepSeek-V4) over a fake batched forward: batched decode
# rounds, admission's slot and reuse choice, cancellation and faults, prefill steps between decode rounds, the
# single-lane messages. STANDALONE with the Program and frontend sources, so it builds and runs without the kernels.
set(_ninfer_nc_frontend "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend")
ninfer_add_test(ninfer_nemochonk_program_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_program.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/dsv4/program/program.cpp"
          "${_ninfer_nc_frontend}/frontend.cpp" "${_ninfer_nc_frontend}/output_session.cpp"
          "${_ninfer_nc_frontend}/reasoning_loop.cpp" "${_ninfer_nc_frontend}/chat_template.cpp"
          "${_ninfer_nc_frontend}/preparation_control.cpp" "${_ninfer_nc_frontend}/bundled_templates.cpp"
          "${_ninfer_nc_frontend}/prompt_layout.cpp" "${_ninfer_nc_frontend}/digest.cpp" "${_ninfer_nc_frontend}/graft.cpp"
          "${_ninfer_nc_frontend}/control_vector.cpp" "${_ninfer_nc_frontend}/processor.cpp"
          "${_ninfer_nc_frontend}/media_cache.cpp" "${_ninfer_nc_frontend}/tool_call_parser.cpp"
          "${_ninfer_nc_frontend}/glimmer_output.cpp" "${_ninfer_nc_frontend}/framed_output.cpp"
          "${_ninfer_nc_frontend}/mistral_output.cpp" "${_ninfer_nc_frontend}/tool_contract.cpp"
          "${_ninfer_nc_frontend}/tool_grammar.cpp" "${_ninfer_nc_frontend}/tokenizer.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/config.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/registry.cpp"
          "${PROJECT_SOURCE_DIR}/src/runtime/engine/public_types.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_media_decode ninfer_jinja ninfer_grammar ninfer_xgrammar ninfer_text ninfer_core ninfer_artifact
            ninfer::json)
if(TARGET ninfer_nemochonk_program_test)
  include(${PROJECT_SOURCE_DIR}/cmake/EmbedFile.cmake)
  target_include_directories(ninfer_nemochonk_program_test PRIVATE "${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp")
  target_include_directories(ninfer_nemochonk_program_test SYSTEM PRIVATE
    "${PROJECT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson")
  ninfer_embed_file(ninfer_nemochonk_program_test "${PROJECT_SOURCE_DIR}/tools/chat_templates/qwen3_6.jinja"
                    qwen3_6_chat_template)
  ninfer_embed_file(ninfer_nemochonk_program_test "${PROJECT_SOURCE_DIR}/tools/chat_templates/qwen3_8.jinja"
                    qwen3_8_chat_template)
endif()

# Resident expert mode's placement (models/nemochonk/execution/expert_placement.h) over qwen4_exp's LFRU policy, host
# only: the initial placement, the moves that follow the wanted set, every record always in exactly one place, no place
# written while a table entry names it. STANDALONE with its two sources, so it builds without the kernels.
ninfer_add_test(ninfer_nemochonk_expert_placement_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_placement.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/nemochonk/execution/expert_placement.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen4_exp/program/expert_cache/expert_cache.cpp"
  NEEDS_SOURCE_DIR)

# The config parse and its refusals; with NINFER_NEMOCHONK_FIXTURE every parameter binds against the tiny converted
# artifact (names, shapes, formats per block kind, banks in the file). CPU only.
ninfer_add_test(ninfer_nemochonk_load_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_load.cpp"
  LIBRARIES ninfer_model_runtime ninfer_model_loading)

# The whole forward against tools/nemochonk/reference.py's logits on the tiny artifact: prefill, decode, chunking,
# checkpoint restore, the device expert tier and the tensor-core linears (needs NINFER_NEMOCHONK_FIXTURE; skips 77).
ninfer_add_op_test(ninfer_nemochonk_forward_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_forward.cpp"
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_ops ninfer_core)

# The fixture both read: tools/nemochonk/make_runtime_fixture.py writes the tiny checkpoint, converts it and runs the
# CPU reference (seconds). It needs a Python with torch and safetensors, which the build's Python often is not:
# NINFER_TORCH_PYTHON names one. Without it the two tests run without the fixture (the load test's config half; the
# forward test skips).
set(NINFER_TORCH_PYTHON "${Python3_EXECUTABLE}" CACHE FILEPATH "A Python with torch and safetensors, for the NemoChonk test fixture")
execute_process(COMMAND ${NINFER_TORCH_PYTHON} -c "import torch, safetensors"
  RESULT_VARIABLE ninfer_torch_missing OUTPUT_QUIET ERROR_QUIET)
if(ninfer_torch_missing)
  message(STATUS "ninfer_nemochonk_fixture not registered: ${NINFER_TORCH_PYTHON} cannot import torch and safetensors (set NINFER_TORCH_PYTHON)")
else()
  set(ninfer_nemochonk_fixture_dir "${CMAKE_BINARY_DIR}/nemochonk_fixture")
  # CUDA_VISIBLE_DEVICES=-1 (Windows cannot set an empty one): the generator refuses to run with a GPU visible (the reference is CPU only).
  add_test(NAME ninfer_nemochonk_fixture
    COMMAND ${CMAKE_COMMAND} -E env CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1
      ${NINFER_TORCH_PYTHON} -m tools.nemochonk.make_runtime_fixture --out ${ninfer_nemochonk_fixture_dir}
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  set_tests_properties(ninfer_nemochonk_fixture PROPERTIES FIXTURES_SETUP nemochonk_fixture)
  foreach(test IN ITEMS ninfer_nemochonk_load_test ninfer_nemochonk_forward_test)
    set_tests_properties(${test} PROPERTIES FIXTURES_REQUIRED nemochonk_fixture)
    set_property(TEST ${test} APPEND PROPERTY ENVIRONMENT NINFER_NEMOCHONK_FIXTURE=${ninfer_nemochonk_fixture_dir})
  endforeach()

  # Each sublayer of the forward against the reference fed the same streams (tools/nemochonk/check_streams.py): the
  # forward test writes its prompt's streams after every sublayer, the check reads them on the CPU. The end-to-end
  # logits only catch gross errors on this fixture (it amplifies rounding); this catches a sublayer off by 10%.
  # Skips (77) when the forward test did not run on a GPU; the fixture step deletes a previous run's file.
  set(ninfer_nemochonk_streams "${ninfer_nemochonk_fixture_dir}/streams.bin")
  set_property(TEST ninfer_nemochonk_forward_test APPEND PROPERTY ENVIRONMENT NINFER_NEMOCHONK_DUMP_STREAMS=${ninfer_nemochonk_streams})
  set_tests_properties(ninfer_nemochonk_forward_test PROPERTIES FIXTURES_SETUP nemochonk_streams)
  add_test(NAME ninfer_nemochonk_streams_check
    COMMAND ${CMAKE_COMMAND} -E env CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1
      ${NINFER_TORCH_PYTHON} -m tools.nemochonk.check_streams --fixture ${ninfer_nemochonk_fixture_dir}
      --streams ${ninfer_nemochonk_streams}
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  set_tests_properties(ninfer_nemochonk_streams_check PROPERTIES
    FIXTURES_REQUIRED "nemochonk_fixture;nemochonk_streams" SKIP_RETURN_CODE 77)
endif()
