# Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
#
# NemoChonk-Nano-95B-A7B runtime, version one (docs/maintainer/nemochonk-model.md, "Runtime").

# The options it serves and refuses and the device memory refusals (runtime/engine/nemochonk_plan.h; header only).
ninfer_add_test(ninfer_nemochonk_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_plan.cpp"
  LIBRARIES ninfer_runtime_support)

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
  # CUDA_VISIBLE_DEVICES empty: the generator refuses to run with a GPU visible (the reference is CPU only).
  add_test(NAME ninfer_nemochonk_fixture
    COMMAND ${CMAKE_COMMAND} -E env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
      ${NINFER_TORCH_PYTHON} -m tools.nemochonk.make_runtime_fixture --out ${ninfer_nemochonk_fixture_dir}
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  set_tests_properties(ninfer_nemochonk_fixture PROPERTIES FIXTURES_SETUP nemochonk_fixture)
  foreach(test IN ITEMS ninfer_nemochonk_load_test ninfer_nemochonk_forward_test)
    set_tests_properties(${test} PROPERTIES FIXTURES_REQUIRED nemochonk_fixture)
    set_property(TEST ${test} APPEND PROPERTY ENVIRONMENT NINFER_NEMOCHONK_FIXTURE=${ninfer_nemochonk_fixture_dir})
  endforeach()
endif()
