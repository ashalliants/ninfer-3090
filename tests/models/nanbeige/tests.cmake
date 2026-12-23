# Written for NInfer-3090.

# Both Nanbeige forwards against the FP32 reference logits of tools/nanbeige/make_runtime_fixture.py, on its tiny
# artifact (needs NINFER_NANBEIGE_FIXTURE; skips 77). BF16 projections: the Q8_0 kernels exist only at the real
# model's sizes.
ninfer_add_op_test(ninfer_nanbeige_forward_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_forward.cpp"
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_ops ninfer_core)
set_property(TEST ninfer_nanbeige_forward_test APPEND PROPERTY ENVIRONMENT NINFER_NANBEIGE_Q8=0)

# The fixture, generated in seconds where the Python has torch (NINFER_TORCH_PYTHON and its check:
# models/nemochonk/tests.cmake, included first).
if(NOT ninfer_torch_missing)
  set(ninfer_nanbeige_fixture_dir "${CMAKE_BINARY_DIR}/nanbeige_fixture")
  add_test(NAME ninfer_nanbeige_fixture
    COMMAND ${CMAKE_COMMAND} -E env CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1
      ${NINFER_TORCH_PYTHON} -m tools.nanbeige.make_runtime_fixture --out ${ninfer_nanbeige_fixture_dir}
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  set_tests_properties(ninfer_nanbeige_fixture PROPERTIES FIXTURES_SETUP nanbeige_fixture)
  set_tests_properties(ninfer_nanbeige_forward_test PROPERTIES FIXTURES_REQUIRED nanbeige_fixture)
  set_property(TEST ninfer_nanbeige_forward_test APPEND PROPERTY
    ENVIRONMENT NINFER_NANBEIGE_FIXTURE=${ninfer_nanbeige_fixture_dir})
endif()
