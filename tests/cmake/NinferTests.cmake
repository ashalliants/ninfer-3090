# Test declarations are included from tests/CMakeLists.txt so executable paths and
# CTest working directories stay under build/tests.
#
# Tests are programs in the ninfer_tests bundle (cmake/NinferBundles.cmake): one executable instead
# of one per test, each carrying its own copy of the kernel image. Run one by hand with
# `ninfer_tests <name> [args...]`. STANDALONE keeps a test in its own executable, for a test whose
# link options would leak into every other program (symbol wrapping) or that a script invokes as
# an executable path.
#
# NINFER_STANDALONE_TESTS (a list of test names) builds those tests as their own executables too,
# so `ninja <name>` links one test instead of the whole bundle, which carries every test's copy of
# the kernel image. CTest runs them the same way. For iterating on one test:
#   cmake -B build-v100 -DNINFER_STANDALONE_TESTS="ninfer_evictable_kv_pool_test;ninfer_hyper_connection_test"
#   ninja -C build-v100 ninfer_evictable_kv_pool_test
include(${PROJECT_SOURCE_DIR}/cmake/NinferBundles.cmake)

set(NINFER_STANDALONE_TESTS "" CACHE STRING
  "Tests to build as their own executables instead of in the ninfer_tests bundle (semicolon list)")

function(ninfer_test_includes target)
  ninfer_internal_includes(${target})
  # third_party/ggml: the GGML lookup tables the exact host decoder (ops/ggml_blocks_decode.h) and
  # the GGML kernels share.
  target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/tests
    ${PROJECT_SOURCE_DIR}/third_party/ggml)
endfunction()

function(ninfer_add_test name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "NEEDS_SOURCE_DIR;STANDALONE" ""
    "SOURCES;LIBRARIES;TEST_ARGS")
  if(NINFER_HOST_ONLY AND NOT name IN_LIST NINFER_HOST_ONLY_TESTS)
    # A tree with no CUDA compiler cannot build this test. The target and the test still exist, so
    # the calls that configure them afterwards (and $<TARGET_FILE:...> in other tests) keep
    # working, but the target is never built and the test is labelled gpu (TestGpuClasses.cmake).
    add_executable(${name} EXCLUDE_FROM_ALL ${arg_SOURCES})
    target_link_libraries(${name} PRIVATE ${arg_LIBRARIES})
    add_test(NAME ${name} COMMAND ${name} ${arg_TEST_ARGS})
    return()
  endif()
  if(arg_STANDALONE OR name IN_LIST NINFER_STANDALONE_TESTS)
    add_executable(${name} ${arg_SOURCES})
    target_link_libraries(${name} PRIVATE ${arg_LIBRARIES})
    set(command ${name})
  else()
    ninfer_bundle_program(ninfer_tests ${name} SOURCES ${arg_SOURCES} LIBRARIES ${arg_LIBRARIES})
    ninfer_bundle_command(command ninfer_tests ${name})
  endif()
  ninfer_test_includes(${name})
  if(arg_NEEDS_SOURCE_DIR)
    target_compile_definitions(${name} PRIVATE NINFER_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  endif()
  # TEST_ARGS lets a test that takes a configuration on the command line run something this box can
  # actually fit. Without it a test defaults to whatever its argv fallbacks are, which for the
  # real-model tests is a maximum layout that no single 24 GB card can hold -- so the test fails
  # permanently and stops being read. The executable still accepts any other configuration when run
  # by hand.
  add_test(NAME ${name} COMMAND ${command} ${arg_TEST_ARGS})
endfunction()

# The command that runs test program `name`, bundled or standalone, for add_test(COMMAND ...). The
# program may be declared later in the file, so a listed name counts before its target exists.
function(ninfer_test_command out name)
  set(standalone OFF)
  if(name IN_LIST NINFER_STANDALONE_TESTS)
    set(standalone ON)
  elseif(TARGET ${name})
    get_target_property(type ${name} TYPE)
    if(type STREQUAL "EXECUTABLE")
      set(standalone ON)
    endif()
  endif()
  if(standalone)
    set(${out} ${name} PARENT_SCOPE)
  else()
    ninfer_bundle_command(command ninfer_tests ${name})
    set(${out} ${command} PARENT_SCOPE)
  endif()
endfunction()

# A further CTest entry `variant` that runs test program `program` with other arguments. Use this,
# not `COMMAND ninfer_tests <program>`, so the entry still works when the program is listed in
# NINFER_STANDALONE_TESTS.
function(ninfer_add_test_variant variant program)
  ninfer_test_command(command ${program})
  add_test(NAME ${variant} COMMAND ${command} ${ARGN})
endfunction()

# Apply these to the translation unit containing the oracle, including shared
# test support libraries. Executable options do not propagate into those libraries.
function(ninfer_op_oracle_options target)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math>
      $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  endif()
endfunction()

function(ninfer_add_op_test name)
  ninfer_add_test(${name} ${ARGN})
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  ninfer_op_oracle_options(${name})
endfunction()
