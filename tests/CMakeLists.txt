find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Before any test is declared: a host-only tree builds only these.
include(cmake/HostOnlyTests.cmake)
include(cmake/NinferTests.cmake)
include(cmake/CoreTests.cmake)
include(artifact/tests.cmake)
include(cmake/RuntimeTests.cmake)
include(cmake/ProductTests.cmake)
include(cmake/BenchSupportTests.cmake)
include(models/qwen3_5/tests.cmake)
include(models/qwen4_exp/tests.cmake)
include(models/dsv4/tests.cmake)
include(models/nemochonk/tests.cmake)
include(models/nanbeige/tests.cmake)
include(models/inkling2/tests.cmake)
include(models/tests.cmake)
include(ops/tests.cmake)

ninfer_finalize_bundle(ninfer_tests)

# A misspelt NINFER_STANDALONE_TESTS entry would otherwise be ignored without a word.
foreach(name IN LISTS NINFER_STANDALONE_TESTS)
  if(NOT TARGET ${name})
    message(FATAL_ERROR "NINFER_STANDALONE_TESTS names ${name}, which is not a test program")
  endif()
endforeach()

# After every test above exists: label each one cpu or gpu (see the file for what that means).
include(cmake/TestGpuClasses.cmake)
