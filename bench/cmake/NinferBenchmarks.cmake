# Microbenchmarks are programs in the ninfer_benches bundle (cmake/NinferBundles.cmake): one
# executable instead of one per benchmark, each carrying its own copy of the kernel image. Run one
# with `ninfer_benches <name> [args...]`; `ninfer_benches --list` names them. The product benchmark
# ninfer_bench stays its own executable.
#
# NINFER_STANDALONE_BENCHES (a list of benchmark names) builds those as their own executables instead, so
# `ninja <name>` compiles one benchmark rather than the bundle's ~70 op benchmarks (as NINFER_STANDALONE_TESTS does
# for tests):
#   cmake -B build-nc -DNINFER_BUILD_BENCHMARKS=ON -DNINFER_STANDALONE_BENCHES=ninfer_nemochonk_decode_bench
#   ninja -C build-nc ninfer_nemochonk_decode_bench
include(${PROJECT_SOURCE_DIR}/cmake/NinferBundles.cmake)

set(NINFER_STANDALONE_BENCHES "" CACHE STRING
  "Benchmarks to build as their own executables instead of in the ninfer_benches bundle (semicolon list)")

function(ninfer_add_bench name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "SOURCES;LIBRARIES")
  if(name IN_LIST NINFER_STANDALONE_BENCHES)
    add_executable(${name} ${arg_SOURCES})
    target_link_libraries(${name} PRIVATE ${arg_LIBRARIES})
  else()
    ninfer_bundle_program(ninfer_benches ${name} SOURCES ${arg_SOURCES} LIBRARIES ${arg_LIBRARIES})
  endif()
  ninfer_internal_includes(${name})
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endfunction()

function(ninfer_add_op_bench name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "SOURCES")
  ninfer_add_bench(${name} SOURCES ${arg_SOURCES} LIBRARIES ninfer_ops)
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ops)
endfunction()
