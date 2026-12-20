cmake_minimum_required(VERSION 4.3)

project(rule30 LANGUAGES CXX)

# default to an optimized build: without an explicit -DCMAKE_BUILD_TYPE a
# fresh configure would otherwise produce -O0 binaries (and meaningless
# benchmarks).
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# per-file ISA baseline:
#   rule30_avx512.cpp needs AVX-512 (x86-64-v4)
#   rule30_avx2.cpp   needs AVX2    (x86-64-v3)
#   everything else   baseline      (x86-64-v2)
set_source_files_properties(rule30_avx512.cpp PROPERTIES COMPILE_OPTIONS -march=x86-64-v4)
# test/bench-only kernels (rule30_test_kernels.cpp) need AVX512 ternary logic
# for the skip kernels; it is not part of the rule30 executable.
set_source_files_properties(rule30_test_kernels.cpp PROPERTIES COMPILE_OPTIONS -march=x86-64-v4)
set_source_files_properties(rule30_avx2.cpp PROPERTIES COMPILE_OPTIONS -march=x86-64-v3)
set_source_files_properties(main.cpp rule30.cpp certifier.cpp rule30_sse.cpp PROPERTIES COMPILE_OPTIONS -march=x86-64-v2)
add_executable(rule30 main.cpp rule30.cpp rule30_avx2.cpp rule30_avx512.cpp rule30_sse.cpp certifier.cpp)
target_compile_options(rule30 PRIVATE -Wall -Wextra -Werror -march=x86-64-v2)

option(ENABLE_UBSAN "Enable the undefined behavior sanitizer (-fsanitize=undefined)" OFF)

if(ENABLE_UBSAN)
  target_compile_options(rule30 PRIVATE -fsanitize=undefined)
  target_link_options(rule30 PRIVATE -fsanitize=undefined)
endif()

option(BUILD_TESTS "Build the test executable" ON)

if(BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.18.0
  )
  FetchContent_MakeAvailable(googletest)

  add_executable(test test.cpp rule30_avx512.cpp rule30_avx2.cpp rule30_sse.cpp rule30.cpp rule30_test_kernels.cpp certifier.cpp)
  target_compile_options(test PRIVATE -Wall -Wextra -Werror -march=x86-64-v3 -fsanitize=undefined)
  target_link_options(test PRIVATE -fsanitize=undefined)
  target_link_libraries(test PRIVATE GTest::gtest_main)

  find_package(benchmark REQUIRED)
  add_executable(bench bench.cpp rule30.cpp rule30_avx2.cpp rule30_avx512.cpp rule30_sse.cpp rule30_test_kernels.cpp)
  target_compile_options(bench PRIVATE -Wall -Wextra -Werror -march=x86-64-v3)
  target_link_libraries(bench benchmark::benchmark)
endif()
