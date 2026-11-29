add_library(ledgerlens_core
  src/money.cpp
  src/recon.cpp
  src/csv.cpp
  src/fraud.cpp
)
target_include_directories(ledgerlens_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(ledgerlens_core PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -Werror>
)
# Needed so the static lib can be linked into the pybind11 shared module.
set_target_properties(ledgerlens_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Standalone CLI used by benchmarks: ledgerlens_recon <data_dir> [breaks.csv]
add_executable(ledgerlens_recon tools/recon_main.cpp)
target_link_libraries(ledgerlens_recon PRIVATE ledgerlens_core)
add_executable(ledgerlens_fraud_bench tools/fraud_bench.cpp)
target_link_libraries(ledgerlens_fraud_bench PRIVATE ledgerlens_core)

# ---- Python module (ledgerlens._core) --------------------------------------
option(LEDGERLENS_BUILD_PYTHON "Build the pybind11 Python module" ON)
if(LEDGERLENS_BUILD_PYTHON)
  find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
  if(NOT pybind11_DIR)
    execute_process(
      COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
      OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE _pyb_rc)
    if(NOT _pyb_rc EQUAL 0)
      message(FATAL_ERROR "pybind11 not found for ${Python_EXECUTABLE}. Run `uv sync` first "
                          "or pass -DLEDGERLENS_BUILD_PYTHON=OFF.")
    endif()
  endif()
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core python/bindings.cpp)
  target_link_libraries(_core PRIVATE ledgerlens_core)
  # Drop the built module straight into the Python package.
  set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/ledgerlens)
endif()

# ---- Tests -------------------------------------------------------------------
if(LEDGERLENS_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  add_executable(ledgerlens_core_tests
    tests/test_money.cpp
    tests/test_recon.cpp
    tests/test_csv.cpp
    tests/test_fraud.cpp
  )
  target_link_libraries(ledgerlens_core_tests PRIVATE ledgerlens_core GTest::gtest_main)

  include(GoogleTest)
  gtest_discover_tests(ledgerlens_core_tests)
endif()
