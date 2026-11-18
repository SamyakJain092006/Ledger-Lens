add_library(ledgerlens_core
  src/money.cpp
)
target_include_directories(ledgerlens_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(ledgerlens_core PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -Werror>
)
# Needed later so the static lib can be linked into the pybind11 shared module.
set_target_properties(ledgerlens_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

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
  )
  target_link_libraries(ledgerlens_core_tests PRIVATE ledgerlens_core GTest::gtest_main)

  include(GoogleTest)
  gtest_discover_tests(ledgerlens_core_tests)
endif()
