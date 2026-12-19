cmake_minimum_required(VERSION 3.18)
project(tensorlite LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ---- core C++ library ----
add_library(tensorlite_core STATIC src/tensor.cpp src/ops.cpp src/reduce.cpp src/autograd.cpp src/loss.cpp src/optim.cpp)
target_include_directories(tensorlite_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(tensorlite_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ---- Python module tensorlite._core ----
# Under pip (scikit-build-core sets SKBUILD) the module is the whole point, so a missing
# pybind11 is a hard error. A plain C++ build (e.g. CI's ctest step, which has no pybind11)
# just skips it.
if(SKBUILD)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(pybind11 CONFIG REQUIRED)
else()
  find_package(Python COMPONENTS Interpreter Development.Module QUIET)
  find_package(pybind11 CONFIG QUIET)
endif()
if(pybind11_FOUND)
  pybind11_add_module(_core bindings/python_bindings.cpp)
  target_link_libraries(_core PRIVATE tensorlite_core)
  install(TARGETS _core LIBRARY DESTINATION tensorlite)
endif()

# ---- C++ unit tests (GoogleTest) ----
option(TENSORLITE_BUILD_TESTS "Build C++ unit tests" OFF)
if(TENSORLITE_BUILD_TESTS AND NOT SKBUILD)  # never compile GoogleTest inside pip
  find_package(GTest QUIET)
  if(NOT GTest_FOUND)
    include(FetchContent)
    FetchContent_Declare(googletest
      GIT_REPOSITORY https://github.com/google/googletest.git
      GIT_TAG v1.15.2
      GIT_SHALLOW TRUE)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
  endif()
  enable_testing()
  add_executable(tensorlite_tests tests/cpp/test_tensor.cpp tests/cpp/test_ops.cpp tests/cpp/test_reduce.cpp tests/cpp/test_autograd.cpp tests/cpp/test_loss.cpp tests/cpp/test_optim.cpp)
  target_link_libraries(tensorlite_tests PRIVATE tensorlite_core GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(tensorlite_tests)
endif()
