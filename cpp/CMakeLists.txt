cmake_minimum_required(VERSION 3.16)
project(biomech_teleop_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -Wpedantic)

# Header-only core library.
add_library(biomech INTERFACE)
target_include_directories(biomech INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Demo executable.
add_executable(biomech_demo src/demo.cpp)
target_link_libraries(biomech_demo PRIVATE biomech)

# Tests (dependency-free harness) wired into CTest.
enable_testing()
add_executable(biomech_tests tests/test_core.cpp)
target_link_libraries(biomech_tests PRIVATE biomech)
add_test(NAME core_tests COMMAND biomech_tests)
