cmake_minimum_required(VERSION 3.16)
project(sparse-lu-solver LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)  # timings are meaningless without optimisation
endif()

# The solver itself is dependency-free ...
add_library(sparselu STATIC src/csr.cpp src/lu.cpp src/rcm.cpp src/generators.cpp)
target_include_directories(sparselu PUBLIC src)
target_compile_options(sparselu PUBLIC -Wall -Wextra -Wpedantic)

# ... Eigen is used only by the benchmark, as an independent reference solver.
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
add_executable(bench src/bench.cpp)
target_link_libraries(bench PRIVATE sparselu Eigen3::Eigen)

enable_testing()
add_executable(test_basic tests/test_basic.cpp)
target_link_libraries(test_basic PRIVATE sparselu)
add_test(NAME basic COMMAND test_basic)
