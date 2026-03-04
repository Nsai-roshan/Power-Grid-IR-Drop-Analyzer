cmake_minimum_required(VERSION 3.16)

project(PowerGridIRDropAnalyzer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)

find_package(Eigen3 3.3 QUIET NO_MODULE)

if(NOT Eigen3_FOUND)
    FetchContent_Declare(
        eigen
        URL https://gitlab.com/libeigen/eigen/-/archive/3.3.9/eigen-3.3.9.tar.gz
    )
    FetchContent_MakeAvailable(eigen)
endif()

add_executable(power_grid_ir_drop
    src/benchmark.cpp
    src/main.cpp
    src/output.cpp
    src/solver.cpp
)

target_include_directories(power_grid_ir_drop PRIVATE src)

if(TARGET Eigen3::Eigen)
    target_link_libraries(power_grid_ir_drop PRIVATE Eigen3::Eigen)
else()
    target_include_directories(power_grid_ir_drop PRIVATE ${eigen_SOURCE_DIR})
endif()

if(MSVC)
    target_compile_options(power_grid_ir_drop PRIVATE /W4)
else()
    target_compile_options(power_grid_ir_drop PRIVATE -Wall -Wextra -Wpedantic)
endif()
