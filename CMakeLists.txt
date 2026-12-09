cmake_minimum_required(VERSION 3.19 FATAL_ERROR)

project(MultiEngineSpeculativeDecoding LANGUAGES CXX CUDA)

# Resolve FetchContent timestamp warnings by enforcing the NEW policy behavior
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_STANDARD)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

# --- Platform Detection ---
set(PLATFORM_JETSON OFF)
set(PLATFORM_PC OFF)

if(${CMAKE_SYSTEM_PROCESSOR} MATCHES "aarch64")
    message(STATUS ">> Detected ARM64 Architecture (Likely Jetson)")
    add_compile_definitions(PLATFORM_JETSON)
    set(PLATFORM_JETSON ON)
    # Jetson specific CUDA flags (Xavier/Orin use sm_87 for Orin, sm_72 for Xavier)
    # Orin Nano is Ampere architecture (sm_87)
    set(CMAKE_CUDA_ARCHITECTURES 87)
else()
    message(STATUS ">> Detected x86_64 Architecture (PC)")
    add_compile_definitions(PLATFORM_PC)
    set(PLATFORM_PC ON)

    # Auto-detect GPU on PC
    #set(CMAKE_CUDA_ARCHITECTURES native)

    # Default to "86" (RTX 3000) if 'native' detection isn't possible (like in Docker)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 86)
    endif()
endif()

# --- Dependencies ---
include(FetchContent)

FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/b514bdc898e2951020cbdca1304b75f5950d1f59.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# 1. CLI11 for CLI parsing
FetchContent_Declare(
  CLI11
  URL https://github.com/CLIUtils/CLI11/archive/refs/tags/v2.6.1.zip
)
FetchContent_MakeAvailable(CLI11)

FetchContent_Declare(
  json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
)
FetchContent_MakeAvailable(json)

# CUDA & TensorRT
find_package(CUDAToolkit REQUIRED)
set(TRT_SEARCH_PATHS
    /usr/local/tensorrt
    /usr/local/tensorrt/targets/x86_64-linux-gnu
    /usr/local/tensorrt/targets/aarch64-linux-gnu
    /usr
    /usr/local
)

find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS ${TRT_SEARCH_PATHS} ${CUDAToolkit_INCLUDE_DIRS}
    PATH_SUFFIXES include x86_64-linux-gnu aarch64-linux-gnu
)

find_library(NVINFER_LIB NAMES nvinfer libnvinfer.so.10
    HINTS ${TRT_SEARCH_PATHS}
    PATH_SUFFIXES lib lib64 lib/x86_64-linux-gnu lib/aarch64-linux-gnu
)

find_library(NVINFER_PLUGIN_LIB NAMES nvinfer_plugin libnvinfer_plugin.so.10
    HINTS ${TRT_SEARCH_PATHS}
    PATH_SUFFIXES lib lib64 lib/x86_64-linux-gnu lib/aarch64-linux-gnu
)

if(NOT NVINFER_LIB OR NOT TENSORRT_INCLUDE_DIR)
    message(FATAL_ERROR "TensorRT not found. NVINFER_LIB=${NVINFER_LIB}, TENSORRT_INCLUDE_DIR=${TENSORRT_INCLUDE_DIR}")
endif()

message(STATUS ">> Found TensorRT Include: ${TENSORRT_INCLUDE_DIR}")
message(STATUS ">> Found TensorRT Lib:     ${NVINFER_LIB}")
message(STATUS ">> Found TRT Plugin Lib:   ${NVINFER_PLUGIN_LIB}")

# --- Sources ---
file(GLOB_RECURSE SOURCES src/*.cpp src/*.cu include/*.h)

file(GLOB_RECURSE TESTS src/*.cpp src/*.cu include/*.h tests/*.cpp tests/*.cu tests/*.h)
list(REMOVE_ITEM TESTS ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp)

# --- Target ---
add_executable(MultiEngineSpeculativeDecoding ${SOURCES})
set(INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(MultiEngineSpeculativeDecodingTests ${TESTS})
set(TESTS_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/tests)


macro(configure_target target_name includedir)
    set_target_properties(${target_name} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    set_target_properties(${target_name} PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

    target_compile_options(${target_name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler -fopenmp>)
    target_compile_options(${target_name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--default-stream per-thread>)

    target_compile_options(${target_name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

    # -Xnvlink passes the -w flag to the device linker, silencing incompatible library warnings
    target_link_options(${target_name} PRIVATE $<DEVICE_LINK:-Xnvlink -w>)

    target_link_options(${target_name} PRIVATE "-Wl,--disable-new-dtags")

    target_include_directories(${target_name} PRIVATE
        "${includedir}"
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CUDAToolkit_INCLUDE_DIRS}
        ${TENSORRT_INCLUDE_DIR}
    )

    # Consolidated Linking
    target_link_libraries(${target_name} PRIVATE
        ${PLATFORM_LIBS}
        CUDA::cudart
        CUDA::cuda_driver
        ${NVINFER_LIB}
        ${NVINFER_PLUGIN_LIB}
        ${CMAKE_DL_LIBS}
        CLI11::CLI11
        nlohmann_json::nlohmann_json
)
endmacro()

configure_target(MultiEngineSpeculativeDecoding ${INCLUDE_DIR})

configure_target(MultiEngineSpeculativeDecodingTests "${TESTS_INCLUDE_DIR}")

target_link_libraries(MultiEngineSpeculativeDecodingTests PRIVATE GTest::gtest_main GTest::gmock_main)
