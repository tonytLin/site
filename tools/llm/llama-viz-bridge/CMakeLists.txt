cmake_minimum_required(VERSION 3.16)
project(llama-viz-bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(LLAMA_CPP_DIR "" CACHE PATH "Path to a local llama.cpp checkout")

if(NOT LLAMA_CPP_DIR)
    message(FATAL_ERROR
        "Please specify -DLLAMA_CPP_DIR=/path/to/llama.cpp\n"
        "Example:\n"
        "  cmake -B build -DLLAMA_CPP_DIR=~/llama.cpp\n"
        "  cmake --build build -j"
    )
endif()

if(NOT EXISTS "${LLAMA_CPP_DIR}/include/llama.h")
    message(FATAL_ERROR "Could not find ${LLAMA_CPP_DIR}/include/llama.h. Check LLAMA_CPP_DIR.")
endif()

# Prefer prebuilt llama.cpp/build libraries if available; otherwise add_subdirectory
set(LLAMA_BUILD_DIR "${LLAMA_CPP_DIR}/build" CACHE PATH "Path to prebuilt llama.cpp build directory")

add_executable(llama-viz-bridge llama_viz_bridge.cpp)

target_compile_options(llama-viz-bridge PRIVATE
    -Wall -Wextra -Wno-unused-function
)

find_package(Threads REQUIRED)

if(EXISTS "${LLAMA_BUILD_DIR}/bin/libllama.so" OR EXISTS "${LLAMA_BUILD_DIR}/src/libllama.a" OR EXISTS "${LLAMA_BUILD_DIR}/bin/libllama.dylib")
    message(STATUS "Linking against prebuilt llama.cpp in ${LLAMA_BUILD_DIR}")
    target_include_directories(llama-viz-bridge PRIVATE
        "${LLAMA_CPP_DIR}/include"
        "${LLAMA_CPP_DIR}/ggml/include"
    )
    target_link_directories(llama-viz-bridge PRIVATE
        "${LLAMA_BUILD_DIR}/bin"
        "${LLAMA_BUILD_DIR}/src"
        "${LLAMA_BUILD_DIR}/ggml/src"
    )
    target_link_libraries(llama-viz-bridge PRIVATE
        llama
        ggml
        ggml-base
        Threads::Threads
    )
    set_target_properties(llama-viz-bridge PROPERTIES
        BUILD_RPATH "${LLAMA_BUILD_DIR}/bin;${LLAMA_BUILD_DIR}/src;${LLAMA_BUILD_DIR}/ggml/src"
        INSTALL_RPATH "${LLAMA_BUILD_DIR}/bin;${LLAMA_BUILD_DIR}/src;${LLAMA_BUILD_DIR}/ggml/src"
    )
else()
    message(STATUS "Building llama.cpp from source at ${LLAMA_CPP_DIR}")
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    add_subdirectory("${LLAMA_CPP_DIR}" "${CMAKE_BINARY_DIR}/llama.cpp")
    target_link_libraries(llama-viz-bridge PRIVATE
        llama
        ggml
        Threads::Threads
    )
endif()
