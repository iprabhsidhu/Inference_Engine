cmake_minimum_required(VERSION 3.28)
project(inference_engine)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    message(STATUS "CUDA enable: ${CMAKE_CUDA_COMPILER}")
else()
    message(STATUS "CUDA not found: building CPU-only version")
endif()

# Add Googletests
include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.18.0
)

# For Windows: Prevent overriding the parents project's compiler settings
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# Enable testing
enable_testing()

# Main application source (exlcuidng main.cpp)
file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS "src/*.cpp")
file(GLOB_RECURSE HEADERS CONFIGURE_DEPENDS "include/*.h")
list(FILTER SOURCES EXCLUDE REGEX ".*main\\.cpp$")

if(CMAKE_CUDA_COMPILER)
    file(GLOB_RECURSE CUDA_SOURCES CONFIGURE_DEPENDS "src/*.cu")
    list(APPEND SOURCES ${CUDA_SOURCES})
endif()

# Create a library with core functionality
add_library(inference_core ${SOURCES} ${HEADERS})
target_include_directories(inference_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(CMAKE_CUDA_COMPILER)
    find_package(CUDAToolkit REQUIRED)
    target_compile_definitions(inference_core PUBLIC USE_CUDA)
    target_include_directories(inference_core SYSTEM PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(inference_core PUBLIC CUDA::cudart)
    if(MSVC)
        target_compile_options(inference_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/std:c++17>)
    endif()
endif()

# Main executable
add_executable(cpp_inference src/main.cpp)
target_link_libraries(cpp_inference PRIVATE inference_core)

# Tests
file(GLOB TEST_SOURCES "tests/*.cpp")
add_executable(run_tests ${TEST_SOURCES})
target_link_libraries(run_tests PRIVATE inference_core gtest gtest_main)

# Register tests
include (GoogleTest)
gtest_discover_tests(run_tests)
