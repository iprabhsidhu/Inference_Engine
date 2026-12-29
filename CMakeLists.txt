cmake_minimum_required(VERSION 3.28)
project(inference_engine)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include_directories(include)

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
file(GLOB_RECURSE SOURCES "src/*.cpp")
list(FILTER SOURCES EXCLUDE REGEX ".*main\\.cpp$")

# Create a library with core functionality
add_library(inference_core ${SOURCES})
target_include_directories(inference_core PUBLIC ${CMAKE_CURRENT_SOURCES_DIR}/include)

# Main executable
add_executable(cpp_inference src/main.cpp)
target_link_libraries(cpp_inference PRIVATE inference_core)

# Tests
file(GLOB TEST_SOURCES "tests/*.cpp")
add_executable(run_tests ${TEST_SOURCES})
target_link_libraries(run_tests PRIVATE gtest gtest_main)

# Register tests
include (GoogleTest)
gtest_discover_tests(run_tests)
