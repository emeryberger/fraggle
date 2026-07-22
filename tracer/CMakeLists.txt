# Build the alloc8-based tracing allocator, libfragtrace.
#
#   cmake -S . -B build
#   cmake --build build
#
# Produces build/libfragtrace.{so,dylib}. Preload it to capture a trace:
#
#   Linux:  FRAGTRACE_OUT=app.jsonl LD_PRELOAD=build/libfragtrace.so ./app
#   macOS:  FRAGTRACE_OUT=app.jsonl DYLD_INSERT_LIBRARIES=build/libfragtrace.dylib ./app
#
# alloc8 is located from a sibling checkout (../../alloc8, matching this dev
# machine's layout) or fetched, pinned for reproducibility. Override the pin
# with -DALLOC8_TAG=<sha>.

cmake_minimum_required(VERSION 3.16)
project(fragtrace CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Pinned alloc8 revision (override with -DALLOC8_TAG=<branch|tag|sha>).
set(ALLOC8_TAG "1c5c8f98e017eb65b7665a84000b43220ca93e37"
    CACHE STRING "alloc8 git ref to fetch")

set(ALLOC8_LOCAL "" CACHE PATH "Path to a local alloc8 checkout")
if(NOT ALLOC8_LOCAL AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../alloc8/CMakeLists.txt")
  set(ALLOC8_LOCAL "${CMAKE_CURRENT_SOURCE_DIR}/../../alloc8")
endif()

if(ALLOC8_LOCAL AND EXISTS "${ALLOC8_LOCAL}/CMakeLists.txt")
  message(STATUS "fragtrace: using local alloc8 at ${ALLOC8_LOCAL}")
  add_subdirectory("${ALLOC8_LOCAL}" alloc8-build)
else()
  include(FetchContent)
  FetchContent_Declare(
    alloc8
    GIT_REPOSITORY https://github.com/emeryberger/alloc8.git
    GIT_TAG        ${ALLOC8_TAG}
  )
  FetchContent_MakeAvailable(alloc8)
  message(STATUS "fragtrace: fetched alloc8 (${ALLOC8_TAG})")
endif()

# Our source + alloc8's platform interpose sources (exported by alloc8's CMake).
add_library(fragtrace SHARED
  fragtrace.cpp
  ${ALLOC8_INTERPOSE_SOURCES}
)
target_link_libraries(fragtrace PRIVATE alloc8::interpose)

set_target_properties(fragtrace PROPERTIES OUTPUT_NAME "fragtrace" PREFIX "lib")
if(APPLE)
  set_target_properties(fragtrace PROPERTIES SUFFIX ".dylib")
endif()
