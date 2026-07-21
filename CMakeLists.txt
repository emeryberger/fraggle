cmake_minimum_required(VERSION 3.16)
project(idealloc LANGUAGES CXX VERSION 0.1.0)

# ---------------------------------------------------------------------------
# idealloc: offline Dynamic Storage Allocation solver.
#   Lamprakos et al., "Futureproof Static Memory Planning" (arXiv:2504.04874).
# Uses Heap Layers (header-only) for the solver's internal scratch allocation.
# ---------------------------------------------------------------------------

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(IDEALLOC_BUILD_TESTS "Build idealloc unit tests" ON)

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

# --- Heap Layers dependency -------------------------------------------------
# Prefer a sibling checkout (matches this dev machine's layout); otherwise fall
# back to FetchContent, exactly as Hoard/DieHard vendor it.
set(HEAP_LAYERS_DIR "" CACHE PATH "Path to a Heap-Layers checkout")
if(NOT HEAP_LAYERS_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../Heap-Layers/heaplayers.h")
  set(HEAP_LAYERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../Heap-Layers")
endif()

if(HEAP_LAYERS_DIR AND EXISTS "${HEAP_LAYERS_DIR}/heaplayers.h")
  message(STATUS "idealloc: using Heap Layers at ${HEAP_LAYERS_DIR}")
else()
  include(FetchContent)
  FetchContent_Declare(
    Heap-Layers
    GIT_REPOSITORY https://github.com/emeryberger/Heap-Layers.git
    GIT_TAG        master
  )
  FetchContent_MakeAvailable(Heap-Layers)
  set(HEAP_LAYERS_DIR "${heap-layers_SOURCE_DIR}")
  message(STATUS "idealloc: fetched Heap Layers into ${HEAP_LAYERS_DIR}")
endif()

# --- Library ----------------------------------------------------------------
add_library(idealloc
  src/job.cpp
  src/placement.cpp
  src/idealloc.cpp
  src/trace.cpp
)
add_library(idealloc::idealloc ALIAS idealloc)

target_include_directories(idealloc
  PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
          $<INSTALL_INTERFACE:include>
  # Heap Layers is a private implementation detail (scratch.h), header-only.
  PRIVATE ${HEAP_LAYERS_DIR}
)

# The iteration search runs on a thread pool.
target_link_libraries(idealloc PUBLIC Threads::Threads)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(idealloc PRIVATE -Wall -Wextra)
endif()

# --- CLI: gap report --------------------------------------------------------
add_executable(idealloc-gap src/gap_main.cpp)
target_link_libraries(idealloc-gap PRIVATE idealloc::idealloc)

# --- Tests ------------------------------------------------------------------
if(IDEALLOC_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
