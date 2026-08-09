# CMake build for the Intel oneAPI SYCL examples.
# The basic build requires icpx; optional dependencies are enabled explicitly.
#
# Licensed under LGPL-3.0. See the repository license for details.

cmake_minimum_required(VERSION 3.18)

# User-facing build options. Keep these together so `cmake -LH` and this file
# provide a complete view of the supported configuration surface.
option(BUILD_HOST_TESTS "Build queue-free GoogleTest unit tests" OFF)
option(DUMP_SPIRV "Build device-only SPIR-V modules" OFF)
option(INORD "Create in-order SYCL queues" OFF)
option(MEASURE_NORMAL "Measure the reference host implementation" OFF)
option(USE_BOOST "Use Boost.Program_options for command-line parsing" OFF)
option(USE_CIMG "Build CImg-dependent examples" OFF)
option(USE_MKL "Build oneMKL-dependent kernels" OFF)
option(VERIFY "Verify device results against a reference result" OFF)

# Toolchains must be selected before project() initializes the compiler.
include(cmake/toolchain.cmake)

project(syclexamples LANGUAGES CXX)

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  message(FATAL_ERROR
    "This project requires Intel oneAPI icpx "
    "(selected: ${CMAKE_CXX_COMPILER}).")
endif()

include(cmake/dependencies.cmake)

if(WIN32)
  add_compile_options(-EHsc)
endif()

# Function used by leaf directories to define kernel executables.
include(cmake/buildv.cmake)

# interface testers library
add_library(testers-frame INTERFACE)
target_include_directories(testers-frame INTERFACE framework)
if(USE_CIMG)
  target_compile_definitions(testers-frame INTERFACE
    CIMG_ENABLE=1
    cimg_display=0
    cimg_use_jpeg=1)
  target_link_libraries(testers-frame INTERFACE CImg::CImg JPEG::JPEG)
endif()

# enable testing shall go before add_subdir
# https://stackoverflow.com/questions/30250494/ctest-not-detecting-tests
enable_testing()

if(BUILD_HOST_TESTS)
  add_subdirectory(tests)
endif()

# vector additions
add_subdirectory(vadd)

# bitonic sorts
add_subdirectory(bitonic)

# matrix multiplications
add_subdirectory(sgemm)

# histograms
add_subdirectory(histogram)

# reductions
add_subdirectory(reduction)

if(USE_CIMG)
  # image filtering and samplers
  add_subdirectory(filtering)

  # image rotation
  add_subdirectory(rotate)

  # knuth-style boolean machines
  add_subdirectory(boolmachines)
endif()

# Output folder for optional device-only modules.
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/dumps)

# dummy install
install()
