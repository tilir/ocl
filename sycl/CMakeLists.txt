#------------------------------------------------------------------------------
#
# CMake build system for DPC++/SYCL examples
#
# on linux (or windows with unix makefiles)
# Initialize oneAPI first, then configure normally:
# source /opt/intel/oneapi/setvars.sh
# cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#
# on windows it is like
# with Visual Studio: cmake -T "Intel(R) oneAPI DPC++ Compiler" ..
# with Ninja: cmake -GNinja -S . -B build -DCMAKE_CXX_COMPILER=icpx
#
# on Windows run tests as: cmake --build . --target test
# also: ctest --force-new-ctest-process --rerun-failed --output-on-failure
#
# Running on Windows with env
# > set "SYCL_DEVICE_FILTER=cpu" & sgemm\matmult_local.exe
# also set "SYCL_CACHE_PERSISTENT=1" is useful to not spend time recompiling
#
#------------------------------------------------------------------------------
#
#  Macros to control things:
#  -DUSE_BOOST=1 to use Boost.Program_options through vcpkg
#  -DRUNHOST=1 run without GPU (SYCL as a host code)
#  -DMEASURE_NORMAL=1 to measure with reference code
#  -DVERIFY=1 to verify results (for instance that sorting actually sorted smth)
#  -DINORD=1 to use inorder queues
#  -DUSE_MKL=1 to build MKL-dependent kernels
#  -DUSE_CIMG=1 to build CIMG-dependent kernels
#
#------------------------------------------------------------------------------
#
# This file is licensed after LGPL v3
# Look at: https://www.gnu.org/licenses/lgpl-3.0.en.html for details
#
#------------------------------------------------------------------------------

# for check with host:
# cmake -S . -B build -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release -DMEASURE_NORMAL=1 -DVERIFY=1
# for SPIRV dumps:
# cmake -S . -B build -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release -DDUMP_SPIRV=1
# for release measurements try:
# cmake -S . -B build -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release

cmake_minimum_required(VERSION 3.15)

option(USE_CIMG "Build CImg-dependent examples" OFF)
option(USE_BOOST "Use Boost.Program_options for command-line parsing" OFF)
option(DUMP_SPIRV "Build device-only SPIR-V modules" OFF)
option(INORD "Create in-order SYCL queues" OFF)

# Optional third-party libraries are supplied by manifest features. Select the
# vcpkg toolchain before project() initializes the compiler, but only when an
# explicitly requested feature needs it.
if(USE_CIMG OR USE_BOOST)
  if(NOT VCPKG_ROOT AND DEFINED ENV{VCPKG_ROOT})
    set(VCPKG_ROOT "$ENV{VCPKG_ROOT}" CACHE PATH "Path to a vcpkg checkout")
  endif()
  if(NOT VCPKG_ROOT)
    message(FATAL_ERROR
      "The requested USE_CIMG/USE_BOOST option requires vcpkg. Pass "
      "-DVCPKG_ROOT=/path/to/vcpkg "
      "or define the VCPKG_ROOT environment variable.")
  endif()

  set(_VCPKG_TOOLCHAIN "${VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake")
  if(NOT EXISTS "${_VCPKG_TOOLCHAIN}")
    message(FATAL_ERROR
      "VCPKG_ROOT does not point to a bootstrapped vcpkg checkout: "
      "${_VCPKG_TOOLCHAIN} was not found.")
  endif()
  if(DEFINED CMAKE_TOOLCHAIN_FILE AND
     NOT "${CMAKE_TOOLCHAIN_FILE}" STREQUAL "${_VCPKG_TOOLCHAIN}")
    message(FATAL_ERROR
      "An optional dependency selects the vcpkg toolchain, but "
      "CMAKE_TOOLCHAIN_FILE is "
      "already set to '${CMAKE_TOOLCHAIN_FILE}'. Use a fresh build directory.")
  endif()
  set(CMAKE_TOOLCHAIN_FILE "${_VCPKG_TOOLCHAIN}" CACHE FILEPATH
      "vcpkg toolchain selected for optional dependencies")

  set(_VCPKG_FEATURES)
  if(USE_CIMG)
    list(APPEND _VCPKG_FEATURES cimg)
  endif()
  if(USE_BOOST)
    list(APPEND _VCPKG_FEATURES boost)
  endif()
  set(VCPKG_MANIFEST_FEATURES "${_VCPKG_FEATURES}" CACHE STRING
      "vcpkg manifest features selected by project options" FORCE)
endif()

# icpx is the supported compiler for current oneAPI releases.  Select it by
# default while still allowing an explicit toolchain/compiler on the command
# line to take precedence.
if(NOT DEFINED CMAKE_CXX_COMPILER)
  find_program(ICPX_EXECUTABLE NAMES icpx REQUIRED)
  set(CMAKE_CXX_COMPILER "${ICPX_EXECUTABLE}" CACHE FILEPATH "SYCL C++ compiler")
endif()

project(syclexamples LANGUAGES CXX)

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  message(FATAL_ERROR "This project requires Intel oneAPI icpx (selected: ${CMAKE_CXX_COMPILER}).")
endif()

option(MEASURE_NORMAL "Measure the reference host implementation" OFF)
option(BUILD_HOST_TESTS "Build queue-free GoogleTest unit tests" OFF)
option(USE_MKL "Build oneMKL-dependent kernels" OFF)
option(VERIFY "Verify device results against a reference result" OFF)

find_package(Threads REQUIRED)

if(USE_CIMG)
  find_package(CImg CONFIG REQUIRED)
  find_package(JPEG REQUIRED)
endif()

if(USE_BOOST)
  find_package(Boost CONFIG REQUIRED COMPONENTS program_options)
endif()

if(USE_MKL)
  find_package(MKL CONFIG QUIET)
  if(NOT MKL_FOUND)
    message(FATAL_ERROR
      "oneMKL was requested but its CMake package was not found. "
      "Initialize the oneAPI environment first, for example:\n"
      "  source /opt/intel/oneapi/setvars.sh\n"
      "Then run CMake again (or set MKL_DIR explicitly).")
  endif()
endif()

if(WIN32)
  add_compile_options(-EHsc)
endif()

# function to build single kernel
# RUNHOST and MEASURE_NORMAL env consumed here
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

# bitnoic sorts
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

# dump folder for shader dumps if any
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/dumps)

# dummy install
install()
