# CMake build for the Intel oneAPI SYCL examples.
# The basic build requires icpx; optional dependencies are enabled explicitly.
#
# Licensed under LGPL-3.0. See the repository license for details.

cmake_minimum_required(VERSION 3.18)

# User-facing build options. Keep these together so `cmake -LH` and this file
# provide a complete view of the supported configuration surface.
option(BUILD_HOST_TESTS "Build queue-free GoogleTest unit tests" OFF)
option(DUMP_SPIRV "Build device-only SPIR-V modules" OFF)
option(NATIVE_CPU "Compile SYCL device code for the Native CPU backend" OFF)
option(OPENCL_CPU "Compile SYCL device code ahead of time for OpenCL CPU" OFF)
option(USE_BOOST "Use Boost.Program_options for command-line parsing" OFF)
option(USE_CIMG "Build CImg-dependent examples" OFF)
option(USE_MKL "Build oneMKL-dependent kernels" OFF)

# Toolchains must be selected before project() initializes the compiler.
include(cmake/toolchain.cmake)

project(syclexamples LANGUAGES CXX)

if(NATIVE_CPU AND OPENCL_CPU)
  message(FATAL_ERROR
    "NATIVE_CPU and OPENCL_CPU select different CPU backends and cannot be "
    "enabled together. Use separate build directories.")
endif()

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM" AND
   NOT (NATIVE_CPU AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang"))
  message(FATAL_ERROR
    "This project requires Intel oneAPI icpx, or an upstream DPC++ clang++ "
    "when NATIVE_CPU is enabled "
    "(selected: ${CMAKE_CXX_COMPILER}).")
endif()

if(NATIVE_CPU)
  include(CheckCXXSourceCompiles)
  set(_SAVED_CMAKE_REQUIRED_FLAGS "${CMAKE_REQUIRED_FLAGS}")
  set(CMAKE_REQUIRED_FLAGS
      "${CMAKE_REQUIRED_FLAGS} -fsycl -fsycl-targets=native_cpu")
  check_cxx_source_compiles([=[
    #include <sycl/sycl.hpp>
    int main() {
      auto NativeCPUSelector = [](const sycl::device &Device) {
        return Device.get_backend() == sycl::backend::ext_oneapi_native_cpu
                   ? 1
                   : -1;
      };
      sycl::queue Queue{NativeCPUSelector};
      Queue.single_task([=]() {}).wait();
    }
  ]=] HAVE_SYCL_NATIVE_CPU)
  set(CMAKE_REQUIRED_FLAGS "${_SAVED_CMAKE_REQUIRED_FLAGS}")
  unset(_SAVED_CMAKE_REQUIRED_FLAGS)

  if(NOT HAVE_SYCL_NATIVE_CPU)
    message(FATAL_ERROR
      "NATIVE_CPU was requested, but '${CMAKE_CXX_COMPILER}' cannot compile "
      "and link a Native CPU SYCL program. The compiler must include the "
      "Native CPU libclc files and Unified Runtime adapter. Intel oneAPI "
      "packages may omit these experimental components; an upstream DPC++ "
      "toolchain built with --native_cpu can be selected with "
      "-DCMAKE_CXX_COMPILER=/path/to/clang++.")
  endif()
endif()

if(OPENCL_CPU)
  include(CheckCXXSourceRuns)
  set(_SAVED_CMAKE_REQUIRED_FLAGS "${CMAKE_REQUIRED_FLAGS}")
  set(CMAKE_REQUIRED_FLAGS
      "${CMAKE_REQUIRED_FLAGS} -fsycl -fsycl-targets=spir64_x86_64")
  check_cxx_source_runs([=[
    #include <sycl/sycl.hpp>
    int main() {
      auto OpenCLCPUSelector = [](const sycl::device &Device) {
        return Device.get_backend() == sycl::backend::opencl && Device.is_cpu()
                   ? 1
                   : -1;
      };
      sycl::queue Queue{OpenCLCPUSelector};
      Queue.single_task([=]() {}).wait();
    }
  ]=] SYCL_OPENCL_CPU_RUNTIME_WORKS)
  set(CMAKE_REQUIRED_FLAGS "${_SAVED_CMAKE_REQUIRED_FLAGS}")
  unset(_SAVED_CMAKE_REQUIRED_FLAGS)

  if(NOT SYCL_OPENCL_CPU_RUNTIME_WORKS)
    message(FATAL_ERROR
      "OPENCL_CPU was requested, but the configuration probe could not "
      "compile and run a spir64_x86_64 kernel on an OpenCL CPU device. "
      "Check that both the oneAPI CPU AOT tools and "
      "intel-oneapi-runtime-opencl are installed, then inspect sycl-ls.")
  endif()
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
if(NATIVE_CPU)
  target_compile_definitions(testers-frame INTERFACE
    SYCLTESTERS_NATIVE_CPU=1)
endif()
if(OPENCL_CPU)
  target_compile_definitions(testers-frame INTERFACE
    SYCLTESTERS_OPENCL_CPU=1)
endif()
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
