# Select pre-project toolchains and compilers.

# Optional third-party libraries are supplied by vcpkg manifest features. The
# basic build remains independent of vcpkg.
if(USE_CIMG OR USE_BOOST)
  if(NOT VCPKG_ROOT AND DEFINED ENV{VCPKG_ROOT})
    set(VCPKG_ROOT "$ENV{VCPKG_ROOT}" CACHE PATH "Path to a vcpkg checkout")
  endif()
  if(NOT VCPKG_ROOT)
    message(FATAL_ERROR
      "The requested USE_CIMG/USE_BOOST option requires vcpkg. Pass "
      "-DVCPKG_ROOT=/path/to/vcpkg or define the VCPKG_ROOT environment "
      "variable.")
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
      "CMAKE_TOOLCHAIN_FILE is already set to '${CMAKE_TOOLCHAIN_FILE}'. "
      "Use a fresh build directory.")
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

# icpx is the supported compiler. An explicit compiler or toolchain supplied
# by the caller still takes precedence.
if(NOT DEFINED CMAKE_CXX_COMPILER)
  find_program(ICPX_EXECUTABLE NAMES icpx REQUIRED)
  set(CMAKE_CXX_COMPILER "${ICPX_EXECUTABLE}" CACHE FILEPATH
      "SYCL C++ compiler")
endif()
