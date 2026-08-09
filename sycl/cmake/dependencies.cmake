# Resolve dependencies after project() has initialized the compiler.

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
