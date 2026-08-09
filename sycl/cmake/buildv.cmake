#------------------------------------------------------------------------------
#
# CMake build system for DPC++/SYCL examples
#
# buildv function: builds kernel executable with some additional defines
# expect 2-4 arguments: target source [define] [define]
#
#------------------------------------------------------------------------------
#
# This file is licensed after LGPL v3
# Look at: https://www.gnu.org/licenses/lgpl-3.0.en.html for details
#
#------------------------------------------------------------------------------

include(cmake/builds.cmake)

function(buildv KERNEL SRC)
  set(KSPV "${KERNEL}_SPV")
  add_executable(${KERNEL} ${SRC})
  target_compile_options(${KERNEL} PRIVATE -fsycl)
  target_link_options(${KERNEL} PRIVATE -fsycl)
  target_compile_features(${KERNEL} PRIVATE cxx_std_20)
  builds(${KERNEL} "${ARGV2}" "${ARGV3}")
  target_link_libraries(${KERNEL} PRIVATE testers-frame)
target_link_libraries(${KERNEL} PRIVATE Threads::Threads)
if(USE_BOOST)
  target_link_libraries(${KERNEL} PRIVATE Boost::program_options)
endif()
if(DUMP_SPIRV)
  # object library to prevent linking
  add_library(${KSPV} OBJECT ${SRC})
  target_compile_options(${KSPV} PRIVATE -fsycl -fsycl-device-only -fno-sycl-use-bitcode -o "${KERNEL}.spv")
  target_compile_features(${KSPV} PRIVATE cxx_std_20)
  builds(${KSPV} "${ARGV2}" "${ARGV3}")

  # still link with interface library
  target_link_libraries(${KSPV} PRIVATE testers-frame)
endif()
endfunction() # buildv
