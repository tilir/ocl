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
  if(NATIVE_CPU)
    target_compile_options(${KERNEL} PRIVATE -fsycl-targets=native_cpu)
    target_link_options(${KERNEL} PRIVATE -fsycl-targets=native_cpu)
  elseif(OPENCL_CPU)
    target_compile_options(${KERNEL} PRIVATE -fsycl-targets=spir64_x86_64)
    target_link_options(${KERNEL} PRIVATE -fsycl-targets=spir64_x86_64)
  endif()
  target_compile_features(${KERNEL} PRIVATE cxx_std_20)
  builds(${KERNEL} "${ARGV2}" "${ARGV3}")
  target_link_libraries(${KERNEL} PRIVATE testers-frame)
  target_link_libraries(${KERNEL} PRIVATE Threads::Threads)
  if(USE_BOOST)
    target_link_libraries(${KERNEL} PRIVATE Boost::program_options)
  endif()

  if(DUMP_SPIRV)
    set(KSPV_OBJECT "${KSPV}_OBJECT")
    set(KSPV_OUTPUT "${CMAKE_BINARY_DIR}/dumps/${KERNEL}.spv")

    # CMake still names object-library outputs *.o, but icpx writes SPIR-V into
    # that object when explicitly asked for a device object. Keep the object
    # target internal and expose a target that copies it to a stable *.spv
    # path after compilation.
    add_library(${KSPV_OBJECT} OBJECT EXCLUDE_FROM_ALL ${SRC})
    target_compile_options(${KSPV_OBJECT} PRIVATE
      -fsycl
      -fsycl-device-only
      -fsycl-device-obj=spirv)
    target_compile_features(${KSPV_OBJECT} PRIVATE cxx_std_20)
    builds(${KSPV_OBJECT} "${ARGV2}" "${ARGV3}")

    target_link_libraries(${KSPV_OBJECT} PRIVATE testers-frame)
    if(USE_BOOST)
      target_link_libraries(${KSPV_OBJECT} PRIVATE Boost::program_options)
    endif()

    add_custom_target(${KSPV} ALL
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              $<TARGET_OBJECTS:${KSPV_OBJECT}> "${KSPV_OUTPUT}"
      DEPENDS ${KSPV_OBJECT}
      COMMAND_EXPAND_LISTS
      COMMENT "Writing ${KSPV_OUTPUT}")
    set_property(DIRECTORY APPEND PROPERTY ADDITIONAL_CLEAN_FILES
                 "${KSPV_OUTPUT}")
  endif()
endfunction() # buildv
