set(KERNELS
  boolmachines
)

# build kernels
foreach(KERNEL ${KERNELS})
  buildv(${KERNEL} ${KERNEL}.cc)
endforeach()

set(TESTING  
  boolmachines
)

foreach(KERNEL ${TESTING})
  add_test(NAME ${KERNEL}_run
           COMMAND ${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}
                   -img=randboxes -imw=512 -imh=512 -randmachine -nooutput -quiet)
endforeach()
