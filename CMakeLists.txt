cmake_minimum_required(VERSION 3.16)

project(ocl_examples LANGUAGES C CXX)

find_package(OpenCL REQUIRED)

add_executable(cl_platform cl_platform.c)
target_compile_definitions(cl_platform PRIVATE CL_TARGET_OPENCL_VERSION=120)
target_link_libraries(cl_platform PRIVATE OpenCL::OpenCL)

add_executable(cl_justbuf_c cl_justbuf.c)
target_link_libraries(cl_justbuf_c PRIVATE OpenCL::OpenCL)

add_executable(cl_justbuf_cpp cl_justbuf.cc)
target_compile_features(cl_justbuf_cpp PRIVATE cxx_std_20)
target_link_libraries(cl_justbuf_cpp PRIVATE OpenCL::OpenCL)

add_executable(cl_vectoradd cl_vectoradd.cc)
target_compile_features(cl_vectoradd PRIVATE cxx_std_20)
target_link_libraries(cl_vectoradd PRIVATE OpenCL::OpenCL)
