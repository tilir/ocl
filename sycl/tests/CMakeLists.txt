cmake_minimum_required(VERSION 3.15)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(sycl_host_tests LANGUAGES CXX)
  enable_testing()
endif()

find_package(GTest CONFIG REQUIRED)

add_executable(host_reference_tests host_reference_tests.cc)
target_compile_features(host_reference_tests PRIVATE cxx_std_20)
target_include_directories(host_reference_tests PRIVATE ../framework)
target_link_libraries(host_reference_tests PRIVATE GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(host_reference_tests)
