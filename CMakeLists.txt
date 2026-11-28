cmake_minimum_required(VERSION 3.20)
project(aer_metal LANGUAGES C CXX OBJCXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 17)

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module
             OPTIONAL_COMPONENTS ${SKBUILD_SABI_COMPONENT})
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

# Embed the Metal kernel source as a C++ raw string (compiled at runtime by
# newLibraryWithSource: because the offline Metal toolchain is not installed).
set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/aer_metal/kernels.metal)
set(KERNEL_HDR ${CMAKE_CURRENT_BINARY_DIR}/generated/kernels_src.h)
add_custom_command(
  OUTPUT ${KERNEL_HDR}
  COMMAND ${CMAKE_COMMAND} -DIN=${KERNEL_SRC} -DOUT=${KERNEL_HDR}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed.cmake
  DEPENDS ${KERNEL_SRC} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed.cmake)

nanobind_add_module(_core NB_STATIC STABLE_ABI
  src/aer_metal/binding.mm
  src/aer_metal/metal_state.mm
  ${KERNEL_HDR})
target_include_directories(_core PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated src/aer_metal)
target_compile_options(_core PRIVATE -fobjc-arc -O2)
target_link_libraries(_core PRIVATE "-framework Metal" "-framework Foundation")
install(TARGETS _core LIBRARY DESTINATION aer_metal)
