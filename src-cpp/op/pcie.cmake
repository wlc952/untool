# Set the C compiler, The path needs to be modified
set(CMAKE_C_COMPILER $ENV{CROSS_TOOLCHAINS}/gcc-arm-10.3-2021.07-x86_64-aarch64-none-linux-gnu/bin/aarch64-none-linux-gnu-gcc)
# Set the source files for the shared library
file(GLOB_RECURSE DEVICE_SRCS
    ${PROJECT_SOURCE_DIR}/device/*.c
)
# Set the include directories for the shared library
include_directories($ENV{TPUKERNEL_TOP}/include/device)
include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${CMAKE_BINARY_DIR})

# Add chip arch defination
add_definitions(-D__$ENV{FIRMWARE_CHIPID}__)

# Set the library directories for the shared library
link_directories($ENV{TPUKERNEL_TOP}/lib/)

# Set the output file for the shared library
set(SHARED_LIBRARY_OUTPUT_FILE libbm1684x_kernel_module)

# Create the shared library
add_library(${SHARED_LIBRARY_OUTPUT_FILE} SHARED ${DEVICE_SRCS})

# Link the libraries for the shared library
target_link_libraries(${SHARED_LIBRARY_OUTPUT_FILE} -Wl,--whole-archive libbm1684x.a -Wl,--no-whole-archive m)

if ("${CMAKE_BUILD_TYPE}" STREQUAL "Debug")
  MESSAGE (STATUS "Current is Debug mode")
  SET (FW_DEBUG_FLAGS "-DUSING_FW_DEBUG")
ENDIF ()
# Set the output file properties for the shared library
set_target_properties(${SHARED_LIBRARY_OUTPUT_FILE} PROPERTIES PREFIX "" SUFFIX ".so" COMPILE_FLAGS "-fPIC ${FW_DEBUG_FLAGS}" LINK_FLAGS "-shared")

# Set the path to the input file
set(INPUT_FILE "${CMAKE_BINARY_DIR}/libbm1684x_kernel_module.so")

# Set the path to the output file
set(OUTPUT_FILE "${CMAKE_BINARY_DIR}/kernel_module_data.h")
add_custom_command(
    OUTPUT ${OUTPUT_FILE}
    DEPENDS ${SHARED_LIBRARY_OUTPUT_FILE}
    COMMAND echo "const unsigned int kernel_module_data[] = {" > ${OUTPUT_FILE}
    COMMAND hexdump -v -e '1/4 \"0x%08x,\\n\"' ${INPUT_FILE} >> ${OUTPUT_FILE}
    COMMAND echo "}\;" >> ${OUTPUT_FILE}
)

# Add a custom target that depends on the custom command
add_custom_target(gen_kernel_module_data_target DEPENDS ${OUTPUT_FILE})
# Add a custom target for the shared library
add_custom_target(dynamic_library DEPENDS ${SHARED_LIBRARY_OUTPUT_FILE})

if(NOT (DEFINED ENV{ONLY_BUILD_FIRMWARE}))
  # use libbmlib libbmcv
  include_directories(include)
  include_directories($ENV{TPUKERNEL_TOP}/include/device)

  find_package(libsophon REQUIRED)
  include_directories(${LIBSOPHON_INCLUDE_DIRS})
  aux_source_directory(host APP_SRC_FILES)
  foreach(app_src IN LISTS APP_SRC_FILES)
    get_filename_component(app ${app_src} NAME_WE)
    message(STATUS "add executable: " ${app})
    add_executable(${app} ${app_src})
    add_dependencies(${app} dynamic_library gen_kernel_module_data_target)
    target_link_libraries(${app} PRIVATE ${the_libbmlib.so} ${the_libbmcv.so})
    install(TARGETS ${app} DESTINATION bin)
  endforeach()
endif()

install(FILES ${KERNEL_HEADER} DESTINATION $ENV{TPUKERNEL_TOP}/include/kernel/module)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/include/tpu_api_protocol.h DESTINATION $ENV{TPUKERNEL_TOP}/include/kernel)