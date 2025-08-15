set(CMAKE_BUILD_TYPE "Debug")

# use libbmlib libbmcv

if(DEFINED ENV{CMODEL_REGRESSION})
include_directories($ENV{LIBSOPHON_TOP}/bmlib/include)
include_directories($ENV{LIBSOPHON_TOP}/bmlib/src)
endif()

include_directories(include)
include_directories($ENV{TPUKERNEL_TOP}/include/kernel)
include_directories(${CMAKE_BINARY_DIR})
link_directories($ENV{TPUKERNEL_TOP}/lib)
link_directories(${CMAKE_BINARY_DIR})

if(NOT DEFINED ENV{CMODEL_REGRESSION})
  find_package(libsophon REQUIRED)
  include_directories(${LIBSOPHON_INCLUDE_DIRS})
endif()

set(KERNEL_HEADER "${CMAKE_BINARY_DIR}/kernel_module_data.h")
add_custom_command(
    OUTPUT ${KERNEL_HEADER}
    COMMAND echo "const unsigned int kernel_module_data[] = {0}\;" > ${KERNEL_HEADER}
)
# Add chip arch defination
add_definitions(-D__$ENV{FIRMWARE_CHIPID}__)

# Add a custom target that depends on the custom command
add_custom_target(gen_kernel_module_data_target DEPENDS ${KERNEL_HEADER})

aux_source_directory(host APP_SRC_FILES)

foreach(app_src IN LISTS APP_SRC_FILES)
  get_filename_component(app ${app_src} NAME_WE)
  message(STATUS "add executable: " ${app})
  add_executable(${app} ${app_src})
  target_compile_definitions(${app} PRIVATE -DUSING_CMODEL)
  target_link_libraries(${app} PRIVATE common bmlib pthread)
  add_dependencies(${app} gen_kernel_module_data_target)
endforeach()

aux_source_directory(device KERNEL_SRC_FILES)
add_library(firmware SHARED ${KERNEL_SRC_FILES})
target_include_directories(firmware PRIVATE
	include
	$ENV{TPUKERNEL_TOP}/include
	$ENV{TPUKERNEL_TOP}/include/device
)
target_compile_definitions(firmware PRIVATE -DUSING_CMODEL)

target_link_libraries(firmware PRIVATE $ENV{BMLIB_CMODEL_PATH} m)
set_target_properties(firmware PROPERTIES OUTPUT_NAME cmodel)
