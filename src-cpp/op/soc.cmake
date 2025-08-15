###############################################################
# SoC Build Script (aligned style)
#
# 功能概述:
#  1. 构建 device 侧固件共享库: libbm1684x_kernel_module.so (device/*.c)
#  2. 将共享库二进制转为 C 数组 kernel_module_data.h (+ 自动生成 size 常量)
#  3. 构建 host 侧示例 / 工具 (host/*.cpp)
#  4. 安装可执行文件 / kernel_module_data.h / 协议头文件
#
# 生成的 kernel_module_data.h 内容结构:
#   const unsigned int kernel_module_data[] = { ...words... };
#   const unsigned long kernel_module_data_length = sizeof(kernel_module_data);
###############################################################

###############################################################
# 基础设置
###############################################################
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Debug" CACHE STRING "Build type" FORCE)
endif()

if(NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
  message(FATAL_ERROR "请在soc设备上使用soc mode")
endif()

set(FIRMWARE_CHIPID "bm1684x")
add_definitions(-D__${FIRMWARE_CHIPID}__)

###############################################################
# Include / Link 路径
###############################################################
include_directories(${CMAKE_BINARY_DIR})
include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories($ENV{TPUKERNEL_TOP}/include/device)
link_directories($ENV{TPUKERNEL_TOP}/lib)

set(SOC_SDK /opt/sophon/libsophon-current CACHE PATH "SoC SDK root directory")
include_directories(${SOC_SDK}/include)
link_directories(${SOC_SDK}/lib)

###############################################################
# Device 侧源文件 & 库
###############################################################
file(GLOB_RECURSE DEVICE_SRCS ${PROJECT_SOURCE_DIR}/device/*.c)
set(SHARED_LIBRARY_OUTPUT_FILE lib${FIRMWARE_CHIPID}_kernel_module)
add_library(${SHARED_LIBRARY_OUTPUT_FILE} SHARED ${DEVICE_SRCS})

# 链接 & 构建属性
target_link_libraries(${SHARED_LIBRARY_OUTPUT_FILE}
  -Wl,--whole-archive lib${FIRMWARE_CHIPID}.a -Wl,--no-whole-archive m)
set_target_properties(${SHARED_LIBRARY_OUTPUT_FILE} PROPERTIES
  PREFIX ""
  SUFFIX ".so"
  COMPILE_FLAGS "-fPIC"
  LINK_FLAGS "-shared"
)
if (CMAKE_BUILD_TYPE STREQUAL "Debug")
  message(STATUS "SoC firmware build in Debug mode")
  target_compile_definitions(${SHARED_LIBRARY_OUTPUT_FILE} PRIVATE USING_FW_DEBUG)
endif()

add_custom_target(dynamic_library DEPENDS ${SHARED_LIBRARY_OUTPUT_FILE})

###############################################################
# 生成 kernel_module_data.h (把 .so 以 32bit word 形式展开)
###############################################################
set(KERNEL_SO  "${CMAKE_BINARY_DIR}/lib${FIRMWARE_CHIPID}_kernel_module.so")
set(KERNEL_HEADER "${CMAKE_BINARY_DIR}/kernel_module_data.h")
add_custom_command(
  OUTPUT  ${KERNEL_HEADER}
  DEPENDS ${SHARED_LIBRARY_OUTPUT_FILE}
  COMMENT "Generate kernel_module_data.h from firmware shared library"
  COMMAND /bin/sh -c "set -e; so='${KERNEL_SO}'; hdr='${KERNEL_HEADER}'; size=\$(stat -c %s '${KERNEL_SO}'); { \
    echo '// Auto-generated from ${KERNEL_SO}'; \
    echo '#pragma once'; \
    echo '#include <stddef.h>'; \
  echo 'static const unsigned int kernel_module_data[] = {'; \
    hexdump -v -e '1/4 \"0x%08x,\\n\"' '${KERNEL_SO}'; \
    echo '};'; \
  echo 'static const unsigned long kernel_module_data_length = sizeof(kernel_module_data);'; \
  } > '${KERNEL_HEADER}'"
  VERBATIM
)
add_custom_target(gen_kernel_module_data_target ALL DEPENDS ${KERNEL_HEADER})

###############################################################
# Host 侧可执行文件
###############################################################
aux_source_directory(host APP_SRC_FILES)
list(FILTER APP_SRC_FILES EXCLUDE REGEX "tpu_cmp_long_short_instruction_perf")
set(BM_LIBS bmlib bmcv bmjpuapi bmjpulite dl pthread)
foreach(app_src IN LISTS APP_SRC_FILES)
  get_filename_component(app ${app_src} NAME_WE)
  message(STATUS "Add executable: ${app}")
  add_executable(${app} ${app_src})
  add_dependencies(${app} dynamic_library gen_kernel_module_data_target)
  target_link_libraries(${app} PRIVATE ${BM_LIBS})
  set_target_properties(${app} PROPERTIES LINK_FLAGS "-Wl,-rpath-link,${SOC_SDK}/lib")
  install(TARGETS ${app} DESTINATION bin)
endforeach()

###############################################################
# 安装规则
###############################################################
install(FILES ${KERNEL_HEADER} DESTINATION $ENV{TPUKERNEL_TOP}/include/kernel/module)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/include/tpu_api_protocol.h DESTINATION $ENV{TPUKERNEL_TOP}/include/kernel)

###############################################################
# End of soc.cmake
###############################################################
