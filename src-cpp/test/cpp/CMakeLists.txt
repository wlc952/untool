cmake_minimum_required(VERSION 3.10)
project(test VERSION 3.1.0)
set(CMAKE_BUILD_TYPE Debug)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address -fno-omit-frame-pointer -g")
#set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=address -static-libasan")

# 平台类型选项：PCIE 或 SOC
set(PLATFORM_TYPE "soc" CACHE STRING "Platform type: pcie or soc")
message(STATUS "Compiling for platform: ${PLATFORM_TYPE}")

set(MINITOOL ${PROJECT_SOURCE_DIR}/../../)
include_directories(${MINITOOL}/include)
include_directories(${MINITOOL})
link_directories(${MINITOOL}/lib)

set(LIBSOPHON /opt/sophon/libsophon-current)
include_directories(${LIBSOPHON}/include)
link_directories(${LIBSOPHON}/lib)

# 调试选项和警告
add_definitions(-DDEBUG)
add_compile_options(-Wall -g)


add_executable(test test.cpp)

target_link_libraries(test bmlib libbmodel.a pthread dl)
