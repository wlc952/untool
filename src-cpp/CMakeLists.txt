cmake_minimum_required(VERSION 3.10)
project(untool VERSION 0.2.2)
set(CMAKE_BUILD_TYPE Debug)

# 构建设置
set(CMAKE_BUILD_TYPE Debug)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(LIBSOPHON /opt/sophon/libsophon-current)
include_directories(${LIBSOPHON}/include)
link_directories(${LIBSOPHON}/lib)
include_directories(${PROJECT_SOURCE_DIR}/include)

add_definitions(-DDEBUG)
add_compile_options(-Wall -g)

add_library(untool SHARED src/untool_runtime.cpp src/untool_kernel.cpp)
target_link_libraries(untool bmlib libbmodel.a)
