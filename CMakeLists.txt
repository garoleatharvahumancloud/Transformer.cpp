cmake_minimum_required(VERSION 3.10)
project(scratch_transformer)

set(CMAKE_CXX_STANDARD 17)

find_package(Eigen3 REQUIRED)

include_directories(src)
include_directories(${EIGEN3_INCLUDE_DIR})

add_executable(transformer
    main.cpp
)
