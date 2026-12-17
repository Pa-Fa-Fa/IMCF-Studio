cmake_minimum_required(VERSION 3.16)
project(imcf_cpp_solver LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP)

add_executable(imcf_cpp_solver imcf_cpp_solver.cpp)
target_include_directories(imcf_cpp_solver PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

if(MSVC)
    target_compile_options(imcf_cpp_solver PRIVATE /O2 /arch:AVX2 /EHsc)
else()
    target_compile_options(imcf_cpp_solver PRIVATE -O3 -mfma -mavx2)
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(imcf_cpp_solver PRIVATE OpenMP::OpenMP_CXX)
endif()
