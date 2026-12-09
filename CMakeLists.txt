cmake_minimum_required(VERSION 3.22)
cmake_policy(SET CMP0128 NEW)

project(a006889 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED COMPONENTS CXX)
find_library(GMP_LIBRARY NAMES gmp libgmp.so.10 REQUIRED)

add_executable(twozeros src/twozeros.cpp)
target_link_libraries(twozeros PRIVATE OpenMP::OpenMP_CXX ${GMP_LIBRARY})

add_executable(twozeros_direct src/twozeros_direct.cpp)
target_link_libraries(twozeros_direct PRIVATE OpenMP::OpenMP_CXX ${GMP_LIBRARY})

add_executable(decimal_digits_test src/decimal_digits_test.cpp)
target_compile_options(decimal_digits_test PRIVATE -fext-numeric-literals)

option(ENABLE_CUDA "Build the GPU scanners" OFF)
if(ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA20_STANDARD_COMPILE_OPTION "-std=c++20")
    set(CMAKE_CUDA20_EXTENSION_COMPILE_OPTION "-std=gnu++20")
    function(configure_scanner target)
        set_target_properties(${target} PROPERTIES
            CUDA_STANDARD 20
            CUDA_STANDARD_REQUIRED ON
            CUDA_EXTENSIONS OFF
            CUDA_ARCHITECTURES 90
        )
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O3>
            $<$<COMPILE_LANGUAGE:CUDA>:-maxrregcount=32>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fext-numeric-literals>
        )
        target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX ${GMP_LIBRARY})
    endfunction()

    add_executable(twozeros_gpu src/gpu/twozeros_short_exact_third_earlycarry.cu)
    configure_scanner(twozeros_gpu)

    add_executable(twozeros_a18 src/gpu/twozeros_a18_earlycarry.cu)
    configure_scanner(twozeros_a18)
endif()
