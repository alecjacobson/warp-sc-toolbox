cmake_minimum_required(VERSION 3.18)
project(rectangle_reference LANGUAGES CXX)

set(SC_CPP "" CACHE PATH "Path to the cpp directory of sc-toolbox-cpp")
find_path(EIGEN_INCLUDE_DIR Eigen/Core PATH_SUFFIXES eigen3 REQUIRED)

add_library(runner SHARED runner.cpp)
target_compile_features(runner PRIVATE cxx_std_17)
if(MSVC)
    target_compile_definitions(runner PRIVATE _USE_MATH_DEFINES)
endif()
target_include_directories(runner PRIVATE "${SC_CPP}/include" "${EIGEN_INCLUDE_DIR}")
set_target_properties(runner PROPERTIES PREFIX "" WINDOWS_EXPORT_ALL_SYMBOLS ON)

# Compile only the upstream translation units used by rinvmap and rmap.
foreach(unit IN ITEMS rinvmap rmap rderiv r2strip findz0 ode45 rcorners
        rectmap_internal scinvopt ellipjc ellipkkp stmap stderiv stquad stquadh)
    target_sources(runner PRIVATE "${SC_CPP}/src/${unit}.cpp")
endforeach()
