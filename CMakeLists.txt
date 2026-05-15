cmake_minimum_required(VERSION 3.10.2)
project(prog3_pf_epic1_feature3_v2026_1)

set(CMAKE_CXX_STANDARD 23)
if(UNIX AND NOT APPLE)
    SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread")
endif()

if(MINGW OR CYGWIN)
    add_definitions(-O3)
endif()

include_directories(./include ./src)
file(GLOB_RECURSE source_files CONFIGURE_DEPENDS
        src/*.cpp
        src/*.cc
        src/*.cxx)

add_executable(${PROJECT_NAME}
        main.cpp
        ${source_files})

find_package(Eigen3 QUIET NO_MODULE)

if(TARGET Eigen3::Eigen)
    target_link_libraries(${PROJECT_NAME} PRIVATE Eigen3::Eigen)
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/eigen-3.4.0/Eigen")
    target_include_directories(${PROJECT_NAME} PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/eigen-3.4.0")
else()
    message(WARNING "Eigen3 was not found. Install it system-wide or vendor it in third_party/eigen-3.4.0.")
endif()

if(UNIX AND NOT APPLE)
    find_package(TBB)
    target_link_libraries(${PROJECT_NAME} TBB::tbb)
endif()

add_subdirectory(autograder)

