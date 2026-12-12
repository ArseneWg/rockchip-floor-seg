cmake_minimum_required(VERSION 3.16)
project(rockchip_floor_seg_edge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_library(floor_seg_postprocess STATIC
    src/postprocess.cpp
)
target_include_directories(floor_seg_postprocess PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(floor_seg_postprocess PUBLIC Threads::Threads)
target_compile_options(floor_seg_postprocess PRIVATE -Wall -Wextra)

enable_testing()

add_executable(test_postprocess tests/test_postprocess.cpp)
target_link_libraries(test_postprocess PRIVATE floor_seg_postprocess)
target_compile_options(test_postprocess PRIVATE -Wall -Wextra)
add_test(NAME floor_seg_postprocess_tests COMMAND test_postprocess)

if(UNIX AND NOT APPLE)
    add_executable(test_hud_recorder tests/test_hud_recorder.cpp)
    target_include_directories(test_hud_recorder PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_hud_recorder PRIVATE Threads::Threads)
    target_compile_options(test_hud_recorder PRIVATE -Wall -Wextra)
    add_test(NAME floor_seg_hud_recorder_tests COMMAND test_hud_recorder)
endif()

option(BUILD_RKNN_DEMO "Build standalone RV1126B librknnrt inference demo (requires RKNN SDK headers/libs)" OFF)
if(BUILD_RKNN_DEMO)
    add_executable(rknn_floor_seg_demo examples/rknn_floor_seg_demo.cpp)
    target_link_libraries(rknn_floor_seg_demo PRIVATE floor_seg_postprocess rknnrt)
endif()
