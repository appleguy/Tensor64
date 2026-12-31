cmake_minimum_required(VERSION 3.16)
project(t64_detail LANGUAGES CXX)
find_package(SystemCLanguage 3.0 REQUIRED CONFIG)
find_package(nlohmann_json 3.11 REQUIRED CONFIG)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_library(detail_core detail.cpp)
target_compile_features(detail_core PUBLIC cxx_std_17)
target_link_libraries(detail_core PUBLIC SystemC::systemc nlohmann_json::nlohmann_json)
target_compile_options(detail_core PRIVATE -Wall -Wextra)

add_executable(detail_run run.cpp)
target_link_libraries(detail_run PRIVATE detail_core)
add_executable(detail_test test.cpp)
target_link_libraries(detail_test PRIVATE detail_core)

enable_testing()
add_test(NAME expert_packet COMMAND detail_test packet)
add_test(NAME checkpoint COMMAND detail_test checkpoint)
