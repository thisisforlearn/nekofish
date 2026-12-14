# Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
cmake_minimum_required(VERSION 3.20)
project(nekofish CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(NEKOFISH_SANITIZERS "Build with ASan+UBSan" OFF)
option(NEKOFISH_NATIVE "Build with -march=native (local i5-1335U: AVX2, no AVX-512)" OFF)
option(NEKOFISH_AVX2 "Compile core with -mavx2 on x86_64 (AVX2 NNUE kernels; target i5-1335U has AVX2)" ON)

add_library(nekofish_core
  src/board.cpp
  src/movegen.cpp
  src/nnue.cpp
  src/eval.cpp
  src/search.cpp
  src/uci.cpp
)
find_package(Threads REQUIRED)
target_include_directories(nekofish_core PUBLIC include)
target_link_libraries(nekofish_core PUBLIC Threads::Threads)
target_compile_options(nekofish_core PRIVATE -O3 -Wall -Wextra -Wpedantic)
if(NEKOFISH_SANITIZERS)
  target_compile_options(nekofish_core PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(nekofish_core PUBLIC -fsanitize=address,undefined)
endif()
if(NEKOFISH_NATIVE)
  target_compile_options(nekofish_core PRIVATE -march=native)
elseif(NEKOFISH_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(nekofish_core PRIVATE -mavx2)
endif()

add_executable(nekofish_engine src/main.cpp)
target_link_libraries(nekofish_engine PRIVATE nekofish_core)

enable_testing()
add_executable(nekofish_tests_board tests/test_board.cpp)
target_link_libraries(nekofish_tests_board PRIVATE nekofish_core)
add_test(NAME board COMMAND nekofish_tests_board)

add_executable(nekofish_tests_nnue tests/test_nnue.cpp)
target_link_libraries(nekofish_tests_nnue PRIVATE nekofish_core)
add_test(NAME nnue_search COMMAND nekofish_tests_nnue)

# Ultra-optimized multi-core Stockfish data labeller (local CPU labelling).
add_executable(nekofish_label
  src/label_main.cpp
  src/stockfish_client.cpp
  src/pgn_reader.cpp
  src/label_cache.cpp
  src/game_scheduler.cpp
)
target_link_libraries(nekofish_label PRIVATE nekofish_core)

add_executable(nekofish_tests_labeller
  tests/test_labeller.cpp
  src/stockfish_client.cpp
  src/pgn_reader.cpp
)
target_link_libraries(nekofish_tests_labeller PRIVATE nekofish_core)
add_test(NAME labeller COMMAND nekofish_tests_labeller)

add_executable(nekofish_tests_label_cache tests/test_label_cache.cpp src/label_cache.cpp)
target_include_directories(nekofish_tests_label_cache PRIVATE include)
target_compile_options(nekofish_tests_label_cache PRIVATE -O2 -Wall -Wextra)
add_test(NAME label_cache COMMAND nekofish_tests_label_cache)

add_executable(nekofish_tests_game_scheduler tests/test_game_scheduler.cpp src/game_scheduler.cpp)
target_include_directories(nekofish_tests_game_scheduler PRIVATE include)
target_compile_options(nekofish_tests_game_scheduler PRIVATE -O2 -Wall -Wextra)
add_test(NAME game_scheduler COMMAND nekofish_tests_game_scheduler)
