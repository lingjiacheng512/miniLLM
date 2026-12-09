cmake_minimum_required(VERSION 3.18)
project(MiniLLMRuntime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# LibTorch：路径指向解压目录
set(CMAKE_PREFIX_PATH "D:/libtorch")
find_package(Torch REQUIRED)

enable_testing()

# minillm 核心库：scr/ 下的算子实现，供各 lesson 复用。
# PUBLIC include 让链接它的 target 也能 #include "minillm/xxx.h"。
# 自动发现 scr/ops/*.cpp，新加算子（attention_ops.cpp、multihead_attention.cpp 等）
# 无需手动改这里；CONFIGURE_DEPENDS 让 MSVC/Ninja 在文件增删时自动重跑 cmake。
file(GLOB OPS_SRCS    CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/scr/ops/*.cpp")
file(GLOB MODEL_SRCS  CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/scr/models/*.cpp")
file(GLOB IO_SRCS     CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/scr/io/*.cpp")
file(GLOB RUNTIME_SRCS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/scr/runtime/*.cpp")
add_library(minillm STATIC ${OPS_SRCS} ${MODEL_SRCS} ${IO_SRCS} ${RUNTIME_SRCS})
target_include_directories(minillm PUBLIC include)
target_link_libraries(minillm PUBLIC ${TORCH_LIBRARIES})
if(MSVC)
    set_property(TARGET minillm PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
endif()

# ---- lesson01/02：纯 C++ 矩阵练习，多文件，手动声明 ----
add_executable(lesson01_matrix experiments/main_matrix.cpp experiments/Matrix2D.cpp)
add_executable(lesson02_view experiments/main_view.cpp experiments/MatrixView2D.cpp)

# ---- 自动发现：experiments/lesson*.cpp，每个单文件一个可执行文件。
# 以后加新 lesson，只需在 experiments/ 下新建 lessonNN_xxx.cpp，不用改这里。
set(TORCH_TARGETS "")
file(GLOB lesson_srcs CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/experiments/lesson*.cpp")
foreach(src ${lesson_srcs})
    get_filename_component(lesson_name ${src} NAME_WE)
    add_executable(${lesson_name} ${src})
    target_link_libraries(${lesson_name} minillm)
    list(APPEND TORCH_TARGETS ${lesson_name})
endforeach()

# 全部 lesson 目标（lesson01/02 + 自动发现的）
set(LESSON_TARGETS lesson01_matrix lesson02_view ${TORCH_TARGETS})

# ---- benchmarks：性能基准，自动发现 benchmarks/*.cpp，单文件一个可执行 ----
file(GLOB benchmark_srcs CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/*.cpp")
foreach(src ${benchmark_srcs})
    get_filename_component(bench_name ${src} NAME_WE)
    add_executable(${bench_name} ${src})
    target_link_libraries(${bench_name} minillm)
    list(APPEND TORCH_TARGETS ${bench_name})
    if(MSVC)
        target_compile_options(${bench_name} PRIVATE /utf-8)
        set_property(TARGET ${bench_name} PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
    endif()
endforeach()

# 统一：测试注册 + 编译选项。加 /utf-8 让 MSVC 识别中文注释（C4819）。
foreach(t ${LESSON_TARGETS})
    add_test(NAME ${t} COMMAND ${t})
    if(MSVC)
        target_compile_options(${t} PRIVATE /W4 /UNDEBUG /utf-8)
        set_property(TARGET ${t} PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
    else()
        target_compile_options(${t} PRIVATE -Wall -Wextra -Wpedantic -UNDEBUG)
    endif()
endforeach()

# libtorch 官方包只有 Release CRT (/MD)。Debug 也强制 /MD，避免 CRT 不匹配。
# build 时把 libtorch 的 dll 拷到 exe 旁，运行时不依赖 PATH（仅链接 torch 的目标需要）。
if(MSVC)
    file(GLOB LIBTORCH_DLLS "D:/libtorch/bin/*.dll")
    foreach(t ${TORCH_TARGETS})
        add_custom_command(TARGET ${t} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${LIBTORCH_DLLS}
                    $<TARGET_FILE_DIR:${t}>)
    endforeach()
endif()