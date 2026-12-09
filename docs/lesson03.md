# Phase 1 / Lesson 3：LibTorch Tensor

来源：《实现C++推理引擎》的最新课程。此文件记录待完成任务，不提前提供核心实现。

## 环境准备

课程采用 Windows + CPU + Release LibTorch + MSVC 的方案。
当前前两节使用 MinGW，继续运行它们无需 LibTorch。
本次仅检查了 C:/libtorch 的常见配置文件位置，未找到该文件；
这不代表其他位置没有安装 LibTorch。

准备好匹配的 LibTorch 和工具链后，再为本节添加独立 CMake 目标；
届时以实际安装位置配置 CMAKE_PREFIX_PATH。

## 编程任务

后续创建 experiments/lesson03_tensor.cpp：

1. 创建数值为 1 到 6、shape 为 [2,3] 的 Float32 CPU Tensor。
2. 打印其 shape 与 stride。
3. 创建转置视图 y。
4. 创建 y 的连续版本 z。
5. 打印 x、y、z 的 shape、stride 和 is_contiguous()。
6. 先创建 z，再修改 y[0][1]，验证 x[1][0] 同步变化而 z[0][1] 保持原值。

预期元数据：

| Tensor | Shape | Stride | 连续 |
| --- | --- | --- | --- |
| x | [2,3] | [3,1] | 是 |
| y | [3,2] | [1,3] | 否 |
| z | [3,2] | [2,1] | 是 |

验收：成功编译运行，并提交代码与输出，检查共享存储、生命周期和复制语义。
下一节再进入矩阵乘法与 Linear。
