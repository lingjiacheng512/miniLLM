# 学习进度与整理记录

整理日期：2026-10-29。

## 对话依据

已阅读《实现C++推理引擎》（对话 ID：6ae2aa18-ba00-83e9-aa97-a6ebaf109627）
以及最初的 MiniLLM Runtime 项目规划
（对话 ID：01a1824b-d39d-70f2-ba4a-486868897fe5）。

最新课程进入 Phase 1 / Lesson 3：真正使用 LibTorch Tensor。
本地已有前两节实现，尚无第三节源文件。课程发布不代表本地实验已经完成。

## 当前状态

| 课程 | 本地状态 |
| --- | --- |
| Lesson 1：Matrix2D、连续存储、RAII | 已有实现，本次补回基础验收入口 |
| Lesson 2：Shape、Stride、转置 View | 已有实现与共享存储断言 |
| Lesson 3：LibTorch Tensor、contiguous() | 待准备环境并自行实现 |

基础断言通过只能说明已覆盖的行为符合预期，不能代表全部边界条件已验收。

## 待复习问题（本次保留原实现）

- Matrix2D 的零尺寸构造当前抛出 runtime_error，课程要求 invalid_argument。
- Matrix2D 的 const at() 越界当前抛出 runtime_error，应与可修改版本的 out_of_range 一致。
- Matrix2D 中 return 后保留了不可达的 TODO 异常代码，可在下次 Review 时清理。
- MatrixView2D 引用外部 vector；使用期间必须保证 vector 存活。
- MatrixView2D 暂未校验 shape/stride 与 storage 容量是否匹配；当前验收只使用合法布局。
- 极大尺寸乘法与偏移溢出防护留到后续内存安全章节。

## 后续路线

1. Phase 1：完成 LibTorch 基础 API 与 Tensor 内存语义实验。
2. Phase 2：Linear、RMSNorm、Softmax、Attention、FFN，逐个对照 Python 数值。
3. Phase 3：组合完整 Decoder-only Transformer 前向传播与权重加载。
4. Phase 4：Prefill、Decode、生成循环与 KV Cache。
5. Phase 5：通过可复现实验优化内存分配、复制和 CPU 执行。
6. Phase 6：选定算子的 CUDA 实现与性能比较。
7. Phase 7（可选）：批处理、调度与更高级缓存管理。

正式运行时模块、Python 对照与 Benchmark 随课程需要再建立。

## 文件迁移

- 根目录 Matrix2D.h/.cpp → experiments/lesson01_matrix/。
- 根目录 MatrixView2D.h/.cpp 与 main.cpp → experiments/lesson02_view/。
- 原 main.exe → build/legacy/main.exe，保留作历史产物，不作为当前验证依据。
- 新增 CMake、PowerShell 构建脚本、第一节基础验收入口及文档。
- VS Code 调试路径改用工作区相对配置，统一为 C++17。
