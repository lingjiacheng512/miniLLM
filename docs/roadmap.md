# MiniLLM Runtime — 完整教学大纲

我们的项目目标是：使用 C++17 + LibTorch，从零组织并实现一个轻量级 Decoder-only Transformer 推理运行时，最终支持自回归生成、KV Cache、性能分析及 CUDA 优化。

整个课程分为 7 个阶段，遵循：

C++ 基础 → Tensor 计算 → Transformer → 推理 Runtime → 性能优化 → CUDA → 高级推理系统

**当前进度：Phase 2 · Lesson 7：Stable Softmax**

## 一、完整课程路线

| 阶段 | 主题 | 主要内容 | 进度 |
| --- | --- | --- | --- |
| 1 | Tensor 与 C++ Runtime 基础 | 内存、Shape、Stride、LibTorch | 已完成核心代码教学 |
| 2 | Transformer 基础算子 | Linear、RMSNorm、Softmax、Attention、FFN | 当前 |
| 3 | 完整 Transformer 前向传播 | Embedding、Transformer Block、权重加载 | 待学 |
| 4 | 自回归生成与 KV Cache | Prefill、Decode、Sampling、缓存复用 | 待学 |
| 5 | C++ Runtime 性能优化 | 内存管理、Benchmark、Profiling | 待学 |
| 6 | CUDA 与 GPU 优化 | CUDA Kernel、GPU 内存、算子融合 | 待学 |
| 7 | 高级推理引擎（可选） | Batching、调度、vLLM 设计对比 | 待学 |

## 二、每个阶段的具体课程

### Phase 1：Tensor 与 C++ Runtime 基础

已完成核心代码教学。

| 课时 | 内容 | 状态 |
| --- | --- | --- |
| Lesson 1 | `Matrix2D`：连续内存、RAII、索引 | 已完成核心代码教学 |
| Lesson 2 | `MatrixView2D`：Shape、Stride、View | 已完成核心代码教学 |
| Lesson 3 | LibTorch Tensor：Transpose、Contiguous、Storage | 已完成核心代码教学 |

阶段目标：理解 Tensor 如何映射到内存，以及 C++ 如何管理 Tensor 资源。

### Phase 2：Transformer 基础算子

当前阶段。

| 课时 | 内容 | 状态 |
| --- | --- | --- |
| Lesson 4 | Linear Forward：矩阵乘法与 Broadcasting | 已完成核心代码教学 |
| Lesson 5 | Linear Class：参数所有权、RAII | 已完成核心代码教学 |
| Lesson 6 | RMSNorm：数学公式、归一化与广播 | 已完成核心代码教学 |
| Lesson 7 | Stable Softmax：数值稳定性 | 进行中 |
| Lesson 8 | Q/K/V Projection：多组线性投影 | 待学 |
| Lesson 9 | Scaled Dot-Product Attention | 待学 |
| Lesson 10 | Causal Mask 与 Multi-Head Attention | 待学 |
| Lesson 11 | FFN、激活函数与 Residual Connection | 待学 |

这一阶段非常重要。

结束时，我们应该拥有可以独立验证的：

```text
Linear
RMSNorm
Softmax
MultiHeadAttention
FeedForward
```

并且每个模块都能够与 PyTorch Reference 进行数值对比。

### Phase 3：完整 Transformer 前向传播

| 课时（暂定） | 内容 |
| --- | --- |
| Lesson 12 | Token Embedding、Position 与 RoPE 基础 |
| Lesson 13 | Transformer Block 组装 |
| Lesson 14 | 多层 Decoder-only Transformer |
| Lesson 15 | Python 权重导出与 C++ 加载 |
| Lesson 16 | 完整模型前向数值验证 |

目标架构：

```text
Token IDs
    ↓
Token Embedding
    ↓
Transformer Block × N
    RMSNorm → Self-Attention → Residual
    RMSNorm → FFN → Residual
    ↓
Final RMSNorm
    ↓
LM Head → Logits
```

这一阶段完成后，C++ 就能够加载小型 Transformer 的权重并执行完整前向计算，但尚未实现高效的逐 Token 生成。

### Phase 4：自回归生成与 KV Cache

| 课时（暂定） | 内容 |
| --- | --- |
| Lesson 17 | 自回归生成循环、Greedy Sampling |
| Lesson 18 | Prefill 与 Decode 的区别 |
| Lesson 19 | KV Cache 的结构与内存管理 |
| Lesson 20 | 带 KV Cache 的 Attention |
| Lesson 21 | Temperature / Top-k Sampling 与性能对比 |

这个阶段是 MiniLLM 从一个模型计算程序转变为真正的推理 Runtime 的关键。

需要亲自实现两种推理方式：

**方案 A：不使用 KV Cache**

每生成一个新 Token，重新计算整个历史序列。

**方案 B：使用 KV Cache**

保存历史 Key / Value，新 Token 只计算新增部分。

比较不同序列长度下的 Decode Latency、Tokens/s 和 KV Cache 内存占用。

### Phase 5：C++ Runtime 性能优化

| 课时（暂定） | 内容 |
| --- | --- |
| Lesson 22 | Benchmark 方法、Warmup、Latency、Throughput |
| Lesson 23 | Tensor 内存分配、复制和 Buffer 复用 |
| Lesson 24 | CPU 多线程与算子性能分析 |
| Lesson 25 | 优化前后对比实验 |

目标是通过可复现的测量，证明至少一种优化确实带来了性能改善。

### Phase 6：CUDA 与 GPU 优化

| 课时（暂定） | 内容 |
| --- | --- |
| Lesson 26 | CUDA 编程模型：Thread、Block、Grid |
| Lesson 27 | GPU Memory、CUDA Stream 和同步 |
| Lesson 28 | 自己实现 RMSNorm 或 Softmax CUDA Kernel |
| Lesson 29 | 与 LibTorch Benchmark 对比 |

先实现一个简单 CUDA Kernel，再考虑算子融合和其他 GPU 优化，不会一开始就实现 FlashAttention。

### Phase 7：高级推理引擎（可选）

这一阶段根据你完成前六阶段的情况调整，重点包括 Static Batching、Continuous Batching、KV Cache 分页管理、请求调度，以及与 llama.cpp、vLLM 的设计对比。

## 三、目前我们实际完成到哪里？

**当前课程进度：Lesson 7 / 29（暂定）**

已完成前六节核心代码的静态审查。部分运行测试和参数所有权测试尚未收到最终验证结果；Lesson 7 已讲授，等待你的 Softmax 实现。

目前你已经接触了 Tensor 内存布局、C++ 对象封装、LibTorch 基础运算和 RMSNorm。

接下来最重要的不是加快课时，而是把 Phase 2 的算子真正打通。特别是 Attention，我们会花更多时间讲解数学公式、Tensor Shape 变化以及实际内存访问，不会只写一条 `torch::matmul()` 就结束。

## 四、后续的教学规则

保持我们之前约定的方式：

原理 → 公式与 Shape → C++ 接口设计 → TODO → 你实现 → Code Review → 单元测试 → 性能分析（适用时）

你不需要提前学习后面所有内容。每次完成当前任务之后，我们再继续推进。

我建议保持这份七阶段大纲作为 MiniLLM Runtime 的主路线。后续可以调整具体课时数量，但不会偏离核心目标：最终能够自己讲清楚并实现一个 Token 在 Transformer 中的完整推理过程，包括 Attention、KV Cache、内存管理和性能瓶颈。
