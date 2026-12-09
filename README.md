# MiniLLM Runtime

C++17 / LibTorch Transformer 推理运行时学习项目。当前处于 Phase 1：Tensor 与 C++ Runtime 基础。

## 当前目录

```text
MiniLLM/
├── CMakeLists.txt                 # 两个独立实验及 CTest 入口
├── experiments/
│   ├── lesson01_matrix/           # 连续内存与 Matrix2D
│   │   ├── Matrix2D.h
│   │   ├── Matrix2D.cpp
│   │   └── main.cpp               # 补回第一节基础验收程序
│   └── lesson02_view/             # Shape、Stride 和转置视图
│       ├── MatrixView2D.h
│       ├── MatrixView2D.cpp
│       └── main.cpp               # 原根目录 main.cpp
├── scripts/build.ps1              # 使用本机 MinGW 构建并运行验收
├── docs/progress.md               # 进度、复习项与后续路线
├── docs/lesson03.md               # 下一节任务清单
├── .vscode/                      # C++17、构建及 Lesson 2 调试配置
└── build/                        # 构建产物，不纳入版本控制
    └── legacy/main.exe           # 原有可执行文件归档
```

两个实验分别有自己的 main()，不要把所有实验源文件链接成一个程序。

## 现在如何运行

在项目根目录的 PowerShell 中执行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File ./scripts/build.ps1
```

只运行某节：

```powershell
./scripts/build.ps1 -Lesson lesson02_view
```

默认使用 PATH 中的 g++。需要时可传入
`-Compiler C:/mingw64/bin/g++.exe`。输出位于 `build/debug/`。
构建启用断言，并在程序退出码异常时停止。

VS Code：Ctrl+Shift+B 构建并验证两节；F5 调试第二节。
现有 C/C++ Runner 插件设置保留，整理后的统一入口是上述构建任务。

## CMake 构建（可选）

本次检查未在 PATH 中找到 CMake；安装并配置后，可以使用：

```powershell
cmake -S . -B build/cmake -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Debug
cmake --build build/cmake
ctest --test-dir build/cmake --output-on-failure
```

当前实验只依赖标准 C++。第三节再接入 LibTorch，并使用单独的构建目录与对应工具链；不要复用 MinGW 的构建缓存。

## 学习方式

核心代码由学习者实现，每次完成一节后做 Review 和验收。
现有 Matrix2D / MatrixView2D 实现保持原样；本次只整理路径、构建入口和文档。
下一步见 [第三节任务](docs/lesson03.md)，整体进度见 [学习记录](docs/progress.md)。
