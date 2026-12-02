# gpu-kernel-performance-lab

这是一个聚焦于 GPU 性能工程 的实践项目，涵盖 CUDA 和 Triton 算子开发、性能基准测试（Benchmark）、性能分析（Profiling）与优化。

项目通过可复现的实验，研究 GPU 执行机制、内存访问模式、线程映射、Warp 级归约以及性能瓶颈的定位与分析。

项目从 RMSNorm 算子入手，对比 CUDA 与 Triton 的不同实现，利用 NVIDIA Nsight 工具分析性能差异，并基于实际测量结果探索和验证优化策略。

长期目标是将算子级性能优化与真实的 LLM 推理负载相结合，进一步开展端到端推理性能分析与优化。

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| [`references/`](references/) | PyTorch 参考实现，用于数值对照 |
| [`kernels/triton/`](kernels/triton/) | 每个 CTA 处理单行或多行的 Triton 实现 |
| [`kernels/cuda/`](kernels/cuda/) | CUDA 实现、warp reduction 版本及加载脚本 |
| [`tests/`](tests/) | 参考实现和 Triton 实现的正确性测试 |
| [`benchmarks/`](benchmarks/) | RMSNorm 延迟基准脚本 |
| [`profiles/`](profiles/) | Triton 内核的性能采样入口 |
| [`docs/`](docs/) | RMSNorm 接口与输入约束、实验环境和依赖安装说明 |
| [`experiments/rmsnorm/`](experiments/rmsnorm/) | 各轮实验的配置、命令和结果 |

## 快速开始

在仓库根目录运行下面的命令。GPU 测试和基准需要 NVIDIA GPU，以及与 CUDA 环境匹配的 PyTorch 和 Triton。已记录的实验环境包括 RTX 4090 和 RTX 6000 Ada，版本及环境检查命令见 [运行环境](docs/environment.md)。

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests
python -m benchmarks.bench_rmsnorm --output benchmark_results.csv
```


## RMSNorm 实验

| 实验 | 内容 |
| --- | --- |
| [001 基线对比](experiments/rmsnorm/001_baseline/notes.md) | 比较 PyTorch Eager、PyTorch 内置 RMSNorm 和 Triton |
| [002 CUDA Graph 计时](experiments/rmsnorm/002_cudagraph/notes.md) | 对比两种计时方式，分析 CPU 提交、缓存复用和输出分配的影响 |
| [003 Nsight Compute 基线](experiments/rmsnorm/003_ncu_baseline/notes.md) | 采集基线内核的性能指标并分析瓶颈 |
| [004 内核启动间隔](experiments/rmsnorm/004_nsys_launch_gap/notes.md) | 用 Nsight Systems 对比普通启动和 CUDA Graph replay 的时间线 |
| [005 Warp 数量](experiments/rmsnorm/005_num_warps/notes.md) | 测量不同 `num_warps` 对内核性能的影响 |
| [006 每个 CTA 处理多行](experiments/rmsnorm/006_CTA_multi_row/notes.md) | 基准测试与 Nsight Compute 指标对比 |
| [007 Triton 布局与生成代码](experiments/rmsnorm/007_ttgir/notes.md) | 检查多行内核编译后的 TTGIR 与数据布局 |
