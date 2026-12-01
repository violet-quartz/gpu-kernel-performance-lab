# Experiment 001 — CUDA Warp Shuffle Reduction vs CUDA Shared Memory Reduction vs Triton Kernel

## 1. 目标

使用 `triton.testing.do_bench()` 比较用三种方式（Pytorch Eager vs Pytorch 官方 vs Triton）实现的 RMSNorm 的延迟。

## 2. 环境

- GPU: NVIDIA RTX 6000 Ada Generation
- Shape: (1, 4096), (128, 4096), (4096, 4096)
- dtype: FP16
- Software versions: PyTorch: 2.13.0+cu130, PyTorch CUDA: 13.0, Triton: 3.7.1
- Code commit: 76c5a3f781ff1308764cf25300d51d744183cb07

## 3. 实验结果

```shell
export TORCH_CUDA_ARCH_LIST="8.9"
export MAX_JOBS=2

PYTHONPATH=. .venv/bin/python \
    experiments/rmsnorm/008_cuda_vs_triton/benchmark.py
```

| Shape | CUDA Shared | CUDA Warp | Triton | Triton 相对 CUDA Warp 加速比 |
|---|---:|---:|---:|---:|
| [1, 4096] | 8.960 us | 8.853 us | 1.128 us | 7.848x |
| [128, 4096] | 9.411 us | 9.307 us | 1.607 us | 5.791x |
| [4096, 4096] | 39.140 us | 38.716 us | 15.271 us | 2.535x |

可以看到：
1. Warp Shuffle 优化只有约 1%。说明仅仅替换 Reduction 实现，没有解决 CUDA Kernel 当前最主要的性能问题。
2. CUDA Kernel 在小 shape [1, 4096] 的延迟接近 9 us，远大于 Triton，这个差异值得关注。

## 4. Next Actions

对 CUDA Kernel 做一次 NCU Profiling。