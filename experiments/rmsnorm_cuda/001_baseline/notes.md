# Experiment 001 — 

## 1. 目标

使用 `triton.testing.do_bench()` 比较用三种方式（Pytorch Eager vs Pytorch 官方 vs Triton）实现的 RMSNorm 的延迟。

## 2. 环境

- GPU: NVIDIA RTX 6000 Ada Generation
- Shape: (1, 4096), (128, 4096), (1024, 4096), (128, 8192)
- dtype: FP16、BF16（CSV 中记为 `bfp16`）
- Software versions: PyTorch: 2.13.0+cu130, PyTorch CUDA: 13.0, Triton: 3.7.1
- Code commit: f40c2b0bb99194b53b533cbf79102db1132a25ba

## 3. 实验结果

正确性校验：通过

```
PYTHONPATH=. .venv/bin/python kernels/cuda/test_load.py
rmsnorm_cuda: (4096, 4096) passed
rmsnorm_warp_reduce_cuda: (4096, 4096) passed
rmsnorm_cuda: (3, 137) passed
rmsnorm_warp_reduce_cuda: (3, 137) passed
rmsnorm_cuda: (3, 17) passed
rmsnorm_warp_reduce_cuda: (3, 17) passed
rmsnorm_cuda: (0, 17) passed
rmsnorm_warp_reduce_cuda: (0, 17) passed
```