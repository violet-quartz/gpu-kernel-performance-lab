
from pathlib import Path
from statistics import median

import torch
import triton
import triton.testing
from torch.utils.cpp_extension import load

from kernels.triton.rmsnorm import rmsnorm_triton_into


ROOT = Path(__file__).resolve().parents[3]
CUDA_DIR = ROOT / "kernels" / "cuda"

SHAPES = [
    (1, 4096),
    (128, 4096),
    (4096, 4096),
]

EPS = 1e-6
NUM_RUNS = 3


def load_cuda_modules():
    shared = load(
        name="rmsnorm_cuda",
        sources=[str(CUDA_DIR / "rmsnorm.cu")],
    )
    warp = load(
        name="rmsnorm_warp_reduce_cuda",
        sources=[str(CUDA_DIR / "rmsnorm_warp_reduce.cu")],
    )
    return shared, warp


def benchmark(fn):
    # 预热，不计入测试
    for _ in range(10):
        fn()

    torch.cuda.synchronize()

    times = [
        triton.testing.do_bench_cudagraph(fn, rep=100)
        for _ in range(NUM_RUNS)
    ]
    return median(times) * 1000  # ms -> us


def main():
    shared, warp = load_cuda_modules()

    print("GPU:", torch.cuda.get_device_name())
    print("PyTorch:", torch.__version__)
    print("Triton:", triton.__version__)
    print()

    for M, N in SHAPES:
        x = torch.randn(
            M, N, device="cuda", dtype=torch.float16
        )
        weight = torch.randn(
            N, device="cuda", dtype=torch.float16
        )

        outputs = {
            "cuda_shared": torch.empty_like(x),
            "cuda_warp": torch.empty_like(x),
            "triton": torch.empty_like(x),
        }

        implementations = {
            "cuda_shared": lambda: shared.forward_into(
                x, weight, outputs["cuda_shared"], EPS
            ),
            "cuda_warp": lambda: warp.forward_into(
                x, weight, outputs["cuda_warp"], EPS
            ),
            "triton": lambda: rmsnorm_triton_into(
                x, weight, outputs["triton"],
                eps=EPS,
                num_warps=4,
                validate=False,
            ),
        }

        # Benchmark 前先确认结果正确
        xf = x.float()
        inv = torch.rsqrt(
            xf.square().mean(dim=1, keepdim=True) + EPS
        )
        expected = (xf * inv * weight.float()).half()

        for name, fn in implementations.items():
            fn()
            torch.testing.assert_close(
                outputs[name],
                expected,
                rtol=1e-3,
                atol=1e-4,
            )

        results = {}
        for name, fn in implementations.items():
            results[name] = benchmark(fn)

        print(f"Shape=({M}, {N})")
        for name, latency in results.items():
            print(f"  {name:<14} {latency:.3f} us")

        print(
            "  Warp vs Shared: "
            f"{results['cuda_shared'] / results['cuda_warp']:.3f}x"
        )
        print(
            "  Triton vs CUDA Warp: "
            f"{results['cuda_warp'] / results['triton']:.3f}x"
        )
        print()


if __name__ == "__main__":
    main()
