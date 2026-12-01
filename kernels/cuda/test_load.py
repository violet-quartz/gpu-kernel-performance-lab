from pathlib import Path

import torch
from torch.utils.cpp_extension import load


def main():
    source_dir = Path(__file__).resolve().parent
    modules = (
        load(name="rmsnorm_cuda", sources=[str(source_dir / "rmsnorm.cu")]),
        load(
            name="rmsnorm_warp_reduce_cuda",
            sources=[str(source_dir / "rmsnorm_warp_reduce.cu")],
        ),
    )

    eps = 1e-6
    for rows, cols in ((4096, 4096), (3, 137), (3, 17), (0, 17)):
        x = torch.randn(rows, cols, device="cuda", dtype=torch.float16)
        weight = torch.randn(cols, device="cuda", dtype=torch.float16)
        out = torch.empty_like(x)
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.square().mean(dim=1, keepdim=True) + eps)
        expected = (x_fp32 * inv_rms * weight.float()).half()

        for module in modules:
            actual = module.forward(x, weight, eps)
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)
            print(f"{module.__name__}: {tuple(x.shape)} passed")
    



if __name__ == "__main__":
    main()
