from pathlib import Path

import pytest
import torch
from torch.utils.cpp_extension import load


@pytest.fixture(scope="module")
def rmsnorm_warp_reduce_cuda_module():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required to build and test the RMSNorm extension")

    source = (
        Path(__file__).resolve().parents[1]
        / "kernels"
        / "cuda"
        / "rmsnorm_warp_reduce.cu"
    )
    return load(
        name="rmsnorm_warp_reduce_cuda",
        sources=[str(source)],
    )


@pytest.mark.parametrize("rows, cols", [(4096, 4096), (3, 137), (3, 17), (0, 17)])
def test_rmsnorm_warp_reduce_cuda_forward_and_forward_into(
    rmsnorm_warp_reduce_cuda_module, rows, cols
):
    eps = 1e-6
    x = torch.randn(rows, cols, device="cuda", dtype=torch.float16)
    weight = torch.randn(cols, device="cuda", dtype=torch.float16)
    out = torch.empty_like(x)

    x_fp32 = x.float()
    inv_rms = torch.rsqrt(x_fp32.square().mean(dim=1, keepdim=True) + eps)
    expected = (x_fp32 * inv_rms * weight.float()).half()

    actual = rmsnorm_warp_reduce_cuda_module.forward(x, weight, eps)
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)

    rmsnorm_warp_reduce_cuda_module.forward_into(x, weight, out, eps)
    torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-4)


def test_rmsnorm_warp_reduce_cuda_forward_into_rejects_wrong_output_shape(
    rmsnorm_warp_reduce_cuda_module,
):
    x = torch.randn(2, 4, device="cuda", dtype=torch.float16)
    weight = torch.randn(4, device="cuda", dtype=torch.float16)
    wrong_out = torch.empty((x.shape[0], x.shape[1] + 1), device=x.device, dtype=x.dtype)

    with pytest.raises(RuntimeError):
        rmsnorm_warp_reduce_cuda_module.forward_into(x, weight, wrong_out, 1e-6)
