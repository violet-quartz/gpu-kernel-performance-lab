#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <limits>

constexpr int threads = 128;

__device__ __forceinline__ float warp_reduce_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;  // 完整的和在 lane 0。
}

__global__ void rmsnorm_kernel(
    const __half* x, // [M, N]
    const __half* weight, //[N]
    __half* out, // [M, N]
    int64_t N,
    float eps
) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const __half* x_row = x + row * N;
    __half* out_row = out + row * N;

    float sum_sq = 0.0f;
    for (int64_t col = tid; col < N; col += blockDim.x) {
        const float v = __half2float(x_row[col]);
        sum_sq += v * v;
    }

    constexpr int kWarpSize = 32;
    static_assert(threads % kWarpSize == 0, "warp reduction requires full warps");
    constexpr int kNumWarps = threads / kWarpSize;

    const int lane = tid % kWarpSize;
    const int warp_id = tid / kWarpSize;

    __shared__ float warp_sums[kNumWarps];

    const float warp_sum = warp_reduce_sum(sum_sq);
    if (lane == 0) {
        warp_sums[warp_id] = warp_sum;
    }
    __syncthreads();

    __shared__ float row_inv_rms;
    if (warp_id == 0) {
        float total = lane < kNumWarps ? warp_sums[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            row_inv_rms = rsqrtf(total / N + eps);
        }
    }
    __syncthreads();

    const float inv_rms = row_inv_rms;
    for (int64_t col = tid; col < N; col += blockDim.x) {
        const float v = __half2float(x_row[col]);
        const float w = __half2float(weight[col]);
        out_row[col] = __float2half_rn(v * inv_rms * w);
    }
}

void launch_rmsnorm(
    const __half* x, const __half* weight, __half* out,
    int M, int64_t N, float eps, cudaStream_t stream
) {
    if (M == 0) return;

    rmsnorm_kernel<<<M, threads, 0, stream>>>(x, weight, out, N, eps);
}

torch::Tensor rmsnorm_forward(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    double eps
) {
    TORCH_CHECK(x.is_cuda() && weight.device() == x.device(),
                "x and weight must be on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kHalf && weight.scalar_type() == at::kHalf,
                "x and weight must be float16");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 1 &&
                x.size(1) == weight.size(0) && x.size(1) > 0,
                "expected x[M, N] and weight[N] with N > 0");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(),
                "x and weight must be contiguous");

    TORCH_CHECK(x.size(0) <= std::numeric_limits<int>::max(),
                "too many rows for a one-block-per-row launch");

    const c10::cuda::CUDAGuard guard(x.device());
    auto out = torch::empty_like(x);
    if (x.size(0) == 0) {
        return out;
    }

    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
    launch_rmsnorm(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        static_cast<int>(x.size(0)),
        x.size(1),
        static_cast<float>(eps),
        stream.stream()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &rmsnorm_forward);
}
