#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void rmsnorm_kernel(
    const __half* x, // [M, N]
    const __half* weight, //[N]
    __half* out, // [M, N]
    int N,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const __half* x_row = x + row * N;
    __half* out_row = out + row * N;

    float sum_sq = 0.0f;
    for (int col = tid; col < N; col += blockDim.x) {
        const float v = __half2float(x_row[col]);
        sum_sq += v * v;
    }
    __shared__ float partial[128];
    partial[tid] = sum_sq;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        __syncthreads();
    }

    const float inv_rms = rsqrtf(partial[0] / N + eps);
    for (int col = tid; col < N; col += blockDim.x) {
        const float v = __half2float(x_row[col]);
        const float w = __half2float(weight[col]);
        out_row[col] = __float2half_rn(v * inv_rms * w);
    }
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

    const c10::cuda::CUDAGuard guard(x.device());
    auto out = torch::empty_like(x);
    if (x.size(0) == 0) {
        return out;
    }

    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
    rmsnorm_kernel<<<x.size(0), 128, 0, stream.stream()>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        x.size(1),
        static_cast<float>(eps)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &rmsnorm_forward);
}