// Lecture 05, Part 9: our GEMV kernel as a PyTorch function
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

// One thread calculates one output row
__global__ void gemv_kernel(const float* A, const float* x, float* y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M) {
        float sum = 0.0f;
        for (int col = 0; col < N; col++)
            sum += A[row * N + col] * x[col];
        y[row] = sum;
    }
}

torch::Tensor gemv_forward(torch::Tensor A, torch::Tensor x) {
    TORCH_CHECK(A.is_cuda() && x.is_cuda(), "A and x must be on the GPU");
    TORCH_CHECK(A.dtype() == torch::kFloat32 && x.dtype() == torch::kFloat32, "A and x must be float32");
    TORCH_CHECK(A.dim() == 2 && x.dim() == 1 && A.size(1) == x.size(0), "Use A = [M, N] and x = [N]");
    TORCH_CHECK(A.is_contiguous() && x.is_contiguous(), "A and x must be contiguous");

    const c10::cuda::CUDAGuard device_guard(A.device());

    int M = A.size(0);
    int N = A.size(1);
    auto y = torch::zeros({M}, A.options());

    int threads = 256;
    int blocks = (M + threads - 1) / threads;
    gemv_kernel<<<blocks, threads>>>(
        A.data_ptr<float>(), x.data_ptr<float>(), y.data_ptr<float>(), M, N);

    return y;
}
