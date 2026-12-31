// Lecture 12, Demo 8: our kernel as a PyTorch function
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

template <typename T>
__global__ void matmul_kernel(const T* A, const T* B, T* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        T sum = 0;
        for (int k = 0; k < K; k++)
            sum += A[row * K + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    // 1. Check everything before we start
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "A and B must be on the GPU");
    TORCH_CHECK(A.device() == B.device(), "A and B must be on the same GPU");
    TORCH_CHECK(A.scalar_type() == B.scalar_type(), "A and B must have the same type");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "A and B must be matrices");
    TORCH_CHECK(A.size(1) == B.size(0), "The inner sizes must be the same");

    // 2. Our kernel wants the rows one after another in memory
    A = A.contiguous();
    B = B.contiguous();
    const c10::cuda::CUDAGuard device_guard(A.device());

    // 3. PyTorch gives us the memory for the result
    int M = A.size(0), K = A.size(1), N = B.size(1);
    auto C = torch::empty({M, N}, A.options());
    if (M == 0 || N == 0) return C;

    // 4. Start the kernel with the right type: float or double
    dim3 threads(16, 16);
    dim3 blocks((N + 15) / 16, (M + 15) / 16);
    AT_DISPATCH_FLOATING_TYPES(A.scalar_type(), "matmul_cuda", ([&] {
        matmul_kernel<scalar_t><<<blocks, threads>>>(
            A.data_ptr<scalar_t>(), B.data_ptr<scalar_t>(), C.data_ptr<scalar_t>(), M, N, K);
    }));

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "The kernel did not start: ", cudaGetErrorString(err));
    return C;
}
