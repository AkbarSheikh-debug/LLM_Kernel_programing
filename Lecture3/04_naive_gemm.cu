#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>

#define CUDA_CHECK(call) do {                                      \
    cudaError_t err__ = (call);                                    \
    if (err__ != cudaSuccess) {                                    \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n",           \
                     __FILE__, __LINE__, cudaGetErrorString(err__));\
        std::exit(EXIT_FAILURE);                                   \
    }                                                              \
} while (0)

static bool nearlyEqual(float a, float b,
                        float atol = 1e-5f, float rtol = 1e-4f) {
    return std::fabs(a - b) <= atol + rtol * std::fabs(b);
}

static bool compare(const std::vector<float>& gpu,
                    const std::vector<float>& cpu,
                    const char* label) {
    if (gpu.size() != cpu.size()) {
        std::printf("%s: SIZE MISMATCH\n", label);
        return false;
    }
    for (size_t i = 0; i < gpu.size(); ++i) {
        if (!nearlyEqual(gpu[i], cpu[i])) {
            std::printf("%s: MISMATCH at %zu: GPU=%g CPU=%g\n",
                        label, i, gpu[i], cpu[i]);
            return false;
        }
    }
    std::printf("%s: CPU/GPU comparison PASSED (%zu values)\n",
                label, gpu.size());
    return true;
}

static void finishKernel() {
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

// Lecture 03 / Demo 2: Naive matrix multiplication (GEMM)
__global__ void gemmNaive(const float* A, const float* B, float* C,
                          int M, int N, int K) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k)
            sum += A[row * K + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

int main() {
    constexpr int M = 5, K = 7, N = 6;
    const size_t aCount = M * K, bCount = K * N, cCount = M * N;
    std::vector<float> A(aCount), B(bCount), C(cCount), reference(cCount);
    for (size_t i = 0; i < aCount; ++i) A[i] = float(int(i % 9) - 4) * 0.2f;
    for (size_t i = 0; i < bCount; ++i) B[i] = float(int(i % 7) - 3) * 0.3f;

    for (int r = 0; r < M; ++r)
        for (int c = 0; c < N; ++c) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k)
                sum += A[r * K + k] * B[k * N + c];
            reference[r * N + c] = sum;
        }

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, aCount * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, bCount * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, cCount * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, A.data(), aCount * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B.data(), bCount * sizeof(float), cudaMemcpyHostToDevice));

    dim3 threads(16, 16);
    dim3 blocks((N + threads.x - 1) / threads.x,
                (M + threads.y - 1) / threads.y);
    gemmNaive<<<blocks, threads>>>(dA, dB, dC, M, N, K);
    finishKernel();
    CUDA_CHECK(cudaMemcpy(C.data(), dC, cCount * sizeof(float), cudaMemcpyDeviceToHost));

    bool ok = compare(C, reference, "Naive GEMM");
    CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
    return ok ? 0 : 1;
}
