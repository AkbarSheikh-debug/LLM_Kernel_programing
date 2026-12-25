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

// Lecture 03 / Demo 0A: 2D matrix addition
__global__ void matrixAdd2D(const float* A, const float* B, float* C,
                            int rows, int cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col < cols) {
        int index = row * cols + col; // row-major address
        C[index] = A[index] + B[index];
    }
}

int main() {
    constexpr int rows = 5, cols = 7;
    const size_t count = rows * cols, bytes = count * sizeof(float);
    std::vector<float> hA(count), hB(count), hC(count), reference(count);

    for (size_t i = 0; i < count; ++i) {
        hA[i] = float(i) * 0.5f;
        hB[i] = float(i % 5) - 1.0f;
        reference[i] = hA[i] + hB[i];
    }

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

    dim3 threads(4, 4);
    dim3 blocks((cols + threads.x - 1) / threads.x,
                (rows + threads.y - 1) / threads.y);
    matrixAdd2D<<<blocks, threads>>>(dA, dB, dC, rows, cols);
    finishKernel();
    CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));

    bool ok = compare(hC, reference, "2D matrix addition");
    CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
    return ok ? 0 : 1;
}
