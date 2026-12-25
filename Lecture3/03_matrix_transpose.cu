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

// Lecture 03 / Demo 1: Naive matrix transpose
__global__ void transposeNaive(const float* input, float* output,
                               int rows, int cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col < cols) {
        int inputIndex  = row * cols + col;
        int outputIndex = col * rows + row; // transposed shape: cols x rows
        output[outputIndex] = input[inputIndex];
    }
}

int main() {
    constexpr int rows = 5, cols = 7;
    const size_t count = rows * cols, bytes = count * sizeof(float);
    std::vector<float> input(count), output(count), reference(count);
    for (size_t i = 0; i < count; ++i) input[i] = float(i) + 0.5f;

    // CPU reference: output has cols rows and rows columns.
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            reference[c * rows + r] = input[r * cols + c];

    float *dIn, *dOut;
    CUDA_CHECK(cudaMalloc(&dIn, bytes));
    CUDA_CHECK(cudaMalloc(&dOut, bytes));
    CUDA_CHECK(cudaMemcpy(dIn, input.data(), bytes, cudaMemcpyHostToDevice));

    dim3 threads(16, 16);
    dim3 blocks((cols + threads.x - 1) / threads.x,
                (rows + threads.y - 1) / threads.y);
    transposeNaive<<<blocks, threads>>>(dIn, dOut, rows, cols);
    finishKernel();
    CUDA_CHECK(cudaMemcpy(output.data(), dOut, bytes, cudaMemcpyDeviceToHost));

    bool ok = compare(output, reference, "Naive matrix transpose");
    CUDA_CHECK(cudaFree(dIn)); CUDA_CHECK(cudaFree(dOut));
    return ok ? 0 : 1;
}
