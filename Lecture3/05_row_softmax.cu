#include <cuda_runtime.h>
#include <math_constants.h>  // CUDART_INF_F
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

// Lecture 03 / Demo 3: Stable but deliberately naive row-wise softmax
#include <cfloat>

__global__ void softmaxNaive(const float* input, float* output,
                             int rows, int cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col < cols) {
        int start = row * cols;
        float maxValue = -CUDART_INF_F;
        for (int j = 0; j < cols; ++j)
            maxValue = fmaxf(maxValue, input[start + j]);

        float sumExp = 0.0f;
        for (int j = 0; j < cols; ++j)
            sumExp += expf(input[start + j] - maxValue);

        output[start + col] =
            expf(input[start + col] - maxValue) / sumExp;
    }
}

int main() {
    constexpr int rows = 4, cols = 7;
    const size_t count = rows * cols, bytes = count * sizeof(float);
    std::vector<float> input(count), output(count), reference(count);
    for (size_t i = 0; i < count; ++i)
        input[i] = float(int(i % 11) - 5) * 1.3f;

    // CPU stable softmax reference.
    for (int r = 0; r < rows; ++r) {
        float maxValue = -INFINITY;
        for (int c = 0; c < cols; ++c)
            maxValue = std::max(maxValue, input[r * cols + c]);
        float sum = 0.0f;
        for (int c = 0; c < cols; ++c) {
            float e = std::exp(input[r * cols + c] - maxValue);
            reference[r * cols + c] = e;
            sum += e;
        }
        for (int c = 0; c < cols; ++c)
            reference[r * cols + c] /= sum;
    }

    float *dIn, *dOut;
    CUDA_CHECK(cudaMalloc(&dIn, bytes));
    CUDA_CHECK(cudaMalloc(&dOut, bytes));
    CUDA_CHECK(cudaMemcpy(dIn, input.data(), bytes, cudaMemcpyHostToDevice));

    dim3 threads(16, 4);
    dim3 blocks((cols + threads.x - 1) / threads.x,
                (rows + threads.y - 1) / threads.y);
    softmaxNaive<<<blocks, threads>>>(dIn, dOut, rows, cols);
    finishKernel();
    CUDA_CHECK(cudaMemcpy(output.data(), dOut, bytes, cudaMemcpyDeviceToHost));

    bool ok = compare(output, reference, "Row-wise softmax");
    CUDA_CHECK(cudaFree(dIn)); CUDA_CHECK(cudaFree(dOut));
    return ok ? 0 : 1;
}
