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

// Lecture 03 / Demo 4: 1D valid sliding-window cross-correlation
__global__ void slidingWindow1D(const float* input, const float* filter,
                                float* output, int inputSize, int filterSize) {
    int outIndex = blockIdx.x * blockDim.x + threadIdx.x;
    int outputSize = inputSize - filterSize + 1;

    if (outIndex < outputSize) {
        float sum = 0.0f;
        for (int k = 0; k < filterSize; ++k)
            sum += input[outIndex + k] * filter[k];
        output[outIndex] = sum;
    }
}

int main() {
    constexpr int inputSize = 11, filterSize = 4;
    constexpr int outputSize = inputSize - filterSize + 1;
    std::vector<float> input(inputSize), filter(filterSize);
    std::vector<float> output(outputSize), reference(outputSize);
    for (int i = 0; i < inputSize; ++i) input[i] = float(i + 1);
    filter = {0.5f, -1.0f, 2.0f, 0.25f};

    for (int i = 0; i < outputSize; ++i)
        for (int k = 0; k < filterSize; ++k)
            reference[i] += input[i + k] * filter[k];

    float *dIn, *dFilter, *dOut;
    CUDA_CHECK(cudaMalloc(&dIn, inputSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dFilter, filterSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dOut, outputSize * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dIn, input.data(), inputSize * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dFilter, filter.data(), filterSize * sizeof(float), cudaMemcpyHostToDevice));

    constexpr int threads = 128;
    int blocks = (outputSize + threads - 1) / threads;
    slidingWindow1D<<<blocks, threads>>>(dIn, dFilter, dOut, inputSize, filterSize);
    finishKernel();
    CUDA_CHECK(cudaMemcpy(output.data(), dOut, outputSize * sizeof(float), cudaMemcpyDeviceToHost));

    bool ok = compare(output, reference, "1D sliding-window cross-correlation");
    CUDA_CHECK(cudaFree(dIn)); CUDA_CHECK(cudaFree(dFilter)); CUDA_CHECK(cudaFree(dOut));
    return ok ? 0 : 1;
}
