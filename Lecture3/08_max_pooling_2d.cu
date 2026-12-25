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

// Lecture 03 / Demo 6: 2D non-overlapping max pooling, stride = poolDim
__global__ void maxPool2D(const float* input, float* output,
                          int height, int width, int poolDim) {
    int outCol = blockIdx.x * blockDim.x + threadIdx.x;
    int outRow = blockIdx.y * blockDim.y + threadIdx.y;
    int outH = height / poolDim;
    int outW = width / poolDim;

    if (outRow < outH && outCol < outW) {
        float maxValue = -CUDART_INF_F;
        for (int pr = 0; pr < poolDim; ++pr)
            for (int pc = 0; pc < poolDim; ++pc) {
                int inRow = outRow * poolDim + pr;
                int inCol = outCol * poolDim + pc;
                maxValue = fmaxf(maxValue, input[inRow * width + inCol]);
            }
        output[outRow * outW + outCol] = maxValue;
    }
}

int main() {
    constexpr int H = 6, W = 8, P = 2;
    constexpr int outH = H / P, outW = W / P;
    const int inputCount = H * W, outputCount = outH * outW;
    std::vector<float> input(inputCount), output(outputCount), reference(outputCount);
    for (int i = 0; i < inputCount; ++i)
        input[i] = float((i * 7) % 23 - 8);

    for (int r = 0; r < outH; ++r)
        for (int c = 0; c < outW; ++c) {
            float m = -INFINITY;
            for (int pr = 0; pr < P; ++pr)
                for (int pc = 0; pc < P; ++pc)
                    m = std::max(m, input[(r * P + pr) * W + (c * P + pc)]);
            reference[r * outW + c] = m;
        }

    float *dIn, *dOut;
    CUDA_CHECK(cudaMalloc(&dIn, inputCount * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dOut, outputCount * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dIn, input.data(), inputCount * sizeof(float), cudaMemcpyHostToDevice));

    dim3 threads(8, 8);
    dim3 blocks((outW + threads.x - 1) / threads.x,
                (outH + threads.y - 1) / threads.y);
    maxPool2D<<<blocks, threads>>>(dIn, dOut, H, W, P);
    finishKernel();
    CUDA_CHECK(cudaMemcpy(output.data(), dOut, outputCount * sizeof(float), cudaMemcpyDeviceToHost));

    bool ok = compare(output, reference, "2D max pooling");
    CUDA_CHECK(cudaFree(dIn)); CUDA_CHECK(cudaFree(dOut));
    return ok ? 0 : 1;
}
