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

// Lecture 03 / Demo 5: 2D valid cross-correlation, one channel and one filter
__global__ void slidingWindow2D(const float* input, const float* filter,
                                float* output, int height, int width,
                                int filterDim) {
    int outCol = blockIdx.x * blockDim.x + threadIdx.x;
    int outRow = blockIdx.y * blockDim.y + threadIdx.y;
    int outH = height - filterDim + 1;
    int outW = width - filterDim + 1;

    if (outRow < outH && outCol < outW) {
        float sum = 0.0f;
        for (int fr = 0; fr < filterDim; ++fr)
            for (int fc = 0; fc < filterDim; ++fc) {
                int inRow = outRow + fr;
                int inCol = outCol + fc;
                sum += input[inRow * width + inCol] *
                       filter[fr * filterDim + fc];
            }
        output[outRow * outW + outCol] = sum;
    }
}

int main() {
    constexpr int H = 6, W = 7, F = 3;
    constexpr int outH = H - F + 1, outW = W - F + 1;
    const int inputCount = H * W, filterCount = F * F, outputCount = outH * outW;
    std::vector<float> input(inputCount), filter(filterCount);
    std::vector<float> output(outputCount), reference(outputCount, 0.0f);
    for (int i = 0; i < inputCount; ++i) input[i] = float((i % 8) - 2);
    for (int i = 0; i < filterCount; ++i) filter[i] = (i % 2 == 0) ? 0.5f : -0.25f;

    for (int r = 0; r < outH; ++r)
        for (int c = 0; c < outW; ++c)
            for (int fr = 0; fr < F; ++fr)
                for (int fc = 0; fc < F; ++fc)
                    reference[r * outW + c] +=
                        input[(r + fr) * W + (c + fc)] * filter[fr * F + fc];

    float *dIn, *dFilter, *dOut;
    CUDA_CHECK(cudaMalloc(&dIn, inputCount * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dFilter, filterCount * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dOut, outputCount * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dIn, input.data(), inputCount * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dFilter, filter.data(), filterCount * sizeof(float), cudaMemcpyHostToDevice));

    dim3 threads(8, 8);
    dim3 blocks((outW + threads.x - 1) / threads.x,
                (outH + threads.y - 1) / threads.y);
    slidingWindow2D<<<blocks, threads>>>(dIn, dFilter, dOut, H, W, F);
    finishKernel();
    CUDA_CHECK(cudaMemcpy(output.data(), dOut, outputCount * sizeof(float), cudaMemcpyDeviceToHost));

    bool ok = compare(output, reference, "2D sliding-window cross-correlation");
    auto show = [](const char* n, const std::vector<float>& v, int w) {
        std::printf("\n%s\n", n);
        for (size_t i = 0; i < v.size(); ++i)
            std::printf("%7.2f%s", v[i], (i + 1) % w ? "" : "\n");
    };
    show("Input", input, W); show("Filter", filter, F); show("GPU output", output, outW);
    CUDA_CHECK(cudaFree(dIn)); CUDA_CHECK(cudaFree(dFilter)); CUDA_CHECK(cudaFree(dOut));
    return ok ? 0 : 1;
}

