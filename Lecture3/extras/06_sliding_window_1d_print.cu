#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call) do {                                      \
    cudaError_t err__ = (call);                                    \
    if (err__ != cudaSuccess) {                                    \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n",           \
                     __FILE__, __LINE__, cudaGetErrorString(err__));\
        std::exit(EXIT_FAILURE);                                   \
    }                                                              \
} while (0)

// Same math as 06_sliding_window_1d.cu, but each thread also records its IDs.
__global__ void slidingWindow1DTraced(const float* input, const float* filter,
                                      float* output, int2* ids,
                                      int inputSize, int filterSize) {
    int outIndex = blockIdx.x * blockDim.x + threadIdx.x;
    int outputSize = inputSize - filterSize + 1;

    if (outIndex < outputSize) {
        float sum = 0.0f;
        for (int k = 0; k < filterSize; ++k)
            sum += input[outIndex + k] * filter[k];
        output[outIndex] = sum;
        ids[outIndex] = make_int2(blockIdx.x, threadIdx.x);
    }
}

static void show(const char* name, const std::vector<float>& v) {
    std::printf("%-8s", name);
    for (float x : v) std::printf("%7.2f", x);
    std::printf("\n");
}

int main() {
    constexpr int inputSize = 11, filterSize = 4;
    constexpr int outputSize = inputSize - filterSize + 1;
    std::vector<float> input(inputSize), filter(filterSize), output(outputSize);
    std::vector<int2> ids(outputSize);
    for (int i = 0; i < inputSize; ++i) input[i] = float(i + 1);
    filter = {0.5f, -1.0f, 2.0f, 0.25f};

    std::printf("=== STEP 1: data on the CPU ===\n");
    show("input", input);
    show("filter", filter);
    std::printf("output size = %d - %d + 1 = %d\n", inputSize, filterSize, outputSize);

    float *dIn, *dFilter, *dOut;
    int2* dIds;
    CUDA_CHECK(cudaMalloc(&dIn, inputSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dFilter, filterSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dOut, outputSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dIds, outputSize * sizeof(int2)));
    CUDA_CHECK(cudaMemcpy(dIn, input.data(), inputSize * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dFilter, filter.data(), filterSize * sizeof(float), cudaMemcpyHostToDevice));
    std::printf("\n=== STEP 2: input and filter copied to the GPU ===\n");

    constexpr int threads = 128;
    int blocks = (outputSize + threads - 1) / threads;
    std::printf("\n=== STEP 3: launch the kernel ===\n");
    std::printf("blocks = %d, threads per block = %d\n", blocks, threads);
    std::printf("threads doing work = %d, idle = %d\n",
                outputSize, blocks * threads - outputSize);
    slidingWindow1DTraced<<<blocks, threads>>>(dIn, dFilter, dOut, dIds,
                                               inputSize, filterSize);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(output.data(), dOut, outputSize * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ids.data(), dIds, outputSize * sizeof(int2), cudaMemcpyDeviceToHost));

    std::printf("\n=== STEP 4: the calculation, one thread per output ===\n");
    bool ok = true;
    for (int i = 0; i < outputSize; ++i) {
        std::printf("\noutput[%d]  <- block %d, thread %d\n", i, ids[i].x, ids[i].y);
        std::printf("window:");
        for (int j = 0; j < inputSize; ++j)
            if (j >= i && j < i + filterSize) std::printf(" [%g]", input[j]);
            else std::printf("  %g ", input[j]);
        std::printf("\n");

        // Replay the thread's loop on the CPU so every step can be printed.
        float sum = 0.0f;
        for (int k = 0; k < filterSize; ++k) {
            const float product = input[i + k] * filter[k];
            sum += product;
            std::printf("  k=%d: input[%2d]=%5.2f * filter[%d]=%5.2f = %6.2f  -> sum = %6.2f\n",
                        k, i + k, input[i + k], k, filter[k], product, sum);
        }
        const bool match = std::fabs(output[i] - sum) <= 1e-5f + 1e-4f * std::fabs(sum);
        ok = ok && match;
        std::printf("  GPU = %.2f, CPU = %.2f  %s\n",
                    output[i], sum, match ? "OK" : "MISMATCH");
    }

    std::printf("\n=== FINAL RESULT ===\n");
    show("output", output);
    std::printf("1D sliding window: CPU/GPU comparison %s\n", ok ? "PASSED" : "FAILED");

    CUDA_CHECK(cudaFree(dIn)); CUDA_CHECK(cudaFree(dFilter));
    CUDA_CHECK(cudaFree(dOut)); CUDA_CHECK(cudaFree(dIds));
    return ok ? 0 : 1;
}
