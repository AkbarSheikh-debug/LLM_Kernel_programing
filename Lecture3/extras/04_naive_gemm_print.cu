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

// Which GPU thread produced one output value.
struct ThreadInfo { int blockX, blockY, threadX, threadY; };

// Same math as 04_naive_gemm.cu, but each thread also records its own IDs.
__global__ void gemmNaiveTraced(const float* A, const float* B, float* C,
                                ThreadInfo* info, int M, int N, int K) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k)
            sum += A[row * K + k] * B[k * N + col];
        C[row * N + col] = sum;
        info[row * N + col] = {int(blockIdx.x), int(blockIdx.y),
                               int(threadIdx.x), int(threadIdx.y)};
    }
}

static void show(const char* name, const std::vector<float>& v, int rows, int cols) {
    std::printf("\n%s  (%d x %d)\n", name, rows, cols);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c)
            std::printf("%7.2f", v[r * cols + c]);
        std::printf("\n");
    }
}

int main() {
    constexpr int M = 5, K = 7, N = 6;
    const size_t aCount = M * K, bCount = K * N, cCount = M * N;
    std::vector<float> A(aCount), B(bCount), C(cCount);
    std::vector<ThreadInfo> info(cCount);
    for (size_t i = 0; i < aCount; ++i) A[i] = float(int(i % 9) - 4) * 0.2f;
    for (size_t i = 0; i < bCount; ++i) B[i] = float(int(i % 7) - 3) * 0.3f;

    std::printf("=== STEP 1: input matrices on the CPU ===\n");
    show("A", A, M, K);
    show("B", B, K, N);

    std::printf("\n=== STEP 2: allocate GPU memory and copy A, B to the GPU ===\n");
    float *dA, *dB, *dC;
    ThreadInfo* dInfo;
    CUDA_CHECK(cudaMalloc(&dA, aCount * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, bCount * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, cCount * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dInfo, cCount * sizeof(ThreadInfo)));
    CUDA_CHECK(cudaMemcpy(dA, A.data(), aCount * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B.data(), bCount * sizeof(float), cudaMemcpyHostToDevice));
    std::printf("A: %zu bytes, B: %zu bytes, C: %zu bytes\n",
                aCount * sizeof(float), bCount * sizeof(float), cCount * sizeof(float));

    std::printf("\n=== STEP 3: launch the kernel ===\n");
    dim3 threads(16, 16);
    dim3 blocks((N + threads.x - 1) / threads.x,
                (M + threads.y - 1) / threads.y);
    const int launched = blocks.x * blocks.y * threads.x * threads.y;
    std::printf("blocks = (%u, %u), threads per block = (%u, %u)\n",
                blocks.x, blocks.y, threads.x, threads.y);
    std::printf("threads launched = %d, doing work = %zu, idle = %zu\n",
                launched, cCount, launched - cCount);
    gemmNaiveTraced<<<blocks, threads>>>(dA, dB, dC, dInfo, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::printf("\n=== STEP 4: copy results back to the CPU ===\n");
    CUDA_CHECK(cudaMemcpy(C.data(), dC, cCount * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(info.data(), dInfo, cCount * sizeof(ThreadInfo), cudaMemcpyDeviceToHost));

    std::printf("\n=== STEP 5: what each thread did ===\n");
    std::printf("Each thread computes ONE value: row of A times column of B.\n");
    bool ok = true;
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < N; ++c) {
            const ThreadInfo& t = info[r * N + c];
            std::printf("\nC[%d][%d]  <- block(%d,%d) thread(%d,%d)\n",
                        r, c, t.blockX, t.blockY, t.threadX, t.threadY);
            // Replay the thread's loop on the CPU so every step can be printed.
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float a = A[r * K + k], b = B[k * N + c];
                sum += a * b;
                std::printf("  k=%d: A[%2d]=%5.2f * B[%2d]=%5.2f  -> sum = %6.2f\n",
                            k, r * K + k, a, k * N + c, b, sum);
            }
            const float gpu = C[r * N + c];
            const bool match = std::fabs(gpu - sum) <= 1e-5f + 1e-4f * std::fabs(sum);
            ok = ok && match;
            std::printf("  GPU = %.2f, CPU = %.2f  %s\n",
                        gpu, sum, match ? "OK" : "MISMATCH");
        }

    std::printf("\n=== FINAL RESULT ===\n");
    show("C = A x B", C, M, N);
    std::printf("\nNaive GEMM: CPU/GPU comparison %s\n", ok ? "PASSED" : "FAILED");

    CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC)); CUDA_CHECK(cudaFree(dInfo));
    return ok ? 0 : 1;
}
