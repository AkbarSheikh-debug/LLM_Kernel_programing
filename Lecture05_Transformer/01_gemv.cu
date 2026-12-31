// Lecture 05, Demo 1: GEMV (matrix times vector) in CUDA
// Build: nvcc -O3 01_gemv.cu -o gemv
// Run:   ./gemv
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                              \
    do {                                                              \
        cudaError_t err = (call);                                     \
        if (err != cudaSuccess) {                                     \
            fprintf(stderr, "CUDA error at %s:%d: %s\n",              \
                    __FILE__, __LINE__, cudaGetErrorString(err));     \
            exit(EXIT_FAILURE);                                       \
        }                                                             \
    } while (0)

// The answer we trust: simple loops on the CPU
void gemv_cpu(const float* A, const float* x, float* y,
              int batch, int M, int N) {
    for (int b = 0; b < batch; b++)
        for (int row = 0; row < M; row++) {
            float sum = 0.0f;
            for (int col = 0; col < N; col++)
                sum += A[b * M * N + row * N + col] * x[b * N + col];
            y[b * M + row] = sum;
        }
}

// One thread calculates one output row
__global__ void gemv_kernel(const float* A, const float* x, float* y,
                            int batch, int M, int N) {
    int batch_idx = blockIdx.z;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (batch_idx < batch && row < M) {
        float sum = 0.0f;
        const float* A_batch = A + batch_idx * M * N;
        const float* x_batch = x + batch_idx * N;

        for (int col = 0; col < N; col++) {
            sum += A_batch[row * N + col] * x_batch[col];
        }

        y[batch_idx * M + row] = sum;
    }
}

// Copy to the GPU, run the kernel, copy the result back
void gemv_gpu(const float* h_A, const float* h_x, float* h_y,
              int batch, int M, int N) {
    float *d_A, *d_x, *d_y;
    CUDA_CHECK(cudaMalloc(&d_A, batch * M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x, batch * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, batch * M * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, batch * M * N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, batch * N * sizeof(float), cudaMemcpyHostToDevice));

    dim3 block(1, 16, 1);
    dim3 grid(1, (M + 15) / 16, batch);
    gemv_kernel<<<grid, block>>>(d_A, d_x, d_y, batch, M, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_y, d_y, batch * M * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
}

int main() {
    // Test 1: the small example from the board
    float A[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    float x[3] = {1, 2, 3};
    float y[3];
    gemv_gpu(A, x, y, 1, 3, 3);
    printf("Small example: y = [%.0f, %.0f, %.0f]\n", y[0], y[1], y[2]);

    // Test 2: two matrices with 40 rows and 96 columns
    int batch = 2, M = 40, N = 96;
    std::vector<float> rA(batch * M * N), rx(batch * N);
    std::vector<float> cpu(batch * M), gpu(batch * M);
    srand(42);
    for (float& v : rA) v = rand() / (float)RAND_MAX - 0.5f;
    for (float& v : rx) v = rand() / (float)RAND_MAX - 0.5f;

    gemv_cpu(rA.data(), rx.data(), cpu.data(), batch, M, N);
    gemv_gpu(rA.data(), rx.data(), gpu.data(), batch, M, N);

    float max_diff = 0.0f;
    for (int i = 0; i < batch * M; i++)
        max_diff = fmaxf(max_diff, fabsf(cpu[i] - gpu[i]));

    bool ok = max_diff < 1e-5f && y[0] == 14 && y[1] == 32 && y[2] == 50;
    printf("Random test: max difference = %g\n", max_diff);
    printf("%s\n", ok ? "PASS: GPU matches CPU" : "MISMATCH");
    return ok ? 0 : 1;
}
