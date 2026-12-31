// Lecture 06, Demo 1: four versions of matrix times vector
// Build: nvcc -O3 01_gemv.cu -o gemv
// Run:   ./gemv            (or ./gemv 1024 4096 for other sizes)
#include "reduce.h"

// Version 1: one thread calculates one complete row
__global__ void gemv_naive(const float* A, const float* x, float* y, int M, int N) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;

    if (row < M) {
        float sum = 0.0f;
        for (int col = 0; col < N; col++)
            sum += A[row * N + col] * x[col];
        y[row] = sum;
    }
}

// Version 2: one warp (32 threads) shares one row
__global__ void gemv_warp(const float* A, const float* x, float* y, int M, int N) {
    int row = blockIdx.x;
    if (row >= M) return;

    int tid = threadIdx.x;
    float partial_sum = 0.0f;
    for (int col = tid; col < N; col += blockDim.x)
        partial_sum += A[row * N + col] * x[col];

    float sum = warpReduceSum(partial_sum);
    if (tid == 0) y[row] = sum;
}

// Version 3: one block with several warps shares one row
__global__ void gemv_block(const float* A, const float* x, float* y, int M, int N) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    if (row >= M) return;

    int tid = threadIdx.x;
    float partial_sum = 0.0f;
    for (int col = tid; col < N; col += blockDim.x)
        partial_sum += A[row * N + col] * x[col];

    blockReduceSum(partial_sum, smem);
    if (tid == 0) y[row] = smem[0];
}

// Version 4: the same, but every load brings four numbers
__global__ void gemv_float4(const float* A, const float* x, float* y, int M, int N) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    if (row >= M) return;

    int tid = threadIdx.x;
    const float4* A_row = reinterpret_cast<const float4*>(A + row * N);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float partial_sum = 0.0f;
    for (int col = tid; col < N / 4; col += blockDim.x) {
        float4 a = A_row[col];
        float4 b = x_vec[col];
        partial_sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }

    blockReduceSum(partial_sum, smem);
    if (tid == 0) y[row] = smem[0];
}

int main(int argc, char** argv) {
    int M = argc > 2 ? atoi(argv[1]) : 4096;
    int N = argc > 2 ? atoi(argv[2]) : 8192;
    if (M < 1 || N < 4 || N % 4 != 0) {
        printf("N must be a multiple of 4\n");
        return 1;
    }

    // The small example from the board
    float* sA = to_gpu<float>({1, 2, 3, 4, 5, 6, 7, 8, 9});
    float* sx = to_gpu<float>({1, 2, 3});
    float* sy = to_gpu<float>({0, 0, 0});
    gemv_warp<<<3, 32>>>(sA, sx, sy, 3, 3);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> s = to_cpu(sy, 3);
    printf("Small example: y = [%.0f, %.0f, %.0f]\n\n", s[0], s[1], s[2]);
    bool ok = s[0] == 14 && s[1] == 32 && s[2] == 50;

    // The big test
    std::vector<float> A = random_floats((size_t)M * N), x = random_floats(N), cpu(M);
    for (int r = 0; r < M; r++) {
        double sum = 0.0;
        for (int c = 0; c < N; c++) sum += (double)A[(size_t)r * N + c] * x[c];
        cpu[r] = (float)sum;
    }
    float *dA = to_gpu(A), *dx = to_gpu(x), *dy = to_gpu(cpu);
    printf("Matrix: %d x %d\n", M, N);

    double t1 = time_ms([&] { gemv_naive<<<CEIL_DIV(M, 256), 256>>>(dA, dx, dy, M, N); });
    ok &= report("1 naive", t1, t1, max_difference(cpu, to_cpu(dy, M)), 1e-2f);
    CUDA_CHECK(cudaMemset(dy, 0, M * sizeof(float)));

    double t2 = time_ms([&] { gemv_warp<<<M, 32>>>(dA, dx, dy, M, N); });
    ok &= report("2 one warp per row", t2, t1, max_difference(cpu, to_cpu(dy, M)), 1e-2f);
    CUDA_CHECK(cudaMemset(dy, 0, M * sizeof(float)));

    double t3 = time_ms([&] { gemv_block<<<M, 128>>>(dA, dx, dy, M, N); });
    ok &= report("3 one block per row", t3, t1, max_difference(cpu, to_cpu(dy, M)), 1e-2f);
    CUDA_CHECK(cudaMemset(dy, 0, M * sizeof(float)));

    double t4 = time_ms([&] { gemv_float4<<<M, 128>>>(dA, dx, dy, M, N); });
    ok &= report("4 float4 loads", t4, t1, max_difference(cpu, to_cpu(dy, M)), 1e-2f);

    printf("%s\n", ok ? "PASS: all versions match the CPU" : "MISMATCH");
    return ok ? 0 : 1;
}
