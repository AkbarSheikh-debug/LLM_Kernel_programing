// Lecture 07, Demo 2: six versions of matrix times matrix
// Build: nvcc -O3 02_gemm.cu -o gemm
// Run:   ./gemm            (or ./gemm 512 for another size)
#include "common.h"

// Version 1: one thread calculates one output number
__global__ void gemm_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;  // output row
    int y = blockIdx.y * blockDim.y + threadIdx.y;  // output column

    if (x < M && y < N) {
        float tmp = 0.0f;
        for (int i = 0; i < K; i++)
            tmp += A[x * K + i] * B[i * N + y];
        C[x * N + y] = tmp;
    }
}

// Version 2: the same work, but neighbours get neighbouring columns
#define BLOCKSIZE 32
__global__ void gemm_remap(const float* A, const float* B, float* C, int M, int N, int K) {
    int cRow = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);
    int cCol = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);

    if (cRow < M && cCol < N) {
        float tmp = 0.0f;
        for (int i = 0; i < K; i++)
            tmp += A[cRow * K + i] * B[i * N + cCol];
        C[cRow * N + cCol] = tmp;
    }
}

// Version 3: load small tiles into shared memory and share them
#define TILE 32
__global__ void gemm_shared(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[TILE * TILE];
    __shared__ float Bs[TILE * TILE];

    int threadRow = threadIdx.x / TILE;
    int threadCol = threadIdx.x % TILE;
    int cRow = blockIdx.y * TILE + threadRow;
    int cCol = blockIdx.x * TILE + threadCol;

    float tmp = 0.0f;
    for (int kStart = 0; kStart < K; kStart += TILE) {
        // Every thread loads one number of each tile
        As[threadRow * TILE + threadCol] = A[cRow * K + (kStart + threadCol)];
        Bs[threadRow * TILE + threadCol] = B[(kStart + threadRow) * N + cCol];
        __syncthreads();

        // Now all threads read from the fast tiles
        for (int i = 0; i < TILE; i++)
            tmp += As[threadRow * TILE + i] * Bs[i * TILE + threadCol];
        __syncthreads();
    }
    C[cRow * N + cCol] = tmp;
}

// Versions 4, 5 and 6: every thread calculates a small TM x TN tile of the output
//   version 4:  8 x 1  (1D tiles)
//   version 5:  8 x 8  (2D tiles)
//   version 6:  8 x 8, and every load brings four numbers
template <int BM, int BN, int BK, int TM, int TN, bool VECTOR>
__global__ void gemm_tiles(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) float As[BM * BK];
    __shared__ __align__(16) float Bs[BK * BN];

    int tid = threadIdx.x;
    int threadRow = tid / (BN / TN);
    int threadCol = tid % (BN / TN);

    // Go to the first number of this block
    A += blockIdx.y * BM * K;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;

    float threadResults[TM * TN] = {0.0f};
    float regM[TM];
    float regN[TN];

    for (int kStart = 0; kStart < K; kStart += BK) {
        // Load one tile of A and one tile of B
        if (!VECTOR) {
            for (int i = tid; i < BM * BK; i += blockDim.x)
                As[i] = A[(i / BK) * K + kStart + (i % BK)];
            for (int i = tid; i < BK * BN; i += blockDim.x)
                Bs[i] = B[(kStart + i / BN) * N + (i % BN)];
        } else {
            for (int i = 4 * tid; i < BM * BK; i += 4 * blockDim.x)
                *reinterpret_cast<float4*>(&As[i]) =
                    *reinterpret_cast<const float4*>(&A[(i / BK) * K + kStart + (i % BK)]);
            for (int i = 4 * tid; i < BK * BN; i += 4 * blockDim.x)
                *reinterpret_cast<float4*>(&Bs[i]) =
                    *reinterpret_cast<const float4*>(&B[(kStart + i / BN) * N + (i % BN)]);
        }
        __syncthreads();

        for (int dotIdx = 0; dotIdx < BK; dotIdx++) {
            // TM numbers from A and TN numbers from B go into registers
            for (int i = 0; i < TM; i++)
                regM[i] = As[(threadRow * TM + i) * BK + dotIdx];
            for (int i = 0; i < TN; i++)
                regN[i] = Bs[dotIdx * BN + threadCol * TN + i];

            // Every number from A meets every number from B
            for (int m = 0; m < TM; m++)
                for (int n = 0; n < TN; n++)
                    threadResults[m * TN + n] += regM[m] * regN[n];
        }
        __syncthreads();
    }

    for (int m = 0; m < TM; m++)
        for (int n = 0; n < TN; n++)
            C[(threadRow * TM + m) * N + threadCol * TN + n] = threadResults[m * TN + n];
}

int main(int argc, char** argv) {
    int S = argc > 1 ? atoi(argv[1]) : 1024;
    if (S < 128 || S % 128 != 0) {
        printf("The size must be a multiple of 128\n");
        return 1;
    }
    int M = S, N = S, K = S;

    // The small example from the board
    float* sA = to_gpu<float>({1, 2, 3, 4});
    float* sB = to_gpu<float>({5, 6, 7, 8});
    float* sC = to_gpu<float>({0, 0, 0, 0});
    gemm_naive<<<1, dim3(32, 32)>>>(sA, sB, sC, 2, 2, 2);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> s = to_cpu(sC, 4);
    printf("Small example: [%.0f %.0f; %.0f %.0f]\n\n", s[0], s[1], s[2], s[3]);
    bool ok = s[0] == 19 && s[1] == 22 && s[2] == 43 && s[3] == 50;

    // The big test
    size_t total = (size_t)M * N;
    std::vector<float> A = random_floats((size_t)M * K), B = random_floats((size_t)K * N), cpu(total, 0.0f);
    for (int i = 0; i < M; i++)
        for (int k = 0; k < K; k++) {
            float a = A[(size_t)i * K + k];
            for (int j = 0; j < N; j++) cpu[(size_t)i * N + j] += a * B[(size_t)k * N + j];
        }
    float *dA = to_gpu(A), *dB = to_gpu(B), *dC = to_gpu(cpu);
    printf("Matrices: %d x %d\n", S, S);

    double t1 = time_ms([&] { gemm_naive<<<dim3(M / 32, N / 32), dim3(32, 32)>>>(dA, dB, dC, M, N, K); });
    ok &= report("1 naive", t1, t1, max_difference(cpu, to_cpu(dC, total)), 1e-2f);
    CUDA_CHECK(cudaMemset(dC, 0, total * sizeof(float)));

    double t2 = time_ms([&] { gemm_remap<<<dim3(M / 32, N / 32), 1024>>>(dA, dB, dC, M, N, K); });
    ok &= report("2 remapped threads", t2, t1, max_difference(cpu, to_cpu(dC, total)), 1e-2f);
    CUDA_CHECK(cudaMemset(dC, 0, total * sizeof(float)));

    double t3 = time_ms([&] { gemm_shared<<<dim3(N / 32, M / 32), 1024>>>(dA, dB, dC, M, N, K); });
    ok &= report("3 shared-memory tiles", t3, t1, max_difference(cpu, to_cpu(dC, total)), 1e-2f);
    CUDA_CHECK(cudaMemset(dC, 0, total * sizeof(float)));

    double t4 = time_ms([&] { gemm_tiles<64, 64, 16, 8, 1, false><<<dim3(N / 64, M / 64), 512>>>(dA, dB, dC, M, N, K); });
    ok &= report("4 1D tiles, 8 x 1", t4, t1, max_difference(cpu, to_cpu(dC, total)), 1e-2f);
    CUDA_CHECK(cudaMemset(dC, 0, total * sizeof(float)));

    double t5 = time_ms([&] { gemm_tiles<128, 128, 8, 8, 8, false><<<dim3(N / 128, M / 128), 256>>>(dA, dB, dC, M, N, K); });
    ok &= report("5 2D tiles, 8 x 8", t5, t1, max_difference(cpu, to_cpu(dC, total)), 1e-2f);
    CUDA_CHECK(cudaMemset(dC, 0, total * sizeof(float)));

    double t6 = time_ms([&] { gemm_tiles<128, 128, 8, 8, 8, true><<<dim3(N / 128, M / 128), 256>>>(dA, dB, dC, M, N, K); });
    ok &= report("6 2D tiles + float4", t6, t1, max_difference(cpu, to_cpu(dC, total)), 1e-2f);

    printf("%s\n", ok ? "PASS: all versions match the CPU" : "MISMATCH");
    return ok ? 0 : 1;
}
