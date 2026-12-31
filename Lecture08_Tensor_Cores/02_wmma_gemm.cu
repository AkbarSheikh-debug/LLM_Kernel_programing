// Lecture 08, Demo 2: CUDA cores, Tensor Cores (WMMA) and cuBLAS
// Inputs are FP16, and all three versions add up in FP32.
// Build: nvcc -O3 02_wmma_gemm.cu -o wmma -lcublas
// Run:   ./wmma            (or ./wmma 1024 for another size)
#include "common.h"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;
typedef __half fp16;

// Version 1: normal CUDA cores, with the 8 x 8 tiles from Lecture 7
__global__ void gemm_cuda_cores(const fp16* A, const fp16* B, float* C, int M, int N, int K) {
    const int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
    __shared__ fp16 As[BM * BK];
    __shared__ fp16 Bs[BK * BN];

    int tid = threadIdx.x;
    int threadRow = tid / (BN / TN);
    int threadCol = tid % (BN / TN);
    A += blockIdx.y * BM * K;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;

    float threadResults[TM * TN] = {0.0f};
    float regM[TM];
    float regN[TN];

    for (int kStart = 0; kStart < K; kStart += BK) {
        for (int i = tid; i < BM * BK; i += blockDim.x)
            As[i] = A[(i / BK) * K + kStart + (i % BK)];
        for (int i = tid; i < BK * BN; i += blockDim.x)
            Bs[i] = B[(kStart + i / BN) * N + (i % BN)];
        __syncthreads();

        for (int dotIdx = 0; dotIdx < BK; dotIdx++) {
            for (int i = 0; i < TM; i++)
                regM[i] = __half2float(As[(threadRow * TM + i) * BK + dotIdx]);
            for (int i = 0; i < TN; i++)
                regN[i] = __half2float(Bs[dotIdx * BN + threadCol * TN + i]);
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

// Version 2: Tensor Cores with WMMA
const int WMMA_M = 16, WMMA_N = 16, WMMA_K = 16;  // one Tensor Core operation
const int WARP_TILE_M = 2, WARP_TILE_N = 4;       // operations in one warp: 2 x 4
const int WMMA_TILE_M = 4, WMMA_TILE_N = 2;       // warps in one block:     4 x 2
const int BM = WMMA_M * WMMA_TILE_M * WARP_TILE_M;  // 16 * 4 * 2 = 128
const int BN = WMMA_N * WMMA_TILE_N * WARP_TILE_N;  // 16 * 2 * 4 = 128
const int BK = WMMA_K;                              // 16

__global__ void gemm_wmma(const fp16* A, const fp16* B, float* C, int M, int N, int K) {
    __shared__ __align__(32) fp16 sA[BM][BK];
    __shared__ __align__(32) fp16 sB[BK][BN];

    int blockRow = blockIdx.y * BM;
    int blockCol = blockIdx.x * BN;

    // 256 threads = 8 warps. Each warp takes a 32 x 64 part of the output.
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int warpRow = (warp_id / WMMA_TILE_N) * (WARP_TILE_M * WMMA_M);
    int warpCol = (warp_id % WMMA_TILE_N) * (WARP_TILE_N * WMMA_N);

    // Every thread loads 8 numbers of A and 8 numbers of B
    int load_smem_a_m = tid / 2;
    int load_smem_a_k = (tid % 2) * 8;
    int load_smem_b_k = tid / 16;
    int load_smem_b_n = (tid % 16) * 8;

    // The results: FP32, and they start at zero
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> C_frag[WARP_TILE_M][WARP_TILE_N];
    for (int i = 0; i < WARP_TILE_M; i++)
        for (int j = 0; j < WARP_TILE_N; j++)
            wmma::fill_fragment(C_frag[i][j], 0.0f);

    for (int kStart = 0; kStart < K; kStart += BK) {
        // Global memory -> shared memory. One int4 is 128 bits, so 8 FP16 numbers.
        const fp16* gmem_a_ptr = A + (blockRow + load_smem_a_m) * K + kStart + load_smem_a_k;
        const fp16* gmem_b_ptr = B + (kStart + load_smem_b_k) * N + blockCol + load_smem_b_n;
        *reinterpret_cast<int4*>(&sA[load_smem_a_m][load_smem_a_k]) = *reinterpret_cast<const int4*>(gmem_a_ptr);
        *reinterpret_cast<int4*>(&sB[load_smem_b_k][load_smem_b_n]) = *reinterpret_cast<const int4*>(gmem_b_ptr);
        __syncthreads();

        // Shared memory -> fragments
        wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, fp16, wmma::row_major> A_frag[WARP_TILE_M];
        wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, fp16, wmma::row_major> B_frag[WARP_TILE_N];
        for (int i = 0; i < WARP_TILE_M; i++)
            wmma::load_matrix_sync(A_frag[i], &sA[warpRow + i * WMMA_M][0], BK);
        for (int j = 0; j < WARP_TILE_N; j++)
            wmma::load_matrix_sync(B_frag[j], &sB[0][warpCol + j * WMMA_N], BN);

        // The Tensor Cores do the work: C = A x B + C
        for (int i = 0; i < WARP_TILE_M; i++)
            for (int j = 0; j < WARP_TILE_N; j++)
                wmma::mma_sync(C_frag[i][j], A_frag[i], B_frag[j], C_frag[i][j]);
        __syncthreads();
    }

    // Fragments -> global memory
    for (int i = 0; i < WARP_TILE_M; i++)
        for (int j = 0; j < WARP_TILE_N; j++)
            wmma::store_matrix_sync(
                &C[(blockRow + warpRow + i * WMMA_M) * N + blockCol + warpCol + j * WMMA_N],
                C_frag[i][j], N, wmma::mem_row_major);
}

// Version 3: NVIDIA's own library
// cuBLAS stores matrices column by column, so we swap A and B.
void gemm_cublas(cublasHandle_t handle, const fp16* A, const fp16* B, float* C, int M, int N, int K) {
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t status = cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
        &alpha, B, CUDA_R_16F, N, A, CUDA_R_16F, K,
        &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS error %d\n", (int)status);
        exit(EXIT_FAILURE);
    }
}

bool show(const char* name, double ms, double first_ms, double flops, float diff) {
    bool ok = diff < 1e-2f;
    printf("%-22s %8.3f ms  %7.1f TFLOPS  %6.1fx  %s\n", name, ms, flops / (ms * 1e-3) / 1e12,
           first_ms / ms, ok ? "PASS" : "MISMATCH");
    return ok;
}

int main(int argc, char** argv) {
    int S = argc > 1 ? atoi(argv[1]) : 4096;
    if (S < 128 || S % 128 != 0) {
        printf("The size must be a multiple of 128\n");
        return 1;
    }
    int M = S, N = S, K = S;

    // Small example: A is full of 1, B is full of 2, and K = 16.
    // Every output number is 16 x (1 x 2) = 32.
    fp16* sA = to_gpu(std::vector<fp16>(128 * 16, __float2half(1.0f)));
    fp16* sB = to_gpu(std::vector<fp16>(16 * 128, __float2half(2.0f)));
    float* sC = to_gpu(std::vector<float>(128 * 128, 0.0f));
    gemm_wmma<<<1, 256>>>(sA, sB, sC, 128, 128, 16);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> s = to_cpu(sC, 128 * 128);
    bool ok = max_difference(s, std::vector<float>(128 * 128, 32.0f)) == 0.0f;
    printf("Small example: every output is %.0f  %s\n\n", s[0], ok ? "PASS" : "MISMATCH");

    // The big test. The CPU checks the first 64 rows.
    std::vector<fp16> A((size_t)M * K), B((size_t)K * N);
    for (fp16& v : A) v = __float2half(rand() / (float)RAND_MAX - 0.5f);
    for (fp16& v : B) v = __float2half(rand() / (float)RAND_MAX - 0.5f);
    const int rows = 64;
    std::vector<float> cpu((size_t)rows * N, 0.0f), Bf(N);
    for (int k = 0; k < K; k++) {
        for (int j = 0; j < N; j++) Bf[j] = __half2float(B[(size_t)k * N + j]);
        for (int i = 0; i < rows; i++) {
            float a = __half2float(A[(size_t)i * K + k]);
            for (int j = 0; j < N; j++) cpu[(size_t)i * N + j] += a * Bf[j];
        }
    }

    size_t total = (size_t)M * N;
    fp16 *dA = to_gpu(A), *dB = to_gpu(B);
    float* dC = to_gpu(std::vector<float>(total, 0.0f));
    double flops = 2.0 * M * N * K;
    printf("Matrices: %d x %d, FP16 in, FP32 sum\n", S, S);

    double t1 = time_ms([&] { gemm_cuda_cores<<<dim3(N / 128, M / 128), 256>>>(dA, dB, dC, M, N, K); });
    std::vector<float> ref = to_cpu(dC, total);
    ok &= show("1 CUDA cores", t1, t1, flops, max_difference(cpu, to_cpu(dC, cpu.size())));
    CUDA_CHECK(cudaMemset(dC, 0, total * sizeof(float)));

    double t2 = time_ms([&] { gemm_wmma<<<dim3(N / 128, M / 128), 256>>>(dA, dB, dC, M, N, K); });
    ok &= show("2 Tensor Cores, WMMA", t2, t1, flops, max_difference(ref, to_cpu(dC, total)));
    CUDA_CHECK(cudaMemset(dC, 0, total * sizeof(float)));

    cublasHandle_t handle;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS could not start\n");
        return 1;
    }
    double t3 = time_ms([&] { gemm_cublas(handle, dA, dB, dC, M, N, K); });
    ok &= show("3 cuBLAS", t3, t1, flops, max_difference(ref, to_cpu(dC, total)));
    cublasDestroy(handle);

    printf("%s\n", ok ? "PASS: all versions give the same answer" : "MISMATCH");
    return ok ? 0 : 1;
}
