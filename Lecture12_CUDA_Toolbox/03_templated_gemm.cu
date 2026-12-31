// Lecture 12, Demo 3: one GEMM kernel, many tile sizes
// Build: nvcc -O3 03_templated_gemm.cu -o templated_gemm
// Run:   ./templated_gemm
#include "cuda_utils.h"

template <typename T, int TILE>
__global__ void gemm_tiled(const T* A, const T* B, T* C, int M, int N, int K) {
    static_assert(TILE * TILE <= 1024, "A block can not have more than 1024 threads");

    __shared__ T As[TILE][TILE];
    __shared__ T Bs[TILE][TILE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    T sum = 0;
    for (int t = 0; t < (K + TILE - 1) / TILE; t++) {
        // Load one tile of A and one tile of B. Outside of the matrix, we take zero.
        int kA = t * TILE + tx;
        int kB = t * TILE + ty;
        As[ty][tx] = (row < M && kA < K) ? A[row * K + kA] : (T)0;
        Bs[ty][tx] = (kB < K && col < N) ? B[kB * N + col] : (T)0;
        __syncthreads();  // wait until the tiles are complete

#pragma unroll
        for (int k = 0; k < TILE; k++)
            sum += As[ty][k] * Bs[k][tx];
        __syncthreads();  // wait before we overwrite the tiles
    }

    if (row < M && col < N)
        C[row * N + col] = sum;
}

template <typename T, int TILE>
bool run(const char* name, const std::vector<T>& hA, const std::vector<T>& hB,
         const std::vector<T>& expected, int M, int N, int K, double tolerance) {
    GpuArray<T> A(hA), B(hB), C(expected.size());
    KernelConfig cfg = KernelConfig::make_2d(M, N, TILE);

    float ms = average_ms([&] {
        gemm_tiled<T, TILE><<<cfg.blocks, cfg.threads>>>(A.get(), B.get(), C.get(), M, N, K);
    });

    double gflops = 2.0 * M * N * K / (ms * 1e6);
    char line[128];
    snprintf(line, sizeof(line), "%-16s %8.3f ms   %8.1f GFLOPS  ", name, ms, gflops);
    return verify(line, expected, C.to_cpu(), tolerance);
}

template <typename T>
std::vector<T> cpu_gemm(const std::vector<T>& A, const std::vector<T>& B, int M, int N, int K) {
    std::vector<double> sum((size_t)M * N, 0.0);
    for (int r = 0; r < M; r++)
        for (int k = 0; k < K; k++)
            for (int c = 0; c < N; c++)
                sum[(size_t)r * N + c] += (double)A[(size_t)r * K + k] * B[(size_t)k * N + c];
    return std::vector<T>(sum.begin(), sum.end());
}

int main() {
    // These sizes are not multiples of 32, to test the padding too
    const int M = 1000, N = 900, K = 1100;
    printf("A: %d x %d,  B: %d x %d\n\n", M, K, K, N);

    std::vector<float> A((size_t)M * K), B((size_t)K * N);
    for (float& x : A) x = rand() / (float)RAND_MAX - 0.5f;
    for (float& x : B) x = rand() / (float)RAND_MAX - 0.5f;
    std::vector<float> C = cpu_gemm(A, B, M, N, K);

    bool ok = true;
    ok &= run<float, 8>("float, tile 8", A, B, C, M, N, K, 1e-3);
    ok &= run<float, 16>("float, tile 16", A, B, C, M, N, K, 1e-3);
    ok &= run<float, 32>("float, tile 32", A, B, C, M, N, K, 1e-3);

    std::vector<double> Ad(A.begin(), A.end()), Bd(B.begin(), B.end());
    std::vector<double> Cd = cpu_gemm(Ad, Bd, M, N, K);
    ok &= run<double, 16>("double, tile 16", Ad, Bd, Cd, M, N, K, 1e-9);

    printf("\n%s\n", ok ? "PASS: all versions give the same answer" : "FAIL");
    return ok ? 0 : 1;
}
