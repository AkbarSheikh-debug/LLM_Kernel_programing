// Lecture 11, Demo 4: tensor parallelism, two ways to split a matrix
// Build: nvcc -O3 04_tensor_parallel.cu -o tensor_parallel
// Run:   ./tensor_parallel
//
// Works with one GPU too: then one card plays all four GPUs.
#include "common.h"

const int PARTS = 4;

// Y = X @ W. One thread calculates one output number.
__global__ void gemm(const float* X, const float* W, float* Y, int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++)
            sum += X[row * K + k] * W[k * N + col];
        Y[row * N + col] = sum;
    }
}

// Cut some columns out of a matrix
std::vector<float> take_columns(const std::vector<float>& A, int rows, int cols, int first, int count) {
    std::vector<float> part((size_t)rows * count);
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < count; c++) part[(size_t)r * count + c] = A[(size_t)r * cols + first + c];
    return part;
}

// Calculate X @ W on one GPU
std::vector<float> gemm_on_gpu(int gpu, const std::vector<float>& X, const std::vector<float>& W, int M, int K, int N) {
    CUDA_CHECK(cudaSetDevice(gpu));
    float *dX = to_gpu(X), *dW = to_gpu(W), *dY = to_gpu(std::vector<float>((size_t)M * N));
    gemm<<<dim3(CEIL_DIV(N, 16), CEIL_DIV(M, 16)), dim3(16, 16)>>>(dX, dW, dY, M, K, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> Y = to_cpu(dY, (size_t)M * N);
    CUDA_CHECK(cudaFree(dX));
    CUDA_CHECK(cudaFree(dW));
    CUDA_CHECK(cudaFree(dY));
    return Y;
}

// Way 1: every GPU gets some columns of W. The outputs are put side by side.
std::vector<float> split_columns(int gpus, const std::vector<float>& X, const std::vector<float>& W, int M, int K, int N) {
    int n = N / PARTS;
    std::vector<float> Y((size_t)M * N);
    for (int p = 0; p < PARTS; p++) {
        std::vector<float> W_part = take_columns(W, K, N, p * n, n);
        std::vector<float> Y_part = gemm_on_gpu(p % gpus, X, W_part, M, K, n);
        for (int r = 0; r < M; r++)
            for (int c = 0; c < n; c++) Y[(size_t)r * N + p * n + c] = Y_part[(size_t)r * n + c];
    }
    return Y;
}

// Way 2: every GPU gets some rows of W. The outputs are added up.
std::vector<float> split_rows(int gpus, const std::vector<float>& X, const std::vector<float>& W, int M, int K, int N) {
    int k = K / PARTS;
    std::vector<float> Y((size_t)M * N, 0.0f);
    for (int p = 0; p < PARTS; p++) {
        std::vector<float> X_part = take_columns(X, M, K, p * k, k);
        std::vector<float> W_part(W.begin() + (size_t)p * k * N, W.begin() + (size_t)(p + 1) * k * N);
        std::vector<float> Y_part = gemm_on_gpu(p % gpus, X_part, W_part, M, k, N);
        for (size_t i = 0; i < Y.size(); i++) Y[i] += Y_part[i];
    }
    return Y;
}

int main(int argc, char** argv) {
    int gpus = 0;
    CUDA_CHECK(cudaGetDeviceCount(&gpus));
    printf("Real GPUs in this computer: %d, parts: %d\n", gpus, PARTS);
    if (gpus < PARTS) printf("Some GPUs play more than one part, so this demo shows the idea, not the speed.\n");

    // Small example from the board
    std::vector<float> x = {2, 3}, w = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<float> left = gemm_on_gpu(0, x, take_columns(w, 2, 4, 0, 2), 1, 2, 2);
    std::vector<float> right = gemm_on_gpu(1 % gpus, x, take_columns(w, 2, 4, 2, 2), 1, 2, 2);
    printf("\nSmall example: GPU 0 = [%.0f, %.0f]   GPU 1 = [%.0f, %.0f]\n", left[0], left[1], right[0], right[1]);
    bool ok = left[0] == 17 && left[1] == 22 && right[0] == 27 && right[1] == 32;

    int size = argc > 1 ? atoi(argv[1]) : 1024;
    if (size < PARTS || size % PARTS != 0) {
        printf("The size must be a multiple of %d\n", PARTS);
        return 1;
    }
    size_t total = (size_t)size * size;
    std::vector<float> X = random_floats(total), W = random_floats(total);
    std::vector<float> Y = gemm_on_gpu(0, X, W, size, size, size);
    float d1 = max_difference(Y, split_columns(gpus, X, W, size, size, size));
    float d2 = max_difference(Y, split_rows(gpus, X, W, size, size, size));

    printf("\nMatrices: %d x %d\n", size, size);
    printf("Weights on one GPU: %.2f MB,  with 4 parts: %.2f MB for each GPU\n", total * 4 / 1e6, total * 4 / 1e6 / PARTS);
    printf("Split the columns, put the outputs side by side:  %s\n", d1 < 1e-3f ? "PASS" : "MISMATCH");
    printf("Split the rows, add the outputs:                  %s\n", d2 < 1e-3f ? "PASS" : "MISMATCH");
    ok &= d1 < 1e-3f && d2 < 1e-3f;
    printf("%s\n", ok ? "PASS: both ways give the same answer as one GPU" : "MISMATCH");
    return ok ? 0 : 1;
}
