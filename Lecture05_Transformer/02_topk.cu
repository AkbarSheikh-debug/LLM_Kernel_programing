// Lecture 05, Demo 2: TopK with insertion sort in CUDA
// Build: nvcc -O3 02_topk.cu -o topk
// Run:   ./topk
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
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

// The answer we trust: sort every row on the CPU
void topk_cpu(const float* input, float* values, int* indices,
              int batch_size, int n, int k) {
    std::vector<int> order(n);
    for (int b = 0; b < batch_size; b++) {
        const float* row = input + b * n;
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [row](int a, int c) { return row[a] > row[c]; });
        for (int j = 0; j < k; j++) {
            values[b * k + j] = row[order[j]];
            indices[b * k + j] = order[j];
        }
    }
}

// One block, with one thread, handles one row
__global__ void topk_kernel(const float* input, float* values, int* indices,
                            int batch_size, int n, int k) {
    int batch_idx = blockIdx.x;

    if (batch_idx < batch_size) {
        const float* input_row = input + batch_idx * n;
        float* values_row = values + batch_idx * k;
        int* indices_row = indices + batch_idx * k;

        for (int i = 0; i < k; i++) {
            values_row[i] = -INFINITY;
            indices_row[i] = -1;
        }

        for (int i = 0; i < n; i++) {
            float val = input_row[i];

            for (int j = 0; j < k; j++) {
                if (val > values_row[j]) {
                    for (int m = k - 1; m > j; m--) {
                        values_row[m] = values_row[m - 1];
                        indices_row[m] = indices_row[m - 1];
                    }
                    values_row[j] = val;
                    indices_row[j] = i;
                    break;
                }
            }
        }
    }
}

// Copy to the GPU, run the kernel, copy the result back
void topk_gpu(const float* h_in, float* h_val, int* h_idx,
              int batch_size, int n, int k) {
    float *d_in, *d_val;
    int* d_idx;
    CUDA_CHECK(cudaMalloc(&d_in, batch_size * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_val, batch_size * k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_idx, batch_size * k * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, batch_size * n * sizeof(float), cudaMemcpyHostToDevice));

    int threads_per_block = 1;
    int num_blocks = batch_size;
    topk_kernel<<<num_blocks, threads_per_block>>>(d_in, d_val, d_idx, batch_size, n, k);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_val, d_val, batch_size * k * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_idx, d_idx, batch_size * k * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_idx));
}

int main() {
    // Test 1: the eight router scores from the board
    float scores[8] = {0.5f, -0.2f, 1.3f, 0.8f, -0.5f, 0.9f, 0.1f, -1.0f};
    float val[2];
    int idx[2];
    topk_gpu(scores, val, idx, 1, 8, 2);
    printf("Values:  [%.1f, %.1f]\n", val[0], val[1]);
    printf("Indices: [%d, %d]\n", idx[0], idx[1]);

    // Test 2: 64 rows of random scores
    int batch = 64, n = 8, k = 2;
    std::vector<float> in(batch * n), cv(batch * k), gv(batch * k);
    std::vector<int> ci(batch * k), gi(batch * k);
    srand(42);
    for (float& v : in) v = rand() / (float)RAND_MAX;

    topk_cpu(in.data(), cv.data(), ci.data(), batch, n, k);
    topk_gpu(in.data(), gv.data(), gi.data(), batch, n, k);

    bool ok = idx[0] == 2 && idx[1] == 5 && cv == gv && ci == gi;
    printf("%s\n", ok ? "PASS: GPU matches CPU" : "MISMATCH");
    return ok ? 0 : 1;
}
