// Lecture 07, Demo 1: three versions of Top-K
// Build: nvcc -O3 01_topk.cu -o topk
// Run:   ./topk            (or ./topk 32 1024 8 for rows, N and K)
#include "common.h"

#define MAX_N 4096
#define MAX_K 32

struct ValueIndex {
    float value;
    int index;
};

// Version 1: one thread searches the whole row K times
__global__ void topk_naive(const float* in, float* values, int* indices, int N, int K) {
    __shared__ bool selected[MAX_N];
    int row = blockIdx.x;
    const float* input = in + row * N;

    for (int i = 0; i < N; i++) selected[i] = false;

    for (int k = 0; k < K; k++) {
        ValueIndex best = {-INFINITY, -1};
        for (int i = 0; i < N; i++)
            if (!selected[i] && input[i] > best.value) best = {input[i], i};

        selected[best.index] = true;
        values[row * K + k] = best.value;
        indices[row * K + k] = best.index;
    }
}

// Push the value at position i down until the smallest value is on top again
__device__ void heapify_down(ValueIndex* heap, int i, int K) {
    while (true) {
        int smallest = i;
        int left = 2 * i + 1;
        int right = 2 * i + 2;
        if (left < K && heap[left].value < heap[smallest].value) smallest = left;
        if (right < K && heap[right].value < heap[smallest].value) smallest = right;
        if (smallest == i) return;

        ValueIndex tmp = heap[i];
        heap[i] = heap[smallest];
        heap[smallest] = tmp;
        i = smallest;
    }
}

// Version 2: one thread keeps the best K values in a min-heap
__global__ void topk_heap(const float* in, float* values, int* indices, int N, int K) {
    __shared__ ValueIndex heap[MAX_K];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* input = in + row * N;

    // The first K values go into the heap
    if (tid < K) heap[tid] = {input[tid], tid};
    __syncthreads();

    if (tid == 0) {
        for (int i = K / 2 - 1; i >= 0; i--) heapify_down(heap, i, K);

        // A new value enters only if it beats the smallest one
        for (int i = K; i < N; i++) {
            if (input[i] > heap[0].value) {
                heap[0] = {input[i], i};
                heapify_down(heap, 0, K);
            }
        }
    }
    __syncthreads();

    if (tid < K) {
        values[row * K + tid] = heap[tid].value;
        indices[row * K + tid] = heap[tid].index;
    }
}

// The biggest value in one warp, together with its position
__device__ __forceinline__ ValueIndex warpReduceMaxIdx(ValueIndex val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        ValueIndex other;
        other.value = __shfl_down_sync(0xffffffff, val.value, offset);
        other.index = __shfl_down_sync(0xffffffff, val.index, offset);
        if (other.value > val.value) val = other;
    }
    return val;
}

// The biggest value in the whole block, together with its position
__device__ __forceinline__ ValueIndex blockReduceMaxIdx(ValueIndex val, ValueIndex* smem) {
    int tid = threadIdx.x;

    val = warpReduceMaxIdx(val);
    if (tid % 32 == 0) smem[tid / 32] = val;
    __syncthreads();

    if (tid / 32 == 0) {
        val = {-INFINITY, -1};
        if (tid < blockDim.x / 32) val = smem[tid];
        val = warpReduceMaxIdx(val);
    }
    return val;  // only thread 0 has the final answer
}

// Version 3: all threads of a block search together
__global__ void topk_parallel(const float* in, float* values, int* indices, int N, int K) {
    __shared__ bool selected[MAX_N];
    __shared__ ValueIndex reduce_smem[32];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* input = in + row * N;

    for (int i = tid; i < N; i += blockDim.x) selected[i] = false;
    __syncthreads();

    for (int k = 0; k < K; k++) {
        ValueIndex local = {-INFINITY, -1};
        for (int i = tid; i < N; i += blockDim.x)
            if (!selected[i] && input[i] > local.value) local = {input[i], i};

        ValueIndex best = blockReduceMaxIdx(local, reduce_smem);

        if (tid == 0) {
            selected[best.index] = true;
            values[row * K + k] = best.value;
            indices[row * K + k] = best.index;
        }
        __syncthreads();
    }
}

// Compare with a full sort on the CPU. Order inside the K values does not matter.
float check(const std::vector<float>& x, const std::vector<float>& sorted, const float* d_val,
            const int* d_idx, int M, int N, int K) {
    std::vector<float> v = to_cpu(d_val, (size_t)M * K);
    std::vector<int> id = to_cpu(d_idx, (size_t)M * K);
    for (int r = 0; r < M; r++) {
        for (int k = 0; k < K; k++) {
            int i = id[r * K + k];
            if (i < 0 || i >= N || x[(size_t)r * N + i] != v[r * K + k]) return 1.0f;
        }
        std::sort(&v[r * K], &v[r * K] + K, [](float a, float b) { return a > b; });
    }
    return max_difference(sorted, v);
}

int main(int argc, char** argv) {
    int M = argc > 3 ? atoi(argv[1]) : 256;
    int N = argc > 3 ? atoi(argv[2]) : 4096;
    int K = argc > 3 ? atoi(argv[3]) : 32;
    if (M < 1 || N > MAX_N || K < 1 || K > MAX_K || K > N) {
        printf("Use N up to %d and K up to %d\n", MAX_N, MAX_K);
        return 1;
    }

    // The small example from the board
    float* sx = to_gpu<float>({10, 50, 20, 80, 30, 60, 40});
    float* sv = to_gpu<float>({0, 0, 0});
    int* si = to_gpu<int>({0, 0, 0});
    topk_parallel<<<1, 256>>>(sx, sv, si, 7, 3);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> s = to_cpu(sv, 3);
    std::vector<int> p = to_cpu(si, 3);
    printf("Values:    [%.0f, %.0f, %.0f]\n", s[0], s[1], s[2]);
    printf("Positions: [%d, %d, %d]\n\n", p[0], p[1], p[2]);
    bool ok = s[0] == 80 && s[1] == 60 && s[2] == 50 && p[0] == 3 && p[1] == 5 && p[2] == 1;

    // The big test
    std::vector<float> x = random_floats((size_t)M * N), sorted((size_t)M * K);
    for (int r = 0; r < M; r++) {
        std::vector<float> row(&x[(size_t)r * N], &x[(size_t)r * N] + N);
        std::sort(row.begin(), row.end(), [](float a, float b) { return a > b; });
        std::copy(row.begin(), row.begin() + K, &sorted[(size_t)r * K]);
    }
    float *dx = to_gpu(x), *dv = to_gpu(sorted);
    int* di = to_gpu(std::vector<int>((size_t)M * K, -1));
    printf("%d rows, N = %d, K = %d\n", M, N, K);

    double t1 = time_ms([&] { topk_naive<<<M, 1>>>(dx, dv, di, N, K); });
    ok &= report("1 naive selection", t1, t1, check(x, sorted, dv, di, M, N, K), 1e-6f);
    CUDA_CHECK(cudaMemset(di, 0xff, (size_t)M * K * sizeof(int)));

    double t2 = time_ms([&] { topk_heap<<<M, 32>>>(dx, dv, di, N, K); });
    ok &= report("2 min-heap", t2, t1, check(x, sorted, dv, di, M, N, K), 1e-6f);
    CUDA_CHECK(cudaMemset(di, 0xff, (size_t)M * K * sizeof(int)));

    double t3 = time_ms([&] { topk_parallel<<<M, 256>>>(dx, dv, di, N, K); });
    ok &= report("3 parallel search", t3, t1, check(x, sorted, dv, di, M, N, K), 1e-6f);

    printf("%s\n", ok ? "PASS: all versions match the CPU" : "MISMATCH");
    return ok ? 0 : 1;
}
