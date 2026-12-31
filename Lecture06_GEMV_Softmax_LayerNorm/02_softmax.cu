// Lecture 06, Demo 2: four versions of softmax
// Build: nvcc -O3 02_softmax.cu -o softmax
// Run:   ./softmax         (or ./softmax 256 512 for other sizes)
#include "reduce.h"

#define MAX_N 1024  // the longest row that fits in our shared memory array

// Version 1: one thread per row, and it reads the row three times
__global__ void softmax_naive(const float* in, float* out, int M, int N) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= M) return;
    const float* x = in + row * N;

    float m = -INFINITY;
    for (int i = 0; i < N; i++) m = fmaxf(m, x[i]);

    float L = 0.0f;
    for (int i = 0; i < N; i++) L += expf(x[i] - m);

    for (int i = 0; i < N; i++) out[row * N + i] = expf(x[i] - m) / L;
}

// Version 2: online softmax finds the maximum and the sum together
__global__ void softmax_online(const float* in, float* out, int M, int N) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= M) return;
    const float* x = in + row * N;

    float m = -INFINITY;
    float L = 0.0f;
    for (int i = 0; i < N; i++) {
        float curr = x[i];
        if (curr > m) {
            L = L * expf(m - curr);
            m = curr;
        }
        L += expf(curr - m);
    }

    for (int i = 0; i < N; i++) out[row * N + i] = expf(x[i] - m) / L;
}

// Version 3: one block per row, and the row lives in shared memory
__global__ void softmax_fused(const float* in, float* out, int M, int N) {
    __shared__ float smem[MAX_N];  // the row
    __shared__ float rmem[32];     // only for the reductions

    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    const float* input_row = in + row * N;
    float* output_row = out + row * N;

    // Read the row from global memory, only once
    for (int i = tid; i < N; i += blockDim.x) smem[i] = input_row[i];
    __syncthreads();

    // The maximum
    float local_max = -INFINITY;
    for (int i = tid; i < N; i += blockDim.x) local_max = fmaxf(local_max, smem[i]);
    blockReduceMax(local_max, rmem);
    float row_max = rmem[0];
    __syncthreads();

    // The sum of the exponentials
    float local_sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) local_sum += expf(smem[i] - row_max);
    blockReduceSum(local_sum, rmem);
    float row_sum = rmem[0];

    // The answer
    for (int i = tid; i < N; i += blockDim.x)
        output_row[i] = expf(smem[i] - row_max) / row_sum;
}

// Version 4: float4 loads and online softmax together, many threads per row
__global__ void softmax_float4(const float* in, float* out, int M, int N) {
    __shared__ float rmem[32];
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    const float4* input_vec = reinterpret_cast<const float4*>(in + row * N);
    float4* output_vec = reinterpret_cast<float4*>(out + row * N);

    // Every thread keeps its own maximum and its own sum
    float local_max = -INFINITY;
    float local_sum = 0.0f;
    for (int i = tid; i < N / 4; i += blockDim.x) {
        float4 elem = input_vec[i];
        float maxval = fmaxf(fmaxf(elem.x, elem.y), fmaxf(elem.z, elem.w));
        if (maxval > local_max) {
            local_sum = local_sum * expf(local_max - maxval);
            local_max = maxval;
        }
        local_sum += expf(elem.x - local_max) + expf(elem.y - local_max) +
                     expf(elem.z - local_max) + expf(elem.w - local_max);
    }

    // The maximum of the whole row
    blockReduceMax(local_max, rmem);
    float row_max = rmem[0];
    __syncthreads();

    // Repair every local sum for the new maximum, then add them all up
    blockReduceSum(local_sum * expf(local_max - row_max), rmem);
    float row_sum = rmem[0];

    for (int i = tid; i < N / 4; i += blockDim.x) {
        float4 elem = input_vec[i];
        elem.x = expf(elem.x - row_max) / row_sum;
        elem.y = expf(elem.y - row_max) / row_sum;
        elem.z = expf(elem.z - row_max) / row_sum;
        elem.w = expf(elem.w - row_max) / row_sum;
        output_vec[i] = elem;
    }
}

int main(int argc, char** argv) {
    int M = argc > 2 ? atoi(argv[1]) : 4096;
    int N = argc > 2 ? atoi(argv[2]) : 1024;
    if (M < 1 || N < 4 || N > MAX_N || N % 4 != 0) {
        printf("N must be a multiple of 4, up to %d\n", MAX_N);
        return 1;
    }

    // The small example from the board
    float* sx = to_gpu<float>({1, 2, 3, 4});
    float* sy = to_gpu<float>({0, 0, 0, 0});
    softmax_fused<<<1, 256>>>(sx, sy, 1, 4);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> s = to_cpu(sy, 4);
    printf("Small example: [%.4f, %.4f, %.4f, %.4f]\n\n", s[0], s[1], s[2], s[3]);
    bool ok = max_difference(s, {0.0321f, 0.0871f, 0.2369f, 0.6439f}) < 1e-4f;

    // The big test
    size_t total = (size_t)M * N;
    std::vector<float> x = random_floats(total), cpu(total);
    for (float& v : x) v *= 20.0f;
    for (int r = 0; r < M; r++) {
        const float* p = &x[(size_t)r * N];
        double m = *std::max_element(p, p + N), L = 0.0;
        for (int i = 0; i < N; i++) L += std::exp(p[i] - m);
        for (int i = 0; i < N; i++) cpu[(size_t)r * N + i] = (float)(std::exp(p[i] - m) / L);
    }
    float *dx = to_gpu(x), *dy = to_gpu(cpu);
    printf("Matrix: %d x %d\n", M, N);

    double t1 = time_ms([&] { softmax_naive<<<CEIL_DIV(M, 256), 256>>>(dx, dy, M, N); });
    ok &= report("1 naive", t1, t1, max_difference(cpu, to_cpu(dy, total)), 1e-4f);
    CUDA_CHECK(cudaMemset(dy, 0, total * sizeof(float)));

    double t2 = time_ms([&] { softmax_online<<<CEIL_DIV(M, 256), 256>>>(dx, dy, M, N); });
    ok &= report("2 online", t2, t1, max_difference(cpu, to_cpu(dy, total)), 1e-4f);
    CUDA_CHECK(cudaMemset(dy, 0, total * sizeof(float)));

    double t3 = time_ms([&] { softmax_fused<<<M, 256>>>(dx, dy, M, N); });
    ok &= report("3 fused, shared memory", t3, t1, max_difference(cpu, to_cpu(dy, total)), 1e-4f);

    CUDA_CHECK(cudaMemset(dy, 0, total * sizeof(float)));

    double t4 = time_ms([&] { softmax_float4<<<M, 256>>>(dx, dy, M, N); });
    ok &= report("4 online + float4", t4, t1, max_difference(cpu, to_cpu(dy, total)), 1e-4f);

    printf("%s\n", ok ? "PASS: all versions match the CPU" : "MISMATCH");
    return ok ? 0 : 1;
}
