// Lecture 06, Demo 3: three versions of LayerNorm
// Build: nvcc -O3 03_layernorm.cu -o layernorm
// Run:   ./layernorm       (or ./layernorm 256 512 for other sizes)
#include "reduce.h"

#define WARP_SIZE 32
#define MAX_C 4096  // the longest row that fits in our shared memory array

// Version 1: one thread per row, and it reads the row three times
__global__ void layernorm_naive(const float* inp, float* out, const float* weight,
                                const float* bias, int M, int C) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= M) return;
    const float* x = inp + idx * C;
    float* o = out + idx * C;

    float m = 0.0f;
    for (int i = 0; i < C; i++) m += x[i];
    m = m / C;

    float v = 0.0f;
    for (int i = 0; i < C; i++) {
        float diff = x[i] - m;
        v += diff * diff;
    }
    v = v / C;

    float s = 1.0f / sqrtf(v + 1e-5f);
    for (int i = 0; i < C; i++)
        o[i] = s * (x[i] - m) * weight[i] + bias[i];
}

// Version 2: one warp per row
__global__ void layernorm_warp(const float* inp, float* out, const float* weight,
                               const float* bias, int M, int C) {
    int warps_per_block = blockDim.x / WARP_SIZE;
    int idx = blockIdx.x * warps_per_block + threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    if (idx >= M) return;
    const float* x = inp + idx * C;
    float* o = out + idx * C;

    // Mean
    float sum = 0.0f;
    for (int i = lane_id; i < C; i += WARP_SIZE) sum += x[i];
    sum = warpReduceSum(sum);
    float m = __shfl_sync(0xffffffff, sum, 0) / C;

    // Variance
    sum = 0.0f;
    for (int i = lane_id; i < C; i += WARP_SIZE) {
        float diff = x[i] - m;
        sum += diff * diff;
    }
    sum = warpReduceSum(sum);
    float s = rsqrtf(__shfl_sync(0xffffffff, sum, 0) / C + 1e-5f);

    // Normalize, scale and shift
    for (int i = lane_id; i < C; i += WARP_SIZE)
        o[i] = s * (x[i] - m) * weight[i] + bias[i];
}

// Version 3: one block per row, and the row lives in shared memory
__global__ void layernorm_fused(const float* inp, float* out, const float* weight,
                                const float* bias, int M, int C) {
    __shared__ float smem[MAX_C];  // the row
    __shared__ float rmem[32];     // only for the reductions

    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    const float* x = inp + row * C;
    float* o = out + row * C;

    // Read the row from global memory, only once
    for (int i = tid; i < C; i += blockDim.x) smem[i] = x[i];
    __syncthreads();

    // Mean
    float local_sum = 0.0f;
    for (int i = tid; i < C; i += blockDim.x) local_sum += smem[i];
    blockReduceSum(local_sum, rmem);
    float mean = rmem[0] / C;
    __syncthreads();

    // Variance
    local_sum = 0.0f;
    for (int i = tid; i < C; i += blockDim.x) {
        float diff = smem[i] - mean;
        local_sum += diff * diff;
    }
    blockReduceSum(local_sum, rmem);
    float s = rsqrtf(rmem[0] / C + 1e-5f);

    // Normalize, then scale and shift
    for (int i = tid; i < C; i += blockDim.x)
        o[i] = s * (smem[i] - mean) * weight[i] + bias[i];
}

int main(int argc, char** argv) {
    int M = argc > 2 ? atoi(argv[1]) : 4096;
    int C = argc > 2 ? atoi(argv[2]) : 768;
    if (M < 1 || C < 1 || C > MAX_C) {
        printf("The row length must be between 1 and %d\n", MAX_C);
        return 1;
    }

    // The small example from the board, with gamma = 1 and beta = 0
    float* sx = to_gpu<float>({1, 2, 3, 4});
    float* sy = to_gpu<float>({0, 0, 0, 0});
    float* sg = to_gpu<float>({1, 1, 1, 1});
    float* sb = to_gpu<float>({0, 0, 0, 0});
    layernorm_warp<<<1, 32>>>(sx, sy, sg, sb, 1, 4);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> s = to_cpu(sy, 4);
    printf("Small example: [%.3f, %.3f, %.3f, %.3f]\n\n", s[0], s[1], s[2], s[3]);
    bool ok = max_difference(s, {-1.342f, -0.447f, 0.447f, 1.342f}) < 1e-3f;

    // The big test
    size_t total = (size_t)M * C;
    std::vector<float> x = random_floats(total), g = random_floats(C), b = random_floats(C), cpu(total);
    for (int r = 0; r < M; r++) {
        const float* p = &x[(size_t)r * C];
        double m = 0.0, v = 0.0;
        for (int i = 0; i < C; i++) m += p[i];
        m /= C;
        for (int i = 0; i < C; i++) v += (p[i] - m) * (p[i] - m);
        v /= C;
        for (int i = 0; i < C; i++)
            cpu[(size_t)r * C + i] = (float)((p[i] - m) / std::sqrt(v + 1e-5) * g[i] + b[i]);
    }
    float *dx = to_gpu(x), *dg = to_gpu(g), *db = to_gpu(b), *dy = to_gpu(cpu);
    printf("Matrix: %d x %d\n", M, C);

    double t1 = time_ms([&] { layernorm_naive<<<CEIL_DIV(M, 256), 256>>>(dx, dy, dg, db, M, C); });
    ok &= report("1 naive", t1, t1, max_difference(cpu, to_cpu(dy, total)), 1e-3f);
    CUDA_CHECK(cudaMemset(dy, 0, total * sizeof(float)));

    double t2 = time_ms([&] { layernorm_warp<<<CEIL_DIV(M, 4), 128>>>(dx, dy, dg, db, M, C); });
    ok &= report("2 one warp per row", t2, t1, max_difference(cpu, to_cpu(dy, total)), 1e-3f);

    CUDA_CHECK(cudaMemset(dy, 0, total * sizeof(float)));

    double t3 = time_ms([&] { layernorm_fused<<<M, 128>>>(dx, dy, dg, db, M, C); });
    ok &= report("3 fused, shared memory", t3, t1, max_difference(cpu, to_cpu(dy, total)), 1e-3f);

    printf("%s\n", ok ? "PASS: all versions match the CPU" : "MISMATCH");
    return ok ? 0 : 1;
}
