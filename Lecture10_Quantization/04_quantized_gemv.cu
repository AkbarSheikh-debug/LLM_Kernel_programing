// Lecture 10, Demo 4: matrix x vector with FP32, INT8 and INT4 weights
// Build: nvcc -O3 04_quantized_gemv.cu -o qgemv
// Run:   ./qgemv          (or ./qgemv 4096 for a smaller matrix)
#include "reduce.h"
#include <cstdint>

const int GROUP = 128;  // INT4: one scale for every 128 weights

// y = W @ x. One block calculates one output number.
// Every thread takes 8 weights at a time, in all three versions.

// FP32: 8 weights = 32 bytes
__global__ void gemv_fp32(const float* W, const float* x, float* y, int M, int N) {
    __shared__ float smem[32];
    const float* row = W + (size_t)blockIdx.x * N;

    float sum = 0.0f;
    for (int c = threadIdx.x * 8; c < N; c += blockDim.x * 8) {
        const float4* w4 = reinterpret_cast<const float4*>(row + c);
        const float4* x4 = reinterpret_cast<const float4*>(x + c);
        for (int i = 0; i < 2; i++) {
            float4 w = w4[i], v = x4[i];
            sum += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
        }
    }
    blockReduceSum(sum, smem);
    if (threadIdx.x == 0) y[blockIdx.x] = smem[0];
}

// INT8: 8 weights = 8 bytes. One scale for every row.
__global__ void gemv_int8(const int8_t* W, const float* scales, const float* x, float* y, int M, int N) {
    __shared__ float smem[32];
    const int8_t* row = W + (size_t)blockIdx.x * N;

    float sum = 0.0f;
    for (int c = threadIdx.x * 8; c < N; c += blockDim.x * 8) {
        uint64_t packed = *reinterpret_cast<const uint64_t*>(row + c);
        const float4* x4 = reinterpret_cast<const float4*>(x + c);
        for (int i = 0; i < 2; i++) {
            float4 v = x4[i];
            sum += (int8_t)(packed)       * v.x + (int8_t)(packed >> 8)  * v.y +
                   (int8_t)(packed >> 16) * v.z + (int8_t)(packed >> 24) * v.w;
            packed >>= 32;
        }
    }
    blockReduceSum(sum, smem);
    if (threadIdx.x == 0) y[blockIdx.x] = smem[0] * scales[blockIdx.x];
}

// Take one 4-bit number out of 32 bits, and keep its sign
__device__ __forceinline__ float get_int4(uint32_t packed, int i) {
    int q = (packed >> (4 * i)) & 0xF;
    return (float)(q & 0x8 ? q - 16 : q);
}

// INT4: 8 weights = 4 bytes. One scale for every group.
__global__ void gemv_int4(const uint32_t* W, const float* scales, const float* x, float* y, int M, int N) {
    __shared__ float smem[32];
    const uint32_t* row = W + (size_t)blockIdx.x * (N / 8);
    const float* row_scales = scales + (size_t)blockIdx.x * (N / GROUP);

    float sum = 0.0f;
    for (int c = threadIdx.x * 8; c < N; c += blockDim.x * 8) {
        uint32_t packed = row[c / 8];
        const float4* x4 = reinterpret_cast<const float4*>(x + c);
        float part = 0.0f;
        for (int i = 0; i < 2; i++) {
            float4 v = x4[i];
            part += get_int4(packed, 4 * i)     * v.x + get_int4(packed, 4 * i + 1) * v.y +
                    get_int4(packed, 4 * i + 2) * v.z + get_int4(packed, 4 * i + 3) * v.w;
        }
        sum += part * row_scales[c / GROUP];
    }
    blockReduceSum(sum, smem);
    if (threadIdx.x == 0) y[blockIdx.x] = smem[0];
}

int main(int argc, char** argv) {
    int M = argc > 1 ? atoi(argv[1]) : 8192;
    if (M < GROUP || M % GROUP != 0) {
        printf("The size must be a multiple of %d\n", GROUP);
        return 1;
    }
    int N = M;
    size_t total = (size_t)M * N;
    std::vector<float> W = random_floats(total), x = random_floats(N);

    // Quantize on the CPU: INT8 with one scale per row, INT4 with one scale per group
    std::vector<int8_t> W8(total);
    std::vector<float> s8(M);
    std::vector<uint32_t> W4(total / 8, 0);
    std::vector<float> s4(total / GROUP);
    for (int r = 0; r < M; r++) {
        const float* row = &W[(size_t)r * N];
        float big = 1e-12f;
        for (int c = 0; c < N; c++) big = std::max(big, std::fabs(row[c]));
        s8[r] = big / 127.0f;
        for (int c = 0; c < N; c++) W8[(size_t)r * N + c] = (int8_t)std::round(row[c] / s8[r]);

        for (int g = 0; g < N / GROUP; g++) {
            float gbig = 1e-12f;
            for (int i = 0; i < GROUP; i++) gbig = std::max(gbig, std::fabs(row[g * GROUP + i]));
            float scale = gbig / 7.0f;
            s4[(size_t)r * (N / GROUP) + g] = scale;
            for (int i = 0; i < GROUP; i++) {
                size_t k = (size_t)r * N + g * GROUP + i;
                int q = (int)std::round(W[k] / scale);
                W4[k / 8] |= (uint32_t)(q & 0xF) << (4 * (k % 8));
            }
        }
    }

    // The exact answers, calculated on the CPU
    std::vector<float> yf(M), y8(M), y4(M);
    for (int r = 0; r < M; r++) {
        double f = 0, a = 0, b = 0;
        for (int c = 0; c < N; c++) {
            size_t k = (size_t)r * N + c;
            int q = (W4[k / 8] >> (4 * (k % 8))) & 0xF;
            f += (double)W[k] * x[c];
            a += (double)W8[k] * s8[r] * x[c];
            b += (double)(q & 8 ? q - 16 : q) * s4[k / GROUP] * x[c];
        }
        yf[r] = f, y8[r] = a, y4[r] = b;
    }

    float *dW = to_gpu(W), *dx = to_gpu(x), *dy = to_gpu(std::vector<float>(M));
    int8_t* dW8 = to_gpu(W8);
    uint32_t* dW4 = to_gpu(W4);
    float *ds8 = to_gpu(s8), *ds4 = to_gpu(s4);

    double size = 0.0;
    for (float v : yf) size += std::fabs(v);
    auto error = [&](const std::vector<float>& y) {  // how far from the FP32 answer, in percent
        double d = 0.0;
        for (int r = 0; r < M; r++) d += std::fabs(y[r] - yf[r]);
        return 100.0 * d / size;
    };

    printf("Matrix: %d x %d\n\n", M, N);
    bool ok = true;
    double t1 = time_ms([&] { gemv_fp32<<<M, 256>>>(dW, dx, dy, M, N); });
    std::vector<float> y = to_cpu(dy, M);
    ok &= report("1 FP32", t1, t1, max_difference(yf, y), 1e-2f);
    printf("   weights %8.1f MB\n", total * 4.0 / 1e6);

    double t2 = time_ms([&] { gemv_int8<<<M, 256>>>(dW8, ds8, dx, dy, M, N); });
    y = to_cpu(dy, M);
    ok &= report("2 INT8, scale per row", t2, t1, max_difference(y8, y), 1e-2f);
    printf("   weights %8.1f MB   average change of the output: %.2f%%\n", (total + M * 4.0) / 1e6, error(y));

    double t3 = time_ms([&] { gemv_int4<<<M, 256>>>(dW4, ds4, dx, dy, M, N); });
    y = to_cpu(dy, M);
    ok &= report("3 INT4, groups of 128", t3, t1, max_difference(y4, y), 1e-2f);
    printf("   weights %8.1f MB   average change of the output: %.2f%%\n", (total / 2.0 + s4.size() * 4.0) / 1e6, error(y));

    printf("\n%s\n", ok ? "PASS: every kernel gives the answer of its own weights" : "MISMATCH");
    return ok ? 0 : 1;
}
