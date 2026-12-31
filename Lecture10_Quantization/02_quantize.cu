// Lecture 10, Demo 2: quantization kernels for INT8, UINT8 and INT4
// Build: nvcc -O3 02_quantize.cu -o quantize
// Run:   ./quantize
#include "common.h"
#include <cstdint>

// ---------------------------------------------------------------
// INT8, symmetric: one scale for all the numbers
// ---------------------------------------------------------------
__global__ void quantize_int8(const float* input, int8_t* output, float scale, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float scaled = input[idx] / scale;
    scaled = fmaxf(fminf(scaled, 127.0f), -127.0f);
    output[idx] = (int8_t)roundf(scaled);
}

__global__ void dequantize_int8(const int8_t* input, float* output, float scale, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    output[idx] = (float)input[idx] * scale;
}

// ---------------------------------------------------------------
// UINT8, asymmetric: a scale and a zero-point
// ---------------------------------------------------------------
__global__ void quantize_uint8(const float* input, uint8_t* output, float scale, int zero_point, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float scaled = roundf(input[idx] / scale) + zero_point;
    output[idx] = (uint8_t)fmaxf(fminf(scaled, 255.0f), 0.0f);
}

__global__ void dequantize_uint8(const uint8_t* input, float* output, float scale, int zero_point, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    output[idx] = ((float)input[idx] - zero_point) * scale;
}

// ---------------------------------------------------------------
// INT4, group-wise: one scale for every 128 numbers
// ---------------------------------------------------------------
const int GROUP = 128;

// One block of 128 threads finds the scale of one group
__global__ void find_group_scales(const float* input, float* scales, int size) {
    __shared__ float values[GROUP];
    int tid = threadIdx.x;
    int idx = blockIdx.x * GROUP + tid;

    values[tid] = idx < size ? fabsf(input[idx]) : 0.0f;
    __syncthreads();

    // The maximum of 128 numbers, in seven steps
    for (int step = GROUP / 2; step > 0; step /= 2) {
        if (tid < step) values[tid] = fmaxf(values[tid], values[tid + step]);
        __syncthreads();
    }

    // If a group has only zeros, any scale is fine. We take 1.
    if (tid == 0) scales[blockIdx.x] = values[0] > 0.0f ? values[0] / 7.0f : 1.0f;
}

__device__ int to_int4(float x, float scale) {
    return (int)fmaxf(fminf(roundf(x / scale), 7.0f), -7.0f);
}

// One thread makes one byte, and one byte holds two numbers
__global__ void quantize_int4(const float* input, uint8_t* output, const float* scales, int size) {
    int byte_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = byte_idx * 2;
    if (idx >= size) return;

    float scale = scales[idx / GROUP];
    int quant1 = to_int4(input[idx], scale);
    int quant2 = idx + 1 < size ? to_int4(input[idx + 1], scale) : 0;
    output[byte_idx] = (uint8_t)(((quant1 & 0xF) << 4) | (quant2 & 0xF));
}

__global__ void dequantize_int4(const uint8_t* input, float* output, const float* scales, int size) {
    int byte_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = byte_idx * 2;
    if (idx >= size) return;

    uint8_t packed = input[byte_idx];
    int quant1 = (packed >> 4) & 0xF;
    int quant2 = packed & 0xF;
    if (quant1 & 0x8) quant1 -= 16;  // keep the sign
    if (quant2 & 0x8) quant2 -= 16;

    float scale = scales[idx / GROUP];
    output[idx] = quant1 * scale;
    if (idx + 1 < size) output[idx + 1] = quant2 * scale;
}

// The average error, and the biggest error
void show_error(const char* name, const std::vector<float>& a, const std::vector<float>& b, double mb, bool ok) {
    double mae = 0.0;
    for (size_t i = 0; i < a.size(); i++) mae += std::fabs(a[i] - b[i]);
    printf("%-24s %7.1f MB   MAE %.5f   max error %.5f   %s\n",
           name, mb, mae / a.size(), max_difference(a, b), ok ? "PASS" : "MISMATCH");
}

int main() {
    const int BLOCK = 256;
    bool all_ok = true;

    // Small example: the numbers from the board
    std::vector<float> w = {1.2f, -0.8f, 2.5f, -1.7f};
    float small_scale = 2.5f / 127.0f;
    float* dw = to_gpu(w);
    int8_t* dq = to_gpu(std::vector<int8_t>(4));
    quantize_int8<<<1, 4>>>(dw, dq, small_scale, 4);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int8_t> q = to_cpu(dq, 4);
    printf("Small example: [%d, %d, %d, %d]\n\n", q[0], q[1], q[2], q[3]);
    all_ok &= q[0] == 61 && q[1] == -41 && q[2] == 127 && q[3] == -86;

    // Big test: 16 million weights. Every group of 128 has its own size.
    const int size = (1 << 24) - 3;  // not a round number, to test the end too
    std::vector<float> weights = random_floats(size);
    for (int i = 0; i < size; i++) weights[i] *= 0.05f * (1 + (i / GROUP) % 20);
    float biggest = 0.0f;
    for (float x : weights) biggest = std::max(biggest, std::fabs(x));

    float* d_in = to_gpu(weights);
    float* d_out = to_gpu(std::vector<float>(size));
    printf("%-24s %7.1f MB\n", "FP32 weights", size * 4.0 / 1e6);

    // INT8, one scale
    float scale = biggest / 127.0f;
    int8_t* d_int8 = to_gpu(std::vector<int8_t>(size));
    quantize_int8<<<CEIL_DIV(size, BLOCK), BLOCK>>>(d_in, d_int8, scale, size);
    dequantize_int8<<<CEIL_DIV(size, BLOCK), BLOCK>>>(d_int8, d_out, scale, size);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> back = to_cpu(d_out, size);
    bool ok = max_difference(weights, back) <= 0.501f * scale;  // never more than half a step
    show_error("INT8, one scale", weights, back, size / 1e6, ok);
    all_ok &= ok;

    // INT4, groups of 128
    int groups = CEIL_DIV(size, GROUP), bytes = CEIL_DIV(size, 2);
    float* d_scales = to_gpu(std::vector<float>(groups));
    uint8_t* d_int4 = to_gpu(std::vector<uint8_t>(bytes));
    for (int version = 0; version < 2; version++) {
        find_group_scales<<<groups, GROUP>>>(d_in, d_scales, size);
        if (version == 0) {  // for comparison: the same scale for every group
            std::vector<float> same(groups, biggest / 7.0f);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(d_scales, same.data(), groups * sizeof(float), cudaMemcpyHostToDevice));
        }
        quantize_int4<<<CEIL_DIV(bytes, BLOCK), BLOCK>>>(d_in, d_int4, d_scales, size);
        dequantize_int4<<<CEIL_DIV(bytes, BLOCK), BLOCK>>>(d_int4, d_out, d_scales, size);
        CUDA_CHECK(cudaDeviceSynchronize());
        back = to_cpu(d_out, size);
        std::vector<float> scales = to_cpu(d_scales, groups);
        ok = true;
        for (int i = 0; i < size; i++) ok &= std::fabs(weights[i] - back[i]) <= 0.501f * scales[i / GROUP];
        double mb = (bytes + (version == 0 ? 4.0 : groups * 4.0)) / 1e6;
        show_error(version == 0 ? "INT4, one scale" : "INT4, groups of 128", weights, back, mb, ok);
        all_ok &= ok;
    }

    // UINT8 with a zero-point: values from -2 to 18
    std::vector<float> act(size);
    for (int i = 0; i < size; i++) act[i] = 20.0f * (rand() / (float)RAND_MAX) - 2.0f;
    act[0] = -2.0f, act[1] = 18.0f, act[2] = 0.0f;
    float u_scale = 20.0f / 255.0f;
    int zero_point = (int)roundf(2.0f / u_scale);
    float* d_act = to_gpu(act);
    uint8_t* d_u8 = to_gpu(std::vector<uint8_t>(size));
    quantize_uint8<<<CEIL_DIV(size, BLOCK), BLOCK>>>(d_act, d_u8, u_scale, zero_point, size);
    dequantize_uint8<<<CEIL_DIV(size, BLOCK), BLOCK>>>(d_u8, d_out, u_scale, zero_point, size);
    CUDA_CHECK(cudaDeviceSynchronize());
    back = to_cpu(d_out, size);
    std::vector<uint8_t> u = to_cpu(d_u8, 3);
    printf("\nValues from -2 to 18: scale = %.4f, zero-point = %d\n", u_scale, zero_point);
    printf("-2 becomes %d,  18 becomes %d,  0 becomes %d and comes back as %.1f\n", u[0], u[1], u[2], back[2]);
    ok = max_difference(act, back) <= 1.01f * u_scale && back[2] == 0.0f;
    all_ok &= ok;

    printf("\n%s\n", all_ok ? "PASS: every number comes back with a small error" : "MISMATCH");
    return all_ok ? 0 : 1;
}
