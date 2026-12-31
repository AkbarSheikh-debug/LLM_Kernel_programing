// Lecture 08, Demo 3: a very small kernel, so we can look at its PTX code
// PTX:   nvcc -ptx -arch=sm_80 03_vecadd.cu -o vecadd.ptx
// Build: nvcc -O3 03_vecadd.cu -o vecadd
// Run:   ./vecadd
#include "common.h"

__global__ void vecadd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        c[i] = a[i] + b[i];
}

int main() {
    float* a = to_gpu<float>({1, 2, 3, 4});
    float* b = to_gpu<float>({10, 20, 30, 40});
    float* c = to_gpu<float>({0, 0, 0, 0});
    vecadd<<<1, 256>>>(a, b, c, 4);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h = to_cpu(c, 4);
    printf("c = [%.0f, %.0f, %.0f, %.0f]\n", h[0], h[1], h[2], h[3]);
    return h[0] == 11 && h[3] == 44 ? 0 : 1;
}
