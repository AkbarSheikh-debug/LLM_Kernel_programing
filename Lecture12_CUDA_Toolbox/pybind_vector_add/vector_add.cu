// Lecture 12, Demo 7: the CUDA side. It knows nothing about Python.
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

__global__ void vector_add_kernel(const float* a, const float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
        c[idx] = a[idx] + b[idx];
}

// In a Python module we do not stop the program. We throw, and Python shows the error.
static void check(cudaError_t err) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err));
}

// a, b and c are normal CPU memory (NumPy). So we have to copy.
void vector_add_cuda(const float* a, const float* b, float* c, int n) {
    size_t bytes = n * sizeof(float);
    float* d = nullptr;  // one piece of GPU memory for all three arrays
    check(cudaMalloc(&d, 3 * bytes));

    try {
        float *d_a = d, *d_b = d + n, *d_c = d + 2 * (size_t)n;
        check(cudaMemcpy(d_a, a, bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_b, b, bytes, cudaMemcpyHostToDevice));

        int threads = 256;
        int blocks = (n + threads - 1) / threads;
        vector_add_kernel<<<blocks, threads>>>(d_a, d_b, d_c, n);
        check(cudaGetLastError());

        check(cudaMemcpy(c, d_c, bytes, cudaMemcpyDeviceToHost));
    } catch (...) {
        cudaFree(d);
        throw;
    }
    check(cudaFree(d));
}
