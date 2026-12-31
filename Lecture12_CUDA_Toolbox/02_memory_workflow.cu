// Lecture 12, Demo 2: the complete way of the data, first by hand, then with our toolbox
// Build: nvcc -O3 02_memory_workflow.cu -o memory_workflow
// Run:   ./memory_workflow
#include "cuda_utils.h"

// One kernel for many types: int, float, double ...
template <typename T>
__global__ void add_kernel(const T* a, const T* b, T* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
        c[idx] = a[idx] + b[idx];
}

// Everything by hand
std::vector<float> add_by_hand(const std::vector<float>& h_a, const std::vector<float>& h_b) {
    int n = (int)h_a.size();
    size_t bytes = n * sizeof(float);
    std::vector<float> h_c(n);

    // 1. Get memory on the GPU
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    // 2. CPU -> GPU
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

    // 3. Start the kernel
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    add_kernel<float><<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());

    // 4. GPU -> CPU
    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    // 5. Give the memory back
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    return h_c;
}

// The same with our toolbox, and for every type
template <typename T>
std::vector<T> add_with_toolbox(const std::vector<T>& h_a, const std::vector<T>& h_b) {
    GpuArray<T> a(h_a), b(h_b), c(h_a.size());
    KernelConfig cfg = KernelConfig::make_1d((int)h_a.size());
    add_kernel<T><<<cfg.blocks, cfg.threads>>>(a.get(), b.get(), c.get(), (int)h_a.size());
    CUDA_CHECK(cudaGetLastError());
    return c.to_cpu();
}  // a, b and c give their memory back here

template <typename T>
bool test(const char* name) {
    const int n = 1000;  // not a multiple of 256, to test the boundary check
    std::vector<T> a(n), b(n), expected(n);
    for (int i = 0; i < n; i++) {
        a[i] = (T)(i * 0.5);
        b[i] = (T)(100 - i);
        expected[i] = a[i] + b[i];
    }
    return verify(name, expected, add_with_toolbox(a, b), 0.0);
}

int main() {
    std::vector<float> a = {1, 2, 3, 4}, b = {5, 6, 7, 8};
    std::vector<float> c = add_by_hand(a, b);
    printf("By hand: [%.0f, %.0f, %.0f, %.0f]\n\n", c[0], c[1], c[2], c[3]);

    bool ok = c == std::vector<float>({6, 8, 10, 12});
    ok &= test<int>("toolbox, int");
    ok &= test<float>("toolbox, float");
    ok &= test<double>("toolbox, double");
    printf("%s\n", ok ? "PASS: one kernel, three types" : "FAIL");
    return ok ? 0 : 1;
}
