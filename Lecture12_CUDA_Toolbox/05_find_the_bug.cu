// Lecture 12, Demo 5: a bug that says nothing
// Build: nvcc -O3 -g 05_find_the_bug.cu -o find_the_bug
// Run:   ./find_the_bug
//        compute-sanitizer ./find_the_bug outside
#include "cuda_utils.h"
#include <cstring>

__global__ void fill_wrong(float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    data[idx] = 7.0f;  // the boundary check is missing!
}

__global__ void fill_right(float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) data[idx] = 7.0f;
}

int damaged_neighbours(const std::vector<float>& memory, int n) {
    int count = 0;
    for (size_t i = n; i < memory.size(); i++) count += memory[i] != -1.0f;
    return count;
}

int main(int argc, char** argv) {
    const int n = 1000;
    KernelConfig cfg = KernelConfig::make_1d(n);
    int threads = cfg.blocks.x * cfg.threads.x;
    printf("%d numbers, but %d threads\n", n, threads);

    if (argc > 1 && strcmp(argv[1], "outside") == 0) {
        // The array has exactly 1000 places. Now the kernel really writes outside of it.
        GpuArray<float> data(n);
        fill_wrong<<<cfg.blocks, cfg.threads>>>(data.get(), n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        printf("CUDA reports no error here. Run it again with compute-sanitizer.\n");
        return 0;
    }

    // Our 1000 numbers, and right behind them 24 numbers of somebody else
    std::vector<float> start(threads, -1.0f);
    GpuArray<float> memory(start);
    fill_wrong<<<cfg.blocks, cfg.threads>>>(memory.get(), n);
    CUDA_CHECK(cudaGetLastError());
    int wrong = damaged_neighbours(memory.to_cpu(), n);

    GpuArray<float> memory2(start);
    fill_right<<<cfg.blocks, cfg.threads>>>(memory2.get(), n);
    CUDA_CHECK(cudaGetLastError());
    int right = damaged_neighbours(memory2.to_cpu(), n);

    printf("Without the check: %d numbers of the neighbour are destroyed\n", wrong);
    printf("With the check:    %d numbers of the neighbour are destroyed\n", right);
    printf("%s\n", wrong == threads - n && right == 0 ? "PASS: we found the bug" : "FAIL");
    return 0;
}
