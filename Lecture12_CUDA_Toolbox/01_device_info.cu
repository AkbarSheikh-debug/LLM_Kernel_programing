// Lecture 12, Demo 1: which GPU do I have, and what can it do?
// Build: nvcc -O3 01_device_info.cu -o device_info
// Run:   ./device_info
#include "cuda_utils.h"

int main() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    printf("GPUs that CUDA can use: %d\n", count);

    int best = 0, best_cc = -1;
    for (int i = 0; i < count; i++) {
        cudaDeviceProp p;
        CUDA_CHECK(cudaGetDeviceProperties(&p, i));
        int cc = p.major * 10 + p.minor;  // 8.6 becomes 86, and 12.0 becomes 120

        printf("\nGPU %d: %s\n", i, p.name);
        printf("  Compute Capability:       %d.%d   (compile with -arch=sm_%d)\n", p.major, p.minor, cc);
        printf("  Global memory:            %.1f GiB\n", p.totalGlobalMem / 1073741824.0);
        printf("  SMs:                      %d\n", p.multiProcessorCount);
        printf("  Threads per block, max:   %d\n", p.maxThreadsPerBlock);
        printf("  Threads per warp:         %d\n", p.warpSize);
        printf("  Shared memory per block:  %zu KiB\n", (size_t)p.sharedMemPerBlock / 1024);
        printf("  L2 cache:                 %.1f MiB\n", p.l2CacheSize / 1048576.0);

        printf("  Tensor Cores with WMMA:   %s\n", cc >= 70 ? "yes" : "no");
        printf("  WGMMA (Hopper only):      %s\n", cc == 90 ? "yes" : "no");

        if (cc > best_cc) best = i, best_cc = cc;
    }

    CUDA_CHECK(cudaSetDevice(best));
    printf("\nI take GPU %d.\n", best);
    return 0;
}
