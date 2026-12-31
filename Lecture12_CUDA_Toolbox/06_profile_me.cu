// Lecture 12, Demo 6: a program to look at with Nsight Systems
// Build: nvcc -O3 06_profile_me.cu -o profile_me        (on older Linux systems, add -ldl)
// Run:   ./profile_me
//        nsys profile --trace=cuda,nvtx -o my_profile ./profile_me
#include "cuda_utils.h"
#include <chrono>
#include <nvtx3/nvToolsExt.h>

__global__ void square_root(float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) data[idx] = sqrtf(data[idx]);
}

void launch(float* data, int n) {
    KernelConfig cfg = KernelConfig::make_1d(n);
    square_root<<<cfg.blocks, cfg.threads>>>(data, n);
    CUDA_CHECK(cudaGetLastError());
}

// Run one version, give it a name for the profiler, and measure the time
template <typename F>
double measure(const char* name, F work) {
    CUDA_CHECK(cudaDeviceSynchronize());
    nvtxRangePushA(name);
    auto start = std::chrono::steady_clock::now();
    work();
    CUDA_CHECK(cudaDeviceSynchronize());
    auto stop = std::chrono::steady_clock::now();
    nvtxRangePop();
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

int main() {
    const int pieces = 1000, piece = 4096, n = pieces * piece;
    std::vector<float> start(n, 16.0f), hv(n);
    GpuArray<float> a(start), b(start), c(start), warm(start);
    launch(warm.get(), n);  // warm up

    double t1 = measure("1 copy every time", [&] {
        for (int i = 0; i < pieces; i++) {
            launch(a.get() + i * piece, piece);
            CUDA_CHECK(cudaMemcpy(&hv[i * piece], a.get() + i * piece, piece * sizeof(float), cudaMemcpyDeviceToHost));
        }
    });
    double t2 = measure("2 wait every time", [&] {
        for (int i = 0; i < pieces; i++) {
            launch(b.get() + i * piece, piece);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    });
    double t3 = measure("3 one big kernel", [&] { launch(c.get(), n); });

    printf("%d numbers, the same work three times\n\n", n);
    printf("1 small kernels, copy every time  %9.3f ms\n", t1);
    printf("2 small kernels, wait every time  %9.3f ms\n", t2);
    printf("3 one big kernel                  %9.3f ms\n\n", t3);

    std::vector<float> expected(n, 4.0f);
    bool ok = verify("version 1", expected, a.to_cpu(), 0.0);
    ok &= verify("version 1, CPU copy", expected, hv, 0.0);
    ok &= verify("version 2", expected, b.to_cpu(), 0.0);
    ok &= verify("version 3", expected, c.to_cpu(), 0.0);
    return ok ? 0 : 1;
}
