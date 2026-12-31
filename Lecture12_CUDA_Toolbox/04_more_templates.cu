// Lecture 12, Demo 4: let the compiler do the work
// Build: nvcc -O3 -std=c++17 04_more_templates.cu -o more_templates
// Run:   ./more_templates
#include "cuda_utils.h"
#include <type_traits>

// 1. Calculate at compile time: round up to a multiple of 32
template <int M, int N>
struct TileConfig {
    static constexpr int TILE_M = (M + 31) / 32 * 32;
    static constexpr int TILE_N = (N + 31) / 32 * 32;
    static constexpr int SHARED_BYTES = TILE_M * TILE_N * (int)sizeof(float);
    static_assert(SHARED_BYTES <= 48 * 1024, "This tile does not fit into 48 KB of shared memory");
};

// 2. The compiler chooses the right version for each type (SFINAE)
template <typename T>
__device__ typename std::enable_if<sizeof(T) == 4, T>::type load_element(const T* ptr) {
    return __ldg(ptr);  // 4 bytes: a read-only load through the cache
}

template <typename T>
__device__ typename std::enable_if<sizeof(T) != 4, T>::type load_element(const T* ptr) {
    return *ptr;        // everything else: a normal load
}  // end of load_element

// 3. Any number of inputs. The list of inputs has to come last.
template <typename Out, typename... In>
__global__ void sum_kernel(Out* output, int n, const In*... inputs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
        output[idx] = (static_cast<Out>(load_element(inputs + idx)) + ...);
}

int main() {
    using Config = TileConfig<100, 60>;
    printf("100 x 60 becomes a tile of %d x %d, %d bytes\n", Config::TILE_M, Config::TILE_N, Config::SHARED_BYTES);
    // TileConfig<200, 200> would stop the compiler. Try it!
    bool ok = Config::TILE_M == 128 && Config::TILE_N == 64;

    std::vector<int> a = {1, 2, 3};
    std::vector<float> b = {4, 5, 6};
    std::vector<double> c = {7, 8, 9};
    GpuArray<int> da(a);
    GpuArray<float> db(b);
    GpuArray<double> dc(c), out(3);
    KernelConfig cfg = KernelConfig::make_1d(3);

    sum_kernel<<<cfg.blocks, cfg.threads>>>(out.get(), 3, da.get(), db.get());
    CUDA_CHECK(cudaGetLastError());
    std::vector<double> two = out.to_cpu();
    printf("int + float:            [%.0f, %.0f, %.0f]\n", two[0], two[1], two[2]);

    sum_kernel<<<cfg.blocks, cfg.threads>>>(out.get(), 3, da.get(), db.get(), dc.get());
    CUDA_CHECK(cudaGetLastError());
    std::vector<double> three = out.to_cpu();
    printf("int + float + double:   [%.0f, %.0f, %.0f]\n", three[0], three[1], three[2]);

    ok &= two == std::vector<double>({5, 7, 9}) && three == std::vector<double>({12, 15, 18});
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
