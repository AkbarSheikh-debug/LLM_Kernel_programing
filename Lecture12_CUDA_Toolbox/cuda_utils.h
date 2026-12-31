// Lecture 12: our small toolbox. Copy this file into your own projects.
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

// Tool 1: check every CUDA call, and say where the error is
#define CUDA_CHECK(call)                                              \
    do {                                                              \
        cudaError_t err = (call);                                     \
        if (err != cudaSuccess) {                                     \
            fprintf(stderr, "CUDA error at %s:%d: %s\n",              \
                    __FILE__, __LINE__, cudaGetErrorString(err));     \
            exit(EXIT_FAILURE);                                       \
        }                                                             \
    } while (0)

// Tool 2: GPU memory that cleans up after itself
template <typename T>
class GpuArray {
    T* ptr_ = nullptr;
    size_t n_ = 0;

public:
    explicit GpuArray(size_t n) : n_(n) { CUDA_CHECK(cudaMalloc(&ptr_, n * sizeof(T))); }

    explicit GpuArray(const std::vector<T>& h) : GpuArray(h.size()) {
        CUDA_CHECK(cudaMemcpy(ptr_, h.data(), n_ * sizeof(T), cudaMemcpyHostToDevice));
    }

    ~GpuArray() {
        if (ptr_) cudaFree(ptr_);
    }

    // No copies: two owners would free the same memory twice
    GpuArray(const GpuArray&) = delete;
    GpuArray& operator=(const GpuArray&) = delete;

    // But we can hand it over to a new owner
    GpuArray(GpuArray&& other) noexcept : ptr_(other.ptr_), n_(other.n_) {
        other.ptr_ = nullptr;
        other.n_ = 0;
    }

    T* get() const { return ptr_; }
    size_t size() const { return n_; }

    std::vector<T> to_cpu() const {
        std::vector<T> h(n_);
        CUDA_CHECK(cudaMemcpy(h.data(), ptr_, n_ * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

// Tool 3: a stopwatch that runs on the GPU
class GpuTimer {
    cudaEvent_t start_, stop_;

public:
    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }
    ~GpuTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    void start() { CUDA_CHECK(cudaEventRecord(start_)); }

    float stop() {  // milliseconds
        CUDA_CHECK(cudaEventRecord(stop_));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }
};

// Run a kernel a few times to warm up, and then measure the average time
template <typename F>
float average_ms(F launch, int repeats = 20, int warmup = 5) {
    for (int i = 0; i < warmup; i++) launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    GpuTimer timer;
    timer.start();
    for (int i = 0; i < repeats; i++) launch();
    return timer.stop() / repeats;
}

// Tool 4: how many blocks do I need?
struct KernelConfig {
    dim3 blocks, threads;

    static KernelConfig make_1d(int n, int t = 256) {
        return {dim3((n + t - 1) / t), dim3(t)};
    }
    static KernelConfig make_2d(int rows, int cols, int tile = 16) {
        return {dim3((cols + tile - 1) / tile, (rows + tile - 1) / tile), dim3(tile, tile)};
    }  // both always round up
};

// Tool 5: is the GPU result right?
template <typename T>
bool verify(const char* name, const std::vector<T>& cpu, const std::vector<T>& gpu, double tolerance) {
    if (cpu.empty() || cpu.size() != gpu.size()) {
        printf("%-24s sizes do not match   FAIL\n", name);
        return false;
    }
    double biggest = 0.0, sum = 0.0;
    size_t wrong = 0;
    for (size_t i = 0; i < cpu.size(); i++) {
        double diff = std::fabs((double)cpu[i] - (double)gpu[i]);
        if (!(diff <= tolerance)) wrong++;  // written this way, it also catches NaN
        biggest = std::max(biggest, diff);
        sum += diff;
    }
    printf("%-24s max error %.2e   mean error %.2e   wrong: %zu   %s\n",
           name, biggest, sum / cpu.size(), wrong, wrong == 0 ? "PASS" : "FAIL");
    return wrong == 0;
}
