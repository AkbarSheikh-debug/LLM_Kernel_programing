// Small helpers shared by the demos in this folder
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                              \
    do {                                                              \
        cudaError_t err = (call);                                     \
        if (err != cudaSuccess) {                                     \
            fprintf(stderr, "CUDA error at %s:%d: %s\n",              \
                    __FILE__, __LINE__, cudaGetErrorString(err));     \
            exit(EXIT_FAILURE);                                       \
        }                                                             \
    } while (0)

#define CEIL_DIV(a, b) (((a) + (b) - 1) / (b))

// Copy a CPU vector to the GPU
template <typename T>
T* to_gpu(const std::vector<T>& h) {
    T* d;
    CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

// Copy a GPU array back to the CPU
template <typename T>
std::vector<T> to_cpu(const T* d, size_t n) {
    std::vector<T> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// Run a kernel a few times and return the best time in milliseconds
template <typename F>
double time_ms(F launch, int repeats = 10) {
    double best = 1e30;
    for (int i = 0; i <= repeats; i++) {
        auto start = std::chrono::steady_clock::now();
        launch();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        auto stop = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(stop - start).count();
        if (i > 0) best = std::min(best, ms);  // the first run only warms up
    }
    return best;
}

inline std::vector<float> random_floats(size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = rand() / (float)RAND_MAX - 0.5f;
    return v;
}

inline float max_difference(const std::vector<float>& a, const std::vector<float>& b) {
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        float x = std::fabs(a[i] - b[i]);
        if (!(x <= d)) d = x;  // also catches NaN
    }
    return d;
}

inline bool report(const char* name, double ms, double first_ms, float diff, float limit) {
    bool ok = diff < limit;
    printf("%-22s %9.3f ms   %6.1fx   %s\n", name, ms, first_ms / ms, ok ? "PASS" : "MISMATCH");
    return ok;
}
