// Lecture 11, Demo 5: a pipeline, first slow, then with streams and events
// Build: nvcc -O3 05_pipeline.cu -o pipeline
// Run:   ./pipeline
//
// Works with one GPU too: then one card plays all the stages, and there is no real speedup.
#include "common.h"

const int STAGES = 4;       // four layers, one for each GPU
const int BATCHES = 16;
const int SIZE = 1 << 20;   // numbers in one batch
const int WORK = 500;       // how much work one layer has

// A pretend layer: a lot of maths for every number
__global__ void layer(float* data, int size, int stage) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float x = data[idx];
    for (int i = 0; i < WORK; i++) x = x + 0.001f * sinf(x * (stage + 1));
    data[idx] = x;
}

int num_gpus = 0;
int gpu_of(int stage) { return stage % num_gpus; }
void use_gpu(int stage) { CUDA_CHECK(cudaSetDevice(gpu_of(stage))); }

int main() {
    CUDA_CHECK(cudaGetDeviceCount(&num_gpus));
    printf("Real GPUs in this computer: %d, stages: %d\n", num_gpus, STAGES);
    if (num_gpus < STAGES) printf("Some GPUs play more than one stage, so do not expect a real speedup.\n");
    size_t bytes = SIZE * sizeof(float);
    int blocks = CEIL_DIV(SIZE, 256);

    // Pinned CPU memory: the GPU can copy it while the CPU does something else
    float *input, *output;
    CUDA_CHECK(cudaMallocHost(&input, BATCHES * bytes));
    CUDA_CHECK(cudaMallocHost(&output, BATCHES * bytes));
    for (size_t i = 0; i < (size_t)BATCHES * SIZE; i++) input[i] = 6.0f * (rand() / (float)RAND_MAX) - 3.0f;

    // Every GPU has one buffer for every batch, and one stream: its own to-do list
    float* buffer[STAGES][BATCHES];
    cudaStream_t stream[STAGES];
    cudaEvent_t done[STAGES][BATCHES];
    for (int s = 0; s < STAGES; s++) {
        use_gpu(s);
        CUDA_CHECK(cudaStreamCreate(&stream[s]));
        for (int b = 0; b < BATCHES; b++) {
            CUDA_CHECK(cudaMalloc(&buffer[s][b], bytes));
            CUDA_CHECK(cudaEventCreate(&done[s][b]));
        }
    }

    // The right answers for some numbers of every batch, calculated on the CPU
    auto check = [&](const char* name, double ms, double first_ms) {
        float diff = 0.0f;
        for (int b = 0; b < BATCHES; b++)
            for (int i = 0; i < SIZE; i += SIZE / 16) {
                float x = input[(size_t)b * SIZE + i];
                for (int s = 0; s < STAGES; s++)
                    for (int k = 0; k < WORK; k++) x = x + 0.001f * sinf(x * (s + 1));
                float d = std::fabs(x - output[(size_t)b * SIZE + i]);
                if (!(d <= diff)) diff = d;
            }
        std::fill(output, output + (size_t)BATCHES * SIZE, 0.0f);
        return report(name, ms, first_ms, diff, 1e-2f);
    };

    // Version 1: one GPU does all the layers
    double t1 = time_ms([&] {
        use_gpu(0);
        for (int b = 0; b < BATCHES; b++) {
            CUDA_CHECK(cudaMemcpy(buffer[0][b], input + (size_t)b * SIZE, bytes, cudaMemcpyHostToDevice));
            for (int s = 0; s < STAGES; s++) layer<<<blocks, 256>>>(buffer[0][b], SIZE, s);
            CUDA_CHECK(cudaMemcpy(output + (size_t)b * SIZE, buffer[0][b], bytes, cudaMemcpyDeviceToHost));
        }
    }, 3);
    bool ok = check("1 one GPU", t1, t1);

    // Version 2: a pipeline that always waits
    double t2 = time_ms([&] {
        for (int b = 0; b < BATCHES; b++) {
            use_gpu(0);
            CUDA_CHECK(cudaMemcpy(buffer[0][b], input + (size_t)b * SIZE, bytes, cudaMemcpyHostToDevice));
            for (int s = 0; s < STAGES; s++) {
                use_gpu(s);
                layer<<<blocks, 256>>>(buffer[s][b], SIZE, s);
                CUDA_CHECK(cudaDeviceSynchronize());  // here everybody waits
                if (s < STAGES - 1)
                    CUDA_CHECK(cudaMemcpy(buffer[s + 1][b], buffer[s][b], bytes, cudaMemcpyDefault));
            }
            CUDA_CHECK(cudaMemcpy(output + (size_t)b * SIZE, buffer[STAGES - 1][b], bytes, cudaMemcpyDeviceToHost));
        }
    }, 3);
    ok &= check("2 pipeline, waiting", t2, t1);

    // Version 3: the CPU only writes the to-do lists, and the GPUs work at the same time
    double t3 = time_ms([&] {
        for (int b = 0; b < BATCHES; b++) {
            for (int s = 0; s < STAGES; s++) {
                use_gpu(s);
                if (s == 0)
                    CUDA_CHECK(cudaMemcpyAsync(buffer[0][b], input + (size_t)b * SIZE, bytes,
                                               cudaMemcpyHostToDevice, stream[0]));
                else
                    CUDA_CHECK(cudaStreamWaitEvent(stream[s], done[s - 1][b], 0));

                layer<<<blocks, 256, 0, stream[s]>>>(buffer[s][b], SIZE, s);

                if (s < STAGES - 1) {
                    CUDA_CHECK(cudaMemcpyAsync(buffer[s + 1][b], buffer[s][b], bytes, cudaMemcpyDefault, stream[s]));
                    CUDA_CHECK(cudaEventRecord(done[s][b], stream[s]));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(output + (size_t)b * SIZE, buffer[s][b], bytes,
                                               cudaMemcpyDeviceToHost, stream[s]));
                }
            }
        }
        for (int s = 0; s < STAGES; s++) CUDA_CHECK(cudaStreamSynchronize(stream[s]));
    }, 3);
    ok &= check("3 pipeline, streams", t3, t1);

    if (num_gpus >= STAGES)
        printf("Efficiency of version 3 with %d GPUs: %.0f%%\n", STAGES, 100.0 * t1 / t3 / STAGES);
    printf("%s\n", ok ? "PASS: all versions give the same answer" : "MISMATCH");
    return ok ? 0 : 1;
}
