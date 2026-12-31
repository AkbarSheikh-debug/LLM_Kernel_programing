// Lecture 11, extra: real tensor parallelism with MPI, cuBLAS and NCCL
// You need Linux, two or more GPUs, MPI and NCCL. One process uses one GPU.
//
// Build: nvcc -O3 -ccbin mpicxx 07_nccl_tensor_parallel.cu -o nccl_tp -lcublas -lnccl
// Run:   mpirun -np 8 ./nccl_tp
#include "common.h"
#include <cublas_v2.h>
#include <mpi.h>
#include <nccl.h>

#define NCCL_CHECK(call)                                                        \
    do {                                                                        \
        ncclResult_t res = (call);                                              \
        if (res != ncclSuccess) {                                               \
            fprintf(stderr, "NCCL error: %s\n", ncclGetErrorString(res));       \
            MPI_Abort(MPI_COMM_WORLD, 1);                                       \
        }                                                                       \
    } while (0)

int main(int argc, char** argv) {
    // Who am I, and how many are we?
    MPI_Init(&argc, &argv);
    int rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    // Which GPU of this server is mine?
    MPI_Comm node;
    int local_rank;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &local_rank);
    CUDA_CHECK(cudaSetDevice(local_rank));

    // Start NCCL: rank 0 makes an ID, and MPI sends it to everybody
    ncclUniqueId id;
    if (rank == 0) NCCL_CHECK(ncclGetUniqueId(&id));
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclComm_t comm;
    NCCL_CHECK(ncclCommInitRank(&comm, world_size, id, rank));

    // cuBLAS stores matrices column by column. So a group of columns is one piece of memory.
    const int M = 4096, K = 4096;
    const int n = 4096 / world_size;  // my columns of the weights
    const int N = n * world_size;
    size_t part = (size_t)M * n;

    srand(1);  // the same numbers on every process
    std::vector<float> X = random_floats((size_t)M * K), W = random_floats((size_t)K * N);
    std::vector<float> my_W(W.begin() + (size_t)rank * K * n, W.begin() + (size_t)(rank + 1) * K * n);

    float *dX = to_gpu(X), *dW = to_gpu(my_W), *my_Y, *Y;
    CUDA_CHECK(cudaMalloc(&my_Y, part * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&Y, part * world_size * sizeof(float)));

    cublasHandle_t handle;
    cublasCreate(&handle);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cublasSetStream(handle, stream);
    float one = 1.0f, zero = 0.0f;

    // Everybody multiplies with its own columns, and then AllGather puts the parts side by side
    double ms = time_ms([&] {
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, n, K, &one, dX, M, dW, K, &zero, my_Y, M);
        NCCL_CHECK(ncclAllGather(my_Y, Y, part, ncclFloat, comm, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }, 5);

    // Check some numbers on the CPU
    std::vector<float> result = to_cpu(Y, part * world_size);
    float diff = 0.0f;
    for (int t = 0; t < 200; t++) {
        int r = (t * 131) % M, c = (t * 257) % N;
        double sum = 0.0;
        for (int k = 0; k < K; k++) sum += (double)X[(size_t)k * M + r] * W[(size_t)c * K + k];
        float d = std::fabs((float)sum - result[(size_t)c * M + r]);
        if (!(d <= diff)) diff = d;
    }
    int ok = diff < 1e-2f, all_ok = 0;
    MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

    double slowest;
    MPI_Reduce(&ms, &slowest, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("%d GPUs, weights on each GPU: %.1f MB\n", world_size, (double)K * n * 4 / 1e6);
        printf("Multiply and AllGather: %.3f ms   %s\n", slowest, all_ok ? "PASS" : "MISMATCH");
    }

    NCCL_CHECK(ncclCommDestroy(comm));
    cublasDestroy(handle);
    MPI_Finalize();
    return all_ok ? 0 : 1;
}
