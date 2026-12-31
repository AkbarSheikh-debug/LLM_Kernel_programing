#define _POSIX_C_SOURCE 199309L
/* Naive CUDA implementation of a two-layer MNIST MLP.
 * Each matrix-output element is computed by one CUDA thread.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
#include <cuda_runtime.h>

#define INPUT_SIZE 784
#define HIDDEN_SIZE 256
#define OUTPUT_SIZE 10
#define BATCH_SIZE 8
#define EPOCHS 10
#define TRAIN_SIZE 10000
#define LEARNING_RATE 0.01f
#define MEAN 0.1307f
#define STD 0.3081f
#define THREADS 256

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void read_exact(const char *path, void *dst, size_t count, size_t element_size) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(EXIT_FAILURE); }
    size_t got = fread(dst, element_size, count, f);
    fclose(f);
    if (got != count) {
        fprintf(stderr, "Short read from %s: expected %zu, got %zu\n", path, count, got);
        exit(EXIT_FAILURE);
    }
}

/* C(m x k) = A(m x n) @ B(n x k), row-major storage. */
__global__ void matmul_ab_kernel(const float *A, const float *B, float *C, int m, int n, int k) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m && col < k) {
        float sum = 0.0f;
        for (int l = 0; l < n; ++l) sum += A[row * n + l] * B[l * k + col];
        C[row * k + col] = sum;
    }
}

/* C(n x k) = A(m x n)^T @ B(m x k). */
__global__ void matmul_at_b_kernel(const float *A, const float *B, float *C, int m, int n, int k) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < k) {
        float sum = 0.0f;
        for (int l = 0; l < m; ++l) sum += A[l * n + row] * B[l * k + col];
        C[row * k + col] = sum;
    }
}

/* C(m x k) = A(m x n) @ B(k x n)^T. */
__global__ void matmul_a_bt_kernel(const float *A, const float *B, float *C, int m, int n, int k) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m && col < k) {
        float sum = 0.0f;
        for (int l = 0; l < n; ++l) sum += A[row * n + l] * B[col * n + l];
        C[row * k + col] = sum;
    }
}

__global__ void bias_add_kernel(float *x, const float *bias, int batch, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int b = idx / width;
    int feature = idx % width;
    if (b < batch) x[idx] += bias[feature];
}

__global__ void relu_forward_kernel(const float *input, float *output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) output[idx] = fmaxf(0.0f, input[idx]);
}

/* One thread handles one sample. This is intentionally simple, not a tuned softmax. */
__global__ void softmax_rows_kernel(float *x, int batch, int width) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < batch) {
        float maxv = x[b * width];
        for (int j = 1; j < width; ++j) maxv = fmaxf(maxv, x[b * width + j]);
        float sum = 0.0f;
        for (int j = 0; j < width; ++j) {
            x[b * width + j] = expf(x[b * width + j] - maxv);
            sum += x[b * width + j];
        }
        for (int j = 0; j < width; ++j) {
            float p = x[b * width + j] / sum;
            x[b * width + j] = fmaxf(p, 1e-7f);
        }
    }
}

__global__ void loss_per_sample_kernel(const float *prob, const int *labels, float *losses, int batch, int width) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < batch) losses[b] = -logf(fmaxf(prob[b * width + labels[b]], 1e-7f));
}

__global__ void output_gradient_kernel(const float *prob, const int *labels, float *dz, int batch, int width) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < batch) {
        for (int j = 0; j < width; ++j) dz[b * width + j] = prob[b * width + j];
        dz[b * width + labels[b]] -= 1.0f;
        for (int j = 0; j < width; ++j) dz[b * width + j] /= (float)batch;
    }
}

__global__ void relu_backward_kernel(const float *pre_activation, const float *grad_out, float *grad_in, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) grad_in[idx] = grad_out[idx] * (pre_activation[idx] > 0.0f ? 1.0f : 0.0f);
}

__global__ void bias_gradient_kernel(const float *grad, float *grad_bias, int batch, int width) {
    int feature = blockIdx.x * blockDim.x + threadIdx.x;
    if (feature < width) {
        float sum = 0.0f;
        for (int b = 0; b < batch; ++b) sum += grad[b * width + feature];
        grad_bias[feature] = sum;
    }
}

__global__ void sgd_update_kernel(float *parameter, const float *gradient, int count, float lr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) parameter[idx] -= lr * gradient[idx];
}

static dim3 grid_2d(int rows, int cols, dim3 block) {
    return dim3((cols + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
}

int main(void) {
    float *h_X = (float *)malloc((size_t)TRAIN_SIZE * INPUT_SIZE * sizeof(float));
    int *h_y = (int *)malloc((size_t)TRAIN_SIZE * sizeof(int));
    float *h_W1 = (float *)malloc((size_t)INPUT_SIZE * HIDDEN_SIZE * sizeof(float));
    float *h_b1 = (float *)malloc(HIDDEN_SIZE * sizeof(float));
    float *h_W2 = (float *)malloc((size_t)HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float));
    float *h_b2 = (float *)malloc(OUTPUT_SIZE * sizeof(float));
    if (!h_X || !h_y || !h_W1 || !h_b1 || !h_W2 || !h_b2) { fprintf(stderr, "Host allocation failed\n"); return 1; }

    read_exact("data/X_train.bin", h_X, (size_t)TRAIN_SIZE * INPUT_SIZE, sizeof(float));
    read_exact("data/y_train.bin", h_y, TRAIN_SIZE, sizeof(int));
    read_exact("data/W1.bin", h_W1, (size_t)INPUT_SIZE * HIDDEN_SIZE, sizeof(float));
    read_exact("data/b1.bin", h_b1, HIDDEN_SIZE, sizeof(float));
    read_exact("data/W2.bin", h_W2, (size_t)HIDDEN_SIZE * OUTPUT_SIZE, sizeof(float));
    read_exact("data/b2.bin", h_b2, OUTPUT_SIZE, sizeof(float));
    for (int i = 0; i < TRAIN_SIZE * INPUT_SIZE; ++i) h_X[i] = (h_X[i] - MEAN) / STD;

    float *d_X, *d_W1, *d_b1, *d_W2, *d_b2;
    float *d_z1, *d_a1, *d_prob, *d_dz2, *d_da1, *d_dz1;
    float *d_dW1, *d_db1, *d_dW2, *d_db2, *d_losses;
    int *d_y;
    CUDA_CHECK(cudaMalloc((void **)&d_X, (size_t)BATCH_SIZE * INPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_y, BATCH_SIZE * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&d_W1, (size_t)INPUT_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_b1, HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_W2, (size_t)HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_b2, OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_z1, (size_t)BATCH_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_a1, (size_t)BATCH_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_prob, (size_t)BATCH_SIZE * OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_dz2, (size_t)BATCH_SIZE * OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_da1, (size_t)BATCH_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_dz1, (size_t)BATCH_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_dW1, (size_t)INPUT_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_db1, HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_dW2, (size_t)HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_db2, OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_losses, BATCH_SIZE * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_W1, h_W1, (size_t)INPUT_SIZE * HIDDEN_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b1, h_b1, HIDDEN_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W2, h_W2, (size_t)HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b2, h_b2, OUTPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));

    const dim3 block2(16, 16);
    double start_total = now_seconds();
    for (int epoch = 0; epoch < EPOCHS; ++epoch) {
        double epoch_loss = 0.0;
        int batches = (TRAIN_SIZE + BATCH_SIZE - 1) / BATCH_SIZE;
        for (int batch = 0; batch < batches; ++batch) {
            int offset = batch * BATCH_SIZE;
            int n = TRAIN_SIZE - offset;
            if (n > BATCH_SIZE) n = BATCH_SIZE;
            CUDA_CHECK(cudaMemcpy(d_X, h_X + (size_t)offset * INPUT_SIZE, (size_t)n * INPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_y, h_y + offset, (size_t)n * sizeof(int), cudaMemcpyHostToDevice));

            matmul_ab_kernel<<<grid_2d(n, HIDDEN_SIZE, block2), block2>>>(d_X, d_W1, d_z1, n, INPUT_SIZE, HIDDEN_SIZE);
            bias_add_kernel<<<(n * HIDDEN_SIZE + THREADS - 1) / THREADS, THREADS>>>(d_z1, d_b1, n, HIDDEN_SIZE);
            relu_forward_kernel<<<(n * HIDDEN_SIZE + THREADS - 1) / THREADS, THREADS>>>(d_z1, d_a1, n * HIDDEN_SIZE);
            matmul_ab_kernel<<<grid_2d(n, OUTPUT_SIZE, block2), block2>>>(d_a1, d_W2, d_prob, n, HIDDEN_SIZE, OUTPUT_SIZE);
            bias_add_kernel<<<(n * OUTPUT_SIZE + THREADS - 1) / THREADS, THREADS>>>(d_prob, d_b2, n, OUTPUT_SIZE);
            softmax_rows_kernel<<<(n + THREADS - 1) / THREADS, THREADS>>>(d_prob, n, OUTPUT_SIZE);
            loss_per_sample_kernel<<<(n + THREADS - 1) / THREADS, THREADS>>>(d_prob, d_y, d_losses, n, OUTPUT_SIZE);
            CUDA_CHECK(cudaGetLastError());
            float h_losses[BATCH_SIZE] = {0};
            CUDA_CHECK(cudaMemcpy(h_losses, d_losses, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) epoch_loss += h_losses[i] / (double)n;

            output_gradient_kernel<<<(n + THREADS - 1) / THREADS, THREADS>>>(d_prob, d_y, d_dz2, n, OUTPUT_SIZE);
            matmul_at_b_kernel<<<grid_2d(HIDDEN_SIZE, OUTPUT_SIZE, block2), block2>>>(d_a1, d_dz2, d_dW2, n, HIDDEN_SIZE, OUTPUT_SIZE);
            bias_gradient_kernel<<<(OUTPUT_SIZE + THREADS - 1) / THREADS, THREADS>>>(d_dz2, d_db2, n, OUTPUT_SIZE);
            matmul_a_bt_kernel<<<grid_2d(n, HIDDEN_SIZE, block2), block2>>>(d_dz2, d_W2, d_da1, n, OUTPUT_SIZE, HIDDEN_SIZE);
            relu_backward_kernel<<<(n * HIDDEN_SIZE + THREADS - 1) / THREADS, THREADS>>>(d_z1, d_da1, d_dz1, n * HIDDEN_SIZE);
            matmul_at_b_kernel<<<grid_2d(INPUT_SIZE, HIDDEN_SIZE, block2), block2>>>(d_X, d_dz1, d_dW1, n, INPUT_SIZE, HIDDEN_SIZE);
            bias_gradient_kernel<<<(HIDDEN_SIZE + THREADS - 1) / THREADS, THREADS>>>(d_dz1, d_db1, n, HIDDEN_SIZE);

            sgd_update_kernel<<<((INPUT_SIZE * HIDDEN_SIZE) + THREADS - 1) / THREADS, THREADS>>>(d_W1, d_dW1, INPUT_SIZE * HIDDEN_SIZE, LEARNING_RATE);
            sgd_update_kernel<<<(HIDDEN_SIZE + THREADS - 1) / THREADS, THREADS>>>(d_b1, d_db1, HIDDEN_SIZE, LEARNING_RATE);
            sgd_update_kernel<<<((HIDDEN_SIZE * OUTPUT_SIZE) + THREADS - 1) / THREADS, THREADS>>>(d_W2, d_dW2, HIDDEN_SIZE * OUTPUT_SIZE, LEARNING_RATE);
            sgd_update_kernel<<<(OUTPUT_SIZE + THREADS - 1) / THREADS, THREADS>>>(d_b2, d_db2, OUTPUT_SIZE, LEARNING_RATE);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        printf("Epoch %d loss: %.4f\n", epoch, epoch_loss / batches);
    }
    printf("Total training time: %.3f seconds\n", now_seconds() - start_total);

    cudaFree(d_X); cudaFree(d_y); cudaFree(d_W1); cudaFree(d_b1); cudaFree(d_W2); cudaFree(d_b2);
    cudaFree(d_z1); cudaFree(d_a1); cudaFree(d_prob); cudaFree(d_dz2); cudaFree(d_da1); cudaFree(d_dz1);
    cudaFree(d_dW1); cudaFree(d_db1); cudaFree(d_dW2); cudaFree(d_db2); cudaFree(d_losses);
    free(h_X); free(h_y); free(h_W1); free(h_b1); free(h_W2); free(h_b2);
    return 0;
}
