#define _POSIX_C_SOURCE 199309L
/* Manual single-threaded CPU implementation of the chapter's MNIST MLP. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>

#define INPUT_SIZE 784
#define HIDDEN_SIZE 256
#define OUTPUT_SIZE 10
#define BATCH_SIZE 8
#define EPOCHS 10
#define TRAIN_SIZE 10000
#define LEARNING_RATE 0.01f
#define MEAN 0.1307f
#define STD 0.3081f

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
        fprintf(stderr, "Short read from %s: expected %zu elements, got %zu\n", path, count, got);
        exit(EXIT_FAILURE);
    }
}

/* Row-major C = A(m x n) @ B(n x k). */
static void matmul(const float *A, const float *B, float *C, int m, int n, int k) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < k; ++j) {
            float sum = 0.0f;
            for (int l = 0; l < n; ++l)
                sum += A[i * n + l] * B[l * k + j];
            C[i * k + j] = sum;
        }
    }
}

/* Row-major C(n x k) = A(m x n)^T @ B(m x k). */
static void matmul_at_b(const float *A, const float *B, float *C, int m, int n, int k) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < k; ++j) {
            float sum = 0.0f;
            for (int l = 0; l < m; ++l)
                sum += A[l * n + i] * B[l * k + j];
            C[i * k + j] = sum;
        }
    }
}

/* Row-major C(m x k) = A(m x n) @ B(k x n)^T. */
static void matmul_a_bt(const float *A, const float *B, float *C, int m, int n, int k) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < k; ++j) {
            float sum = 0.0f;
            for (int l = 0; l < n; ++l)
                sum += A[i * n + l] * B[j * n + l];
            C[i * k + j] = sum;
        }
    }
}

static void add_bias(float *x, const float *bias, int batch, int width) {
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < width; ++j)
            x[b * width + j] += bias[j];
}

static void relu_forward(float *x, int n) {
    for (int i = 0; i < n; ++i) if (x[i] < 0.0f) x[i] = 0.0f;
}

static void softmax_rows(float *x, int batch, int width) {
    for (int b = 0; b < batch; ++b) {
        float maxv = x[b * width];
        for (int j = 1; j < width; ++j)
            if (x[b * width + j] > maxv) maxv = x[b * width + j];
        float sum = 0.0f;
        for (int j = 0; j < width; ++j) {
            x[b * width + j] = expf(x[b * width + j] - maxv);
            sum += x[b * width + j];
        }
        for (int j = 0; j < width; ++j) {
            float p = x[b * width + j] / sum;
            x[b * width + j] = p < 1e-7f ? 1e-7f : p;
        }
    }
}

static float cross_entropy(const float *prob, const int *labels, int batch) {
    float loss = 0.0f;
    for (int b = 0; b < batch; ++b) {
        float p = prob[b * OUTPUT_SIZE + labels[b]];
        if (p < 1e-7f) p = 1e-7f;
        loss -= logf(p);
    }
    return loss / (float)batch;
}

static void train_batch(
    const float *x, const int *labels,
    float *W1, float *b1, float *W2, float *b2,
    float *z1, float *a1, float *probs,
    float *dz2, float *da1, float *dz1,
    float *dW1, float *db1, float *dW2, float *db2,
    int batch, float *loss_out
) {
    matmul(x, W1, z1, batch, INPUT_SIZE, HIDDEN_SIZE);
    add_bias(z1, b1, batch, HIDDEN_SIZE);
    memcpy(a1, z1, (size_t)batch * HIDDEN_SIZE * sizeof(float));
    relu_forward(a1, batch * HIDDEN_SIZE);

    matmul(a1, W2, probs, batch, HIDDEN_SIZE, OUTPUT_SIZE);
    add_bias(probs, b2, batch, OUTPUT_SIZE);
    softmax_rows(probs, batch, OUTPUT_SIZE);
    *loss_out = cross_entropy(probs, labels, batch);

    for (int b = 0; b < batch; ++b) {
        for (int j = 0; j < OUTPUT_SIZE; ++j)
            dz2[b * OUTPUT_SIZE + j] = probs[b * OUTPUT_SIZE + j];
        dz2[b * OUTPUT_SIZE + labels[b]] -= 1.0f;
        for (int j = 0; j < OUTPUT_SIZE; ++j)
            dz2[b * OUTPUT_SIZE + j] /= (float)batch;
    }

    matmul_at_b(a1, dz2, dW2, batch, HIDDEN_SIZE, OUTPUT_SIZE);
    for (int j = 0; j < OUTPUT_SIZE; ++j) {
        float sum = 0.0f;
        for (int b = 0; b < batch; ++b) sum += dz2[b * OUTPUT_SIZE + j];
        db2[j] = sum;
    }

    matmul_a_bt(dz2, W2, da1, batch, OUTPUT_SIZE, HIDDEN_SIZE);
    for (int i = 0; i < batch * HIDDEN_SIZE; ++i)
        dz1[i] = da1[i] * (z1[i] > 0.0f ? 1.0f : 0.0f);

    matmul_at_b(x, dz1, dW1, batch, INPUT_SIZE, HIDDEN_SIZE);
    for (int j = 0; j < HIDDEN_SIZE; ++j) {
        float sum = 0.0f;
        for (int b = 0; b < batch; ++b) sum += dz1[b * HIDDEN_SIZE + j];
        db1[j] = sum;
    }

    for (int i = 0; i < INPUT_SIZE * HIDDEN_SIZE; ++i) W1[i] -= LEARNING_RATE * dW1[i];
    for (int i = 0; i < HIDDEN_SIZE; ++i) b1[i] -= LEARNING_RATE * db1[i];
    for (int i = 0; i < HIDDEN_SIZE * OUTPUT_SIZE; ++i) W2[i] -= LEARNING_RATE * dW2[i];
    for (int i = 0; i < OUTPUT_SIZE; ++i) b2[i] -= LEARNING_RATE * db2[i];
}

int main(void) {
    float *X = (float *)malloc((size_t)TRAIN_SIZE * INPUT_SIZE * sizeof(float));
    int *y = (int *)malloc((size_t)TRAIN_SIZE * sizeof(int));
    float *W1 = (float *)malloc((size_t)INPUT_SIZE * HIDDEN_SIZE * sizeof(float));
    float *b1 = (float *)malloc(HIDDEN_SIZE * sizeof(float));
    float *W2 = (float *)malloc((size_t)HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float));
    float *b2 = (float *)malloc(OUTPUT_SIZE * sizeof(float));
    if (!X || !y || !W1 || !b1 || !W2 || !b2) { fprintf(stderr, "Host allocation failed\n"); return 1; }

    read_exact("data/X_train.bin", X, (size_t)TRAIN_SIZE * INPUT_SIZE, sizeof(float));
    read_exact("data/y_train.bin", y, TRAIN_SIZE, sizeof(int));
    read_exact("data/W1.bin", W1, (size_t)INPUT_SIZE * HIDDEN_SIZE, sizeof(float));
    read_exact("data/b1.bin", b1, HIDDEN_SIZE, sizeof(float));
    read_exact("data/W2.bin", W2, (size_t)HIDDEN_SIZE * OUTPUT_SIZE, sizeof(float));
    read_exact("data/b2.bin", b2, OUTPUT_SIZE, sizeof(float));
    for (int i = 0; i < TRAIN_SIZE * INPUT_SIZE; ++i) X[i] = (X[i] - MEAN) / STD;

    const int hidden_count = BATCH_SIZE * HIDDEN_SIZE;
    const int output_count = BATCH_SIZE * OUTPUT_SIZE;
    float *xb = (float *)malloc((size_t)BATCH_SIZE * INPUT_SIZE * sizeof(float));
    int *yb = (int *)malloc(BATCH_SIZE * sizeof(int));
    float *z1 = (float *)malloc((size_t)hidden_count * sizeof(float));
    float *a1 = (float *)malloc((size_t)hidden_count * sizeof(float));
    float *probs = (float *)malloc((size_t)output_count * sizeof(float));
    float *dz2 = (float *)malloc((size_t)output_count * sizeof(float));
    float *da1 = (float *)malloc((size_t)hidden_count * sizeof(float));
    float *dz1 = (float *)malloc((size_t)hidden_count * sizeof(float));
    float *dW1 = (float *)malloc((size_t)INPUT_SIZE * HIDDEN_SIZE * sizeof(float));
    float *db1 = (float *)malloc(HIDDEN_SIZE * sizeof(float));
    float *dW2 = (float *)malloc((size_t)HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float));
    float *db2 = (float *)malloc(OUTPUT_SIZE * sizeof(float));
    if (!xb || !yb || !z1 || !a1 || !probs || !dz2 || !da1 || !dz1 || !dW1 || !db1 || !dW2 || !db2) {
        fprintf(stderr, "Workspace allocation failed\n"); return 1;
    }

    double start = now_seconds();
    for (int epoch = 0; epoch < EPOCHS; ++epoch) {
        double total_loss = 0.0;
        int batches = (TRAIN_SIZE + BATCH_SIZE - 1) / BATCH_SIZE;
        for (int batch = 0; batch < batches; ++batch) {
            int offset = batch * BATCH_SIZE;
            int n = TRAIN_SIZE - offset;
            if (n > BATCH_SIZE) n = BATCH_SIZE;
            memcpy(xb, X + (size_t)offset * INPUT_SIZE, (size_t)n * INPUT_SIZE * sizeof(float));
            memcpy(yb, y + offset, (size_t)n * sizeof(int));
            float loss = 0.0f;
            train_batch(xb, yb, W1, b1, W2, b2, z1, a1, probs, dz2, da1, dz1,
                        dW1, db1, dW2, db2, n, &loss);
            total_loss += loss;
        }
        printf("Epoch %d loss: %.4f\n", epoch, total_loss / batches);
    }
    printf("Total training time: %.3f seconds\n", now_seconds() - start);

    free(X); free(y); free(W1); free(b1); free(W2); free(b2);
    free(xb); free(yb); free(z1); free(a1); free(probs); free(dz2); free(da1); free(dz1);
    free(dW1); free(db1); free(dW2); free(db2);
    return 0;
}
