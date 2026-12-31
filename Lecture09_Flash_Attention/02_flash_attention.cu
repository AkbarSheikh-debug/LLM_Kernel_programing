// Lecture 09, Demo 2: standard attention and Flash Attention
// Build: nvcc -O3 02_flash_attention.cu -o flash
// Run:   ./flash           (or ./flash 1000 4 for N = 1000 tokens and 4 heads)
#include "common.h"
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

// ---------------------------------------------------------------
// Standard attention: three kernels, and a complete N x N matrix S
// ---------------------------------------------------------------

// Kernel 1: S = Q x K^T. One thread calculates one score.
__global__ void naive_scores(const float* Q, const float* K, float* S, int N, int d, float scale) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < d; k++)
            sum += Q[row * d + k] * K[col * d + k];
        S[row * N + col] = sum * scale;
    }
}

// Kernel 2: P = softmax(S). One thread takes one row.
__global__ void naive_softmax(float* S, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N) {
        float* row_ptr = S + row * N;

        float max_val = -INFINITY;
        for (int i = 0; i < N; i++)
            max_val = fmaxf(max_val, row_ptr[i]);

        float sum = 0.0f;
        for (int i = 0; i < N; i++) {
            row_ptr[i] = expf(row_ptr[i] - max_val);
            sum += row_ptr[i];
        }

        for (int i = 0; i < N; i++)
            row_ptr[i] /= sum;
    }
}

// Kernel 3: O = P x V. One thread calculates one output number.
__global__ void naive_output(const float* P, const float* V, float* O, int N, int d) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < d) {
        float sum = 0.0f;
        for (int j = 0; j < N; j++)
            sum += P[row * N + j] * V[j * d + col];
        O[row * d + col] = sum;
    }
}

// ---------------------------------------------------------------
// Flash Attention: one kernel, and S never leaves the chip
// ---------------------------------------------------------------
const int d = 64;    // head dimension
const int Br = 32;   // Query rows in one tile
const int Bc = 64;   // Key and Value rows in one tile

// How many bytes of shared memory one block needs
const int SMEM_BYTES = (Br * d + 2 * Bc * d + Br * Bc) * sizeof(half) +
                       (Br * Bc + 2 * Br * d + 3 * Br) * sizeof(float);

__global__ void flash_attention(const half* Q, const half* K, const half* V, float* O, int N, float scale) {
    // One big piece of shared memory, cut into small buffers
    extern __shared__ __align__(32) char smem_raw[];
    half* Qi = reinterpret_cast<half*>(smem_raw);               // Query tile       Br x d
    half* Kj = Qi + Br * d;                                     // Key tile         Bc x d
    half* Vj = Kj + Bc * d;                                     // Value tile       Bc x d
    half* Pij = Vj + Bc * d;                                    // exp(S) in FP16   Br x Bc
    float* Sij = reinterpret_cast<float*>(Pij + Br * Bc);       // scores in FP32   Br x Bc
    float* temp_pv = Sij + Br * Bc;                             // P x V, one tile  Br x d
    float* Oi = temp_pv + Br * d;                               // running output   Br x d
    float* mi = Oi + Br * d;                                    // running maximum  Br
    float* li = mi + Br;                                        // running sum      Br
    float* alpha = li + Br;                                     // correction       Br

    // One block owns 32 complete Query rows of one head
    int tid = threadIdx.x;
    int row_offset = blockIdx.x * Br;
    size_t head_offset = (size_t)blockIdx.y * N * d;
    Q += head_offset;
    K += head_offset;
    V += head_offset;
    O += head_offset;

    // 256 threads = 8 warps. Every warp owns one 16 x 16 piece of a 32 x 64 tile.
    int warp_id = tid / 32;
    int warp_row = (warp_id / 4) * 16;
    int warp_col = (warp_id % 4) * 16;

    // Load the Query tile, and start with an empty result
    for (int idx = tid; idx < Br * d; idx += blockDim.x) {
        int r = idx / d;
        int c = idx % d;
        Qi[idx] = (row_offset + r < N) ? Q[(row_offset + r) * d + c] : __float2half(0.0f);
        Oi[idx] = 0.0f;
    }
    if (tid < Br) {
        mi[tid] = -INFINITY;
        li[tid] = 0.0f;
    }
    __syncthreads();

    // March over the complete sequence, one Key/Value tile after another
    int Tc = CEIL_DIV(N, Bc);
    for (int j = 0; j < Tc; j++) {
        int col_offset = j * Bc;

        // Load one Key tile and one Value tile
        for (int idx = tid; idx < Bc * d; idx += blockDim.x) {
            int r = idx / d;
            int c = idx % d;
            bool inside = col_offset + r < N;
            Kj[idx] = inside ? K[(col_offset + r) * d + c] : __float2half(0.0f);
            Vj[idx] = inside ? V[(col_offset + r) * d + c] : __float2half(0.0f);
        }
        __syncthreads();

        // Step 1: S = Qi x Kj^T with Tensor Cores
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);

            for (int k = 0; k < d; k += 16) {
                wmma::load_matrix_sync(a_frag, Qi + warp_row * d + k, d);
                wmma::load_matrix_sync(b_frag, Kj + warp_col * d + k, d);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(Sij + warp_row * Bc + warp_col, c_frag, Bc, wmma::mem_row_major);
        }
        __syncthreads();

        // Scale the scores, and hide the places after the end of the sequence
        for (int idx = tid; idx < Br * Bc; idx += blockDim.x) {
            int c = idx % Bc;
            Sij[idx] = (col_offset + c < N) ? Sij[idx] * scale : -INFINITY;
        }
        __syncthreads();

        // Step 2: online softmax. One thread takes one row.
        if (tid < Br) {
            float* row = Sij + tid * Bc;

            float row_max = -INFINITY;
            for (int c = 0; c < Bc; c++)
                row_max = fmaxf(row_max, row[c]);

            float old_max = mi[tid];
            float new_max = fmaxf(old_max, row_max);

            float row_sum = 0.0f;
            for (int c = 0; c < Bc; c++) {
                row[c] = expf(row[c] - new_max);
                row_sum += row[c];
            }

            float correction = expf(old_max - new_max);
            li[tid] = correction * li[tid] + row_sum;
            mi[tid] = new_max;
            alpha[tid] = correction;
        }
        __syncthreads();

        // The Tensor Cores want FP16 inputs
        for (int idx = tid; idx < Br * Bc; idx += blockDim.x)
            Pij[idx] = __float2half(Sij[idx]);
        __syncthreads();

        // Step 3: P x Vj with Tensor Cores
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);

            for (int k = 0; k < Bc; k += 16) {
                wmma::load_matrix_sync(a_frag, Pij + warp_row * Bc + k, Bc);
                wmma::load_matrix_sync(b_frag, Vj + k * d + warp_col, d);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(temp_pv + warp_row * d + warp_col, c_frag, d, wmma::mem_row_major);
        }
        __syncthreads();

        // Correct the old output, and add the new part
        for (int idx = tid; idx < Br * d; idx += blockDim.x)
            Oi[idx] = alpha[idx / d] * Oi[idx] + temp_pv[idx];
        __syncthreads();
    }

    // Divide by the final sum, and write to global memory only now
    for (int idx = tid; idx < Br * d; idx += blockDim.x) {
        int r = idx / d;
        int c = idx % d;
        if (row_offset + r < N)
            O[(row_offset + r) * d + c] = Oi[idx] / li[r];
    }
}

int main(int argc, char** argv) {
    int N = argc > 1 ? atoi(argv[1]) : 4096;
    int heads = argc > 2 ? atoi(argv[2]) : 8;
    if (N < 1 || heads < 1) {
        printf("N and heads must be at least 1\n");
        return 1;
    }
    float scale = 1.0f / sqrtf((float)d);
    size_t total = (size_t)heads * N * d;

    // Random Q, K and V. Both versions get exactly the same numbers.
    std::vector<half> hQ(total), hK(total), hV(total);
    std::vector<float> fQ(total), fK(total), fV(total);
    for (size_t i = 0; i < total; i++) {
        hQ[i] = __float2half(4.0f * (rand() / (float)RAND_MAX - 0.5f));
        hK[i] = __float2half(4.0f * (rand() / (float)RAND_MAX - 0.5f));
        hV[i] = __float2half(4.0f * (rand() / (float)RAND_MAX - 0.5f));
        fQ[i] = __half2float(hQ[i]);
        fK[i] = __half2float(hK[i]);
        fV[i] = __half2float(hV[i]);
    }

    // The CPU checks up to 64 rows of the last head
    int rows = std::min(N, 64);
    size_t last = (size_t)(heads - 1) * N * d;
    std::vector<float> cpu((size_t)rows * d);
    std::vector<double> s(N);
    for (int r = 0; r < rows; r++) {
        int row = N - 1 - r;  // start from the end, to test the last tile too
        double m = -1e30, l = 0.0;
        for (int j = 0; j < N; j++) {
            double dot = 0.0;
            for (int k = 0; k < d; k++)
                dot += (double)fQ[last + (size_t)row * d + k] * fK[last + (size_t)j * d + k];
            s[j] = dot * scale;
            m = std::max(m, s[j]);
        }
        std::vector<double> out(d, 0.0);
        for (int j = 0; j < N; j++) {
            double p = std::exp(s[j] - m);
            l += p;
            for (int k = 0; k < d; k++) out[k] += p * fV[last + (size_t)j * d + k];
        }
        for (int k = 0; k < d; k++) cpu[(size_t)r * d + k] = (float)(out[k] / l);
    }
    auto check = [&](const std::vector<float>& O) {
        std::vector<float> part((size_t)rows * d);
        for (int r = 0; r < rows; r++)
            for (int k = 0; k < d; k++) part[(size_t)r * d + k] = O[last + (size_t)(N - 1 - r) * d + k];
        return max_difference(cpu, part);
    };

    half *dQ = to_gpu(hQ), *dK = to_gpu(hK), *dV = to_gpu(hV);
    float *nQ = to_gpu(fQ), *nK = to_gpu(fK), *nV = to_gpu(fV);
    float* dO = to_gpu(std::vector<float>(total, 0.0f));
    float* dS;
    CUDA_CHECK(cudaMalloc(&dS, (size_t)N * N * sizeof(float)));

    printf("N = %d tokens, %d heads, d = %d\n", N, heads, d);
    printf("Complete score matrix, one head:     %10.2f MiB\n", (double)N * N * sizeof(float) / (1 << 20));
    printf("Shared memory of one Flash block:    %10.2f KiB\n\n", SMEM_BYTES / 1024.0);

    // Standard attention: three kernels for every head
    double t1 = time_ms([&] {
        for (int h = 0; h < heads; h++) {
            size_t off = (size_t)h * N * d;
            naive_scores<<<dim3(CEIL_DIV(N, 16), CEIL_DIV(N, 16)), dim3(16, 16)>>>(nQ + off, nK + off, dS, N, d, scale);
            naive_softmax<<<CEIL_DIV(N, 256), 256>>>(dS, N);
            naive_output<<<dim3(CEIL_DIV(d, 16), CEIL_DIV(N, 16)), dim3(16, 16)>>>(dS, nV + off, dO + off, N, d);
        }
    }, 3);
    std::vector<float> O1 = to_cpu(dO, total);
    bool ok = report("1 standard attention", t1, t1, check(O1), 1e-3f);
    CUDA_CHECK(cudaMemset(dO, 0, total * sizeof(float)));

    // Flash Attention needs a bit more than 48 KiB of shared memory, so we ask for it
    CUDA_CHECK(cudaFuncSetAttribute(flash_attention, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
    double t2 = time_ms([&] {
        flash_attention<<<dim3(CEIL_DIV(N, Br), heads), 256, SMEM_BYTES>>>(dQ, dK, dV, dO, N, scale);
    });
    std::vector<float> O2 = to_cpu(dO, total);
    float diff = std::max(check(O2), max_difference(O1, O2));
    ok &= report("2 Flash Attention", t2, t1, diff, 5e-3f);

    printf("Biggest difference between the two: %.5f\n", max_difference(O1, O2));
    printf("%s\n", ok ? "PASS: both versions give the same answer" : "MISMATCH");
    return ok ? 0 : 1;
}
