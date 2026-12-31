// Adding up (or taking the maximum of) one value per thread
#pragma once
#include "common.h"

// 32 threads -> one sum, in five steps. Lane 0 holds the answer.
__device__ __forceinline__ float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

__device__ __forceinline__ float warpReduceMax(float val) {
    for (int offset = 16; offset > 0; offset /= 2)
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    return val;
}

// Many warps -> one sum. The answer is in smem[0].
__device__ __forceinline__ void blockReduceSum(float val, float* smem) {
    int tid = threadIdx.x;

    // Stage 1: every warp makes its own sum
    val = warpReduceSum(val);
    if (tid % 32 == 0) smem[tid / 32] = val;
    __syncthreads();

    // Stage 2: the first warp adds the warp sums
    val = (tid < blockDim.x / 32) ? smem[tid] : 0.0f;
    if (tid / 32 == 0) val = warpReduceSum(val);
    if (tid == 0) smem[0] = val;
    __syncthreads();
}

// The same two stages, with max instead of plus
__device__ __forceinline__ void blockReduceMax(float val, float* smem) {
    int tid = threadIdx.x;

    val = warpReduceMax(val);
    if (tid % 32 == 0) smem[tid / 32] = val;
    __syncthreads();

    val = (tid < blockDim.x / 32) ? smem[tid] : -INFINITY;
    if (tid / 32 == 0) val = warpReduceMax(val);
    if (tid == 0) smem[0] = val;
    __syncthreads();
}
