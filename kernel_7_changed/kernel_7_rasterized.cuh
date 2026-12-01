#pragma once
#include <cuda_runtime.h>
#include "cutlass_rasterization/threadblock_swizzle.h"

// 非负整数 a、正整数 b 的向上取整除法。
#define CEIL_DIV(a, b) ((a) / (b) + ((a) % (b) != 0))

template<int BM, int BN, int BK, int TM, int TN, int SwizzleWidth = 4>
__global__ void mysgemm_v7_rasterized(
    int M, int N, int K, float alpha,
    const float* A, const float* B, float beta, float* C, int log_tile)
{
    static_assert(BM > 0 && BN > 0 && BK > 0 && TM > 0 && TN > 0);

    // BM、TM 对应 y（行）；BN、TN 对应 x（列）。
    constexpr int THREADS_X = CEIL_DIV(BN, TN);
    constexpr int THREADS_Y = CEIL_DIV(BM, TM);
    constexpr int NT = THREADS_X * THREADS_Y;
    constexpr int LA = CEIL_DIV(BM * BK, NT);
    constexpr int LB = CEIL_DIV(BK * BN, NT);
    static_assert(NT <= 1024);

    const int tid = threadIdx.x;
    const int thread_x = (tid % THREADS_X) * TN;
    const int thread_y = (tid / THREADS_X) * TM; // 指向当前thread的初始方向
    using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SwizzleWidth>;
    const auto tile = Swizzle::get_tile_offset(log_tile);
    // Padding CTAs must return uniformly before any barrier.
    if (tile.m() >= CEIL_DIV(M, BM) || tile.n() >= CEIL_DIV(N, BN)) return;
    const size_t block_x = size_t(tile.n()) * BN;
    const size_t block_y = size_t(tile.m()) * BM;

    __shared__ float As[2][BM * BK], Bs[2][BK * BN];
    float ar[LA], br[LB]; // 下一 tile 的搬运寄存器
    float af[TM], bf[TN]; // 当前计算使用的片段
    float acc[TM][TN] = {};

    // Global → 寄存器：按元素编号分工，矩阵边界外补零。
    auto prefetch = [&](size_t k0) {
        #pragma unroll
        for (int q = 0; q < LA; ++q) {
            size_t p = size_t(q) * NT + tid;
            ar[q] = 0.f;
            if (p < size_t(BM) * BK) {
                size_t y = block_y + p / BK;
                size_t x = k0 + p % BK;
                if (y < size_t(M) && x < size_t(K))
                    ar[q] = A[y * K + x];
            }
        }
        #pragma unroll
        for (int q = 0; q < LB; ++q) {
            size_t p = size_t(q) * NT + tid;
            br[q] = 0.f;
            if (p < size_t(BK) * BN) {
                size_t y = k0 + p / BN;
                size_t x = block_x + p % BN;
                if (y < size_t(K) && x < size_t(N))
                    br[q] = B[y * N + x];
            }
        }
    };

    // 寄存器 → 指定的共享内存缓冲区。
    auto publish = [&](int buffer) {
        #pragma unroll
        for (int q = 0; q < LA; ++q) {
            size_t p = size_t(q) * NT + tid;
            if (p < size_t(BM) * BK) As[buffer][p] = ar[q];
        }
        #pragma unroll
        for (int q = 0; q < LB; ++q) {
            size_t p = size_t(q) * NT + tid;
            if (p < size_t(BK) * BN) Bs[buffer][p] = br[q];
        }
    };

    int current = 0;
    if (K > 0) {
        prefetch(0);
        publish(current);
        __syncthreads();
    }

    for (size_t k0 = 0; k0 < size_t(K); k0 += BK) {
        bool has_next = k0 + BK < size_t(K);
        if (has_next) prefetch(k0 + BK); // 提前加载下一 tile

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int y = 0; y < TM; ++y)
                af[y] = thread_y + y < BM
                    ? As[current][(thread_y + y) * BK + k] : 0.f;

            #pragma unroll
            for (int x = 0; x < TN; ++x)
                bf[x] = thread_x + x < BN
                    ? Bs[current][k * BN + thread_x + x] : 0.f;

            #pragma unroll
            for (int y = 0; y < TM; ++y)
                #pragma unroll
                for (int x = 0; x < TN; ++x)
                    acc[y][x] += af[y] * bf[x];
        }

        if (has_next) {
            publish(current ^ 1);
            __syncthreads(); // 下一 tile 就绪，旧 tile 读取完成
            current ^= 1;
        }
    }

    for (int y = 0; y < TM; ++y)
        for (int x = 0; x < TN; ++x) {
            size_t global_y = block_y + thread_y + y;
            size_t global_x = block_x + thread_x + x;
            if (thread_y + y < BM && thread_x + x < BN &&
                global_y < size_t(M) && global_x < size_t(N)) {
                size_t p = global_y * N + global_x;
                C[p] = alpha * acc[y][x]
                     + (beta == 0.f ? 0.f : beta * C[p]);
            }
        }
}

template<int BM, int BN, int BK, int TM, int TN, int SwizzleWidth = 4>
cudaError_t launch_mysgemm_v7_rasterized(
    int M, int N, int K, float alpha,
    const float* A, const float* B, float beta, float* C)
{
    static_assert(BM > 0 && BN > 0 && BK > 0 && TM > 0 && TN > 0);
    constexpr int THREADS_X = CEIL_DIV(BN, TN);
    constexpr int THREADS_Y = CEIL_DIV(BM, TM);
    constexpr int NT = THREADS_X * THREADS_Y;
    static_assert(NT <= 1024);

    if (M < 0 || N < 0 || K < 0) return cudaErrorInvalidValue;
    if (M == 0 || N == 0) return cudaSuccess;

    // block 仍是一维，逻辑上将线程映射到 x、y 两个方向。
    dim3 block(NT);
    using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SwizzleWidth>;
    auto tiled = Swizzle::get_tiled_shape({M,N,K}, {BM,BN,BK}, 1);
    dim3 grid = Swizzle::get_grid_shape(tiled);
    int log_tile = Swizzle::get_log_tile(tiled);
    mysgemm_v7_rasterized<BM, BN, BK, TM, TN, SwizzleWidth>
        <<<grid, block>>>(M, N, K, alpha, A, B, beta, C, log_tile);
    return cudaGetLastError();
}