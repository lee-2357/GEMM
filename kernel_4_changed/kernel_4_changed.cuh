#pragma once
#include <cuda_runtime.h>

template<int BM, int BN, int BK, int TM, int TN>
__global__ void mysgemm_v4(
    int M, int N, int K, float alpha,
    const float* A, const float* B, float beta, float* C)
{
    static_assert(BM > 0 && BN > 0 && BK > 0 && TM > 0 && TN > 0);
    constexpr int NX = (BN - 1) / TN + 1; // NX = CEIL_DIV(BN, TN);  NX是横向thread的个数
    static_assert(NX * ((BM - 1) / TM + 1) <= 1024); // (BM -1 ) / TM +1 = CEIL_DIV(BM,TM);
    // check if threads > 1024, if >1024 , then do not complie

    int tid = threadIdx.x, tx = tid % NX * TN, ty = tid / NX * TM; // tx和ty同时指向这个thread开始的地方，tid是block中第几个thread
    size_t row0 = size_t(blockIdx.y) * BM, col0 = size_t(blockIdx.x) * BN; // 指的是这个block开始的地方
    __shared__ float As[BM * BK], Bs[BK * BN]; // A_shared  B_shared
    float tmp[TM][TN] = {};

    for (size_t k0 = 0; k0 < size_t(K); k0 += BK) { // k0每次更新都是指向当前block的第一个entry
        // 按元素编号合作加载，越过矩阵边界的部分补零。
        for (size_t p = tid; p < size_t(BM) * BK; p += blockDim.x) { // block should be 1D, size_t(BM)*BK = num of As's entries
            // p 每次更新指向的都是当前thread 指向的元素
            size_t r = row0 + p / BK, c = k0 + p % BK; // 计算当前thread指向的纵向和横向的结果
            As[p] = (r < size_t(M) && c < size_t(K)) ? A[r * K + c] : 0.f; // 这种写法会不会出现warp divergence?, 是否需要调用cuda比如cp.async (such as) 
        }
        for (size_t p = tid; p < size_t(BK) * BN; p += blockDim.x) {
            size_t r = k0 + p / BN, c = col0 + p % BN;
            Bs[p] = (r < size_t(K) && c < size_t(N)) ? B[r * N + c] : 0.f;
        }
        __syncthreads(); // 所有输入准备好后，才能计算。

        #pragma unroll
        for (int k = 0; k < BK; ++k)
            #pragma unroll
            for (int j = 0; j < TM; ++j)
                #pragma unroll
                for (int l = 0; l < TN; ++l)
                    if (ty + j < BM && tx + l < BN)
                        tmp[j][l] += As[(ty + j) * BK + k] * Bs[k * BN + tx + l]; // tmp[j][l] += As[ty + j][k] * Bs[k][tx + l];

        __syncthreads(); // 所有线程读完后，才能覆盖共享内存。
    }

    for (int j = 0; j < TM; ++j)
        for (int l = 0; l < TN; ++l) {
            size_t r = row0 + ty + j, c = col0 + tx + l;
            if (ty + j < BM && tx + l < BN && r < size_t(M) && c < size_t(N)) {
                size_t p = r * N + c;
                C[p] = alpha * tmp[j][l] + (beta == 0.f ? 0.f : beta * C[p]);
            }
        }
}

template<int BM, int BN, int BK, int TM, int TN>
cudaError_t launch_mysgemm_v4(
    int M, int N, int K, float alpha,
    const float* A, const float* B, float beta, float* C)
{
    static_assert(BM > 0 && BN > 0 && BK > 0 && TM > 0 && TN > 0);
    if (M < 0 || N < 0 || K < 0) return cudaErrorInvalidValue;
    if (M == 0 || N == 0) return cudaSuccess;

    // 一维 block，二维 grid；线程分组和矩阵分块均向上取整。
    dim3 block(((BM - 1) / TM + 1) * ((BN - 1) / TN + 1));
    dim3 grid((N - 1) / BN + 1, (M - 1) / BM + 1);
    mysgemm_v4<BM, BN, BK, TM, TN>
        <<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
    return cudaGetLastError();
}