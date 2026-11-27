#pragma once
#include <cuda_runtime.h>

// 非负整数 a、正整数 b 的向上取整除法。
#define CEIL_DIV(a, b) ((a) / (b) + ((a) % (b) != 0))

template<int BM, int BN, int BK, int TM, int TN>
__global__ void mysgemm_v8(
    int M, int N, int K, float alpha,
    const float* A, const float* B, float beta, float* C, int chunks, bool partial)
{
    static_assert(BM > 0 && BN > 0 && BK > 0 && TM > 0 && TN > 0);

    // BM、TM 对应 y（行）；BN、TN 对应 x（列）。
    constexpr int THREADS_X = CEIL_DIV(BN, TN);
    constexpr int THREADS_Y = CEIL_DIV(BM, TM);
    constexpr int NT = THREADS_X * THREADS_Y; // NT为总的thread个数
    // 
    constexpr int LA = CEIL_DIV(BM * BK, NT); // LA，是A每个thread需要计算的entries的个数吗，如果是的话，也感觉有点问题
    constexpr int LB = CEIL_DIV(BK * BN, NT); // 同上
    static_assert(NT <= 1024);

    const int tid = threadIdx.x;
    const int thread_x = tid % THREADS_X;
    const int thread_y = (tid / THREADS_X) * TM;
    // block_x block_y指向的是C矩阵的开始的元素
    const size_t block_x = size_t(blockIdx.x) * BN;
    const size_t block_y = size_t(blockIdx.y) * BM;

    __shared__ float As[2][BM * (BK + 1)], Bs[2][BK * BN];
    float ar[LA], br[LB]; // 下一 tile 的搬运寄存器
    float af[TM], bf[TN]; // 当前计算使用的片段
    float acc[TM][TN] = {};
    const size_t begin = size_t(blockIdx.z) * chunks;
    const size_t end = min(size_t(K), begin + size_t(chunks));
    if (partial) C += size_t(blockIdx.z) * M * N;

    // Global → 寄存器：按元素编号分工，矩阵边界外补零。
    auto prefetch = [&](size_t k0) {
        #pragma unroll
        for (int q = 0; q < LA; ++q) {
            size_t p = size_t(q) * NT + tid;
            ar[q] = 0.f;
            if (p < size_t(BM) * BK) {
                size_t y = block_y + p / BK;
                size_t x = k0 + p % BK;
                if (y < size_t(M) && x < end)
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
                if (y < end && x < size_t(N))
                    br[q] = B[y * N + x];
            }
        }
    };

    // 寄存器 → 指定的共享内存缓冲区。
    auto publish = [&](int buffer) {
        #pragma unroll
        for (int q = 0; q < LA; ++q) {
            size_t p = size_t(q) * NT + tid;
            if (p < size_t(BM) * BK) As[buffer][(p / BK) * (BK + 1) + p % BK] = ar[q];
        }
        #pragma unroll
        for (int q = 0; q < LB; ++q) {
            size_t p = size_t(q) * NT + tid;
            if (p < size_t(BK) * BN) Bs[buffer][p] = br[q];
        }
    };

    int current = 0;
    if (begin < end) {
        prefetch(begin);
        publish(current);
        __syncthreads();
    }

    for (size_t k0 = begin; k0 < end; k0 += BK) {
        bool has_next = k0 + BK < end;
        if (has_next) prefetch(k0 + BK); // 提前加载下一 tile

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int y = 0; y < TM; ++y)
                af[y] = thread_y + y < BM
                    ? As[current][(thread_y + y) * (BK + 1) + k] : 0.f;

            #pragma unroll
            for (int x = 0; x < TN; ++x)
                bf[x] = thread_x + x * THREADS_X < BN
                    ? Bs[current][k * BN + thread_x + x * THREADS_X] : 0.f;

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
            size_t global_x = block_x + thread_x + x * THREADS_X;
            if (thread_y + y < BM && thread_x + x * THREADS_X < BN &&
                global_y < size_t(M) && global_x < size_t(N)) {
                size_t p = global_y * N + global_x;
                C[p] = partial ? acc[y][x] : alpha * acc[y][x]
                     + (beta == 0.f ? 0.f : beta * C[p]);
            }
        }
}


// Workspace belongs to the caller. Reuse it across invocations; no allocation in launch.
inline size_t mysgemm_v8_workspace_elements(int M,int N,int K) {
    if(M<=0 || N<=0 || K<16384 || N>32) return 0;
    return size_t(M)*N*((K-1)/4096+1);
}
__global__ void reduce_v8(int M,int N,int parts,float alpha,float beta,const float* W,float* C) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x, count=size_t(M)*N;
    if(i>=count)return;
    // Deterministic ordered FP32 reduction. Apply beta exactly once.
    float sum=0;for(int p=0;p<parts;++p)sum+=W[size_t(p)*count+i];
    C[i]=alpha*sum+(beta==0.f?0.f:beta*C[i]);
}
template<int BM,int BN,int BK,int TM,int TN>
inline cudaError_t run_v8(int M,int N,int K,float alpha,const float* A,const float* B,float beta,float* C,float* workspace,size_t capacity) {
    size_t required=mysgemm_v8_workspace_elements(M,N,K);
    if(required && (!workspace || capacity<required))return cudaErrorInvalidValue;
    int chunk=required?4096:(K>0?K:1),parts=required?(K-1)/chunk+1:1;
    dim3 grid((N-1)/BN+1,(M-1)/BM+1,parts);
    mysgemm_v8<BM,BN,BK,TM,TN><<<grid,((BN-1)/TN+1)*((BM-1)/TM+1)>>>(M,N,K,alpha,A,B,beta,required?workspace:C,chunk,required!=0);
    cudaError_t e=cudaGetLastError();if(e!=cudaSuccess)return e;
    if(required){reduce_v8<<<(size_t(M)*N+255)/256,256>>>(M,N,parts,alpha,beta,workspace,C);return cudaGetLastError();}
    return cudaSuccess;
}
inline cudaError_t launch_mysgemm_v8(int M,int N,int K,float alpha,const float* A,const float* B,float beta,float* C,float* workspace,size_t capacity) {
    if(M<0||N<0||K<0)return cudaErrorInvalidValue;
    if(M==0||N==0)return cudaSuccess;
    if(N<=32)return run_v8<64,32,16,4,2>(M,N,K,alpha,A,B,beta,C,workspace,capacity);
    if(M<128||N<128)return run_v8<32,64,16,4,4>(M,N,K,alpha,A,B,beta,C,workspace,capacity);
    return run_v8<128,128,16,8,8>(M,N,K,alpha,A,B,beta,C,workspace,capacity);
}
