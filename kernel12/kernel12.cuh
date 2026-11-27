#pragma once
#include <cuda_runtime.h>

// 非负整数 a、正整数 b 的向上取整除法。
#define K9_CEIL_DIV(a, b) ((a) / (b) + ((a) % (b) != 0))

template<int BM, int BN, int BK, int TM, int TN>
__global__ void tiled12(
    int M, int N, int K, float alpha,
    const float* __restrict__ A, const float* __restrict__ B, float beta, float* __restrict__ C, int chunks, bool partial)
{
    static_assert(BM > 0 && BN > 0 && BK > 0 && TM > 0 && TN > 0);

    // BM、TM 对应 y（行）；BN、TN 对应 x（列）。
    // THREADS_X THREADS_Y 都是在物理意义上thread的索引位置（认为thread二维排列）
    constexpr int THREADS_X = K9_CEIL_DIV(BN, TN);
    constexpr int THREADS_Y = K9_CEIL_DIV(BM, TM);
    constexpr int NT = THREADS_X * THREADS_Y; // NT是物理意义上的thread的总数
    constexpr int LA = 4 * K9_CEIL_DIV(BM * BK, 4 * NT); // 暂时不知道为什么/4再*4
    constexpr int LB = 4 * K9_CEIL_DIV(BK * BN, 4 * NT);
    static_assert(NT <= 1024);

    // 指向这个thread的起始元素
    const int tid = threadIdx.x;
    const int thread_x = tid % THREADS_X;
    const int thread_y = (tid / THREADS_X) * TM;
    
    // 指向global_memory里面block开始的entry
    const size_t block_x = size_t(blockIdx.x) * BN;
    const size_t block_y = size_t(blockIdx.y) * BM;

    extern __shared__ float storage[]; auto As=reinterpret_cast<float (*)[BK*(BM+1)]>(storage); auto Bs=reinterpret_cast<float (*)[BK*BN]>(storage+2*BK*(BM+1));
    // No ar/br global-load payload arrays: cp.async writes shared memory directly.
    float af[TM], bf[TN]; // 当前计算使用的片段
    float acc[TM][TN] = {};
    const size_t begin = size_t(blockIdx.z) * chunks;
    const size_t end = min(size_t(K), begin + size_t(chunks));
    if (partial) C += size_t(blockIdx.z) * M * N;

    // A is transposed in shared memory: contiguous global floats have strided
    // shared destinations, so preserve its layout with 4-byte async copies.
    auto copy_async = [&](size_t k0,int buffer) {
        for(int p=tid;p<BM*BK;p+=NT){int row=p/BK,k=p%BK;size_t r=block_y+row,c=k0+k;
            bool valid=r<size_t(M)&&c<end;const float* src=valid?A+r*K+c:A;
            unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(&As[buffer][k*(BM+1)+row]));int bytes=valid?4:0;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"::"r"(dst),"l"(src),"r"(bytes):"memory");
        }
        // B has contiguous source/destination. Use 16 bytes when both aligned;
        // unaligned strides and boundary cases use zero-filling 4-byte copies.
        if((N&3)==0 && (BN&3)==0){
            for(int p=tid*4;p<BK*BN;p+=NT*4){int k=p/BN,col=p%BN;size_t r=k0+k,c=block_x+col;
                bool valid=r<end&&c+3<size_t(N);const float* src=valid?B+r*N+c:B;
                unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(&Bs[buffer][p]));int bytes=valid?16:0;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"::"r"(dst),"l"(src),"r"(bytes):"memory");
            }
        }else{
            for(int p=tid;p<BK*BN;p+=NT){int k=p/BN,col=p%BN;size_t r=k0+k,c=block_x+col;
                bool valid=r<end&&c<size_t(N);const float* src=valid?B+r*N+c:B;
                unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(&Bs[buffer][p]));int bytes=valid?4:0;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"::"r"(dst),"l"(src),"r"(bytes):"memory");
            }
        }
        asm volatile("cp.async.commit_group;":::"memory");
    };
    int current = 0;
    if (begin < end) {
        copy_async(begin,current);
        asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
    }

    for (size_t k0 = begin; k0 < end; k0 += BK) {
        bool has_next = k0 + BK < end;
        if (has_next) copy_async(k0 + BK,current ^ 1); // 提前加载下一 tile

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int y = 0; y < TM; ++y)
                af[y] = thread_y + y < BM
                    ? As[current][k * (BM + 1) + thread_y + y] : 0.f;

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
            asm volatile("cp.async.wait_group 0;":::"memory");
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




#include "baseline_kernel8.cuh"


__global__ void reduce9(int M,int N,int parts,float alpha,float beta,const float* W,float* C){
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x,count=size_t(M)*N;
    if(i>=count)return;float sum=0;for(int j=0;j<parts;++j)sum+=W[size_t(j)*count+i];
    C[i]=alpha*sum+(beta==0?0.f:beta*C[i]);
}
template<int BM,int BN,int BK,int TM,int TN>
cudaError_t candidate9(int M,int N,int K,float alpha,const float* A,const float* B,float beta,float* C,float* W,int chunk){
    constexpr int smem=2*BK*(BM+1+BN)*sizeof(float); static cudaError_t setup=cudaFuncSetAttribute(tiled12<BM,BN,BK,TM,TN>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem); if(setup!=cudaSuccess)return setup; int parts=(K>0&&chunk<K)?(K-1)/chunk+1:1;
    dim3 grid((N-1)/BN+1,(M-1)/BM+1,parts);
    tiled12<BM,BN,BK,TM,TN><<<grid,((BN-1)/TN+1)*((BM-1)/TM+1),smem>>>(M,N,K,alpha,A,B,beta,parts>1?W:C,chunk,parts>1);
    auto e=cudaGetLastError();if(e!=cudaSuccess)return e;
    if(parts>1){reduce9<<<(size_t(M)*N+255)/256,256>>>(M,N,parts,alpha,beta,W,C);return cudaGetLastError();}return cudaSuccess;
}
// Narrow-N specialization: each warp owns one output row; lanes partition K.
template<int NN>
__global__ void narrow9(int M,int K,int chunk,float alpha,float beta,const float* __restrict__ A,const float* __restrict__ B,float* C,bool partial){
    int lane=threadIdx.x&31,row=blockIdx.x*4+threadIdx.x/32;
    if(row>=M)return;
    int first=blockIdx.z*chunk,last=min(K,first+chunk);
    float acc[NN]={};
    for(int k=first+lane;k<last;k+=32){float a=A[size_t(row)*K+k];
        #pragma unroll
        for(int j=0;j<NN;j+=4){float4 v=*reinterpret_cast<const float4*>(B+size_t(k)*NN+j);
            acc[j]=fmaf(a,v.x,acc[j]);acc[j+1]=fmaf(a,v.y,acc[j+1]);acc[j+2]=fmaf(a,v.z,acc[j+2]);acc[j+3]=fmaf(a,v.w,acc[j+3]);}
    }
    #pragma unroll
    for(int j=0;j<NN;++j){
        #pragma unroll
        for(int d=16;d>0;d/=2)acc[j]+=__shfl_down_sync(0xffffffff,acc[j],d);
        if(lane==0){size_t p=size_t(row)*NN+j;if(partial)p+=size_t(blockIdx.z)*M*NN;C[p]=partial?acc[j]:alpha*acc[j]+(beta==0?0.f:beta*C[p]);}
    }
}
inline cudaError_t launch_narrow9(int M,int N,int K,float alpha,const float* A,const float* B,float beta,float* C,float* W,int chunk){
    int parts=(K-1)/chunk+1;dim3 grid((M+3)/4,1,parts);
    if(N==8)narrow9<8><<<grid,128>>>(M,K,chunk,alpha,beta,A,B,parts>1?W:C,parts>1);
    else narrow9<16><<<grid,128>>>(M,K,chunk,alpha,beta,A,B,parts>1?W:C,parts>1);
    auto e=cudaGetLastError();if(e!=cudaSuccess)return e;
    if(parts>1){reduce9<<<(size_t(M)*N+255)/256,256>>>(M,N,parts,alpha,beta,W,C);return cudaGetLastError();}return cudaSuccess;
}

inline size_t workspace12(int M,int N,int K){return (N<=128 && K>=512)?size_t(M)*N*((K-1)/1024+1):1;}
inline cudaError_t launch12(int id,int chunk,int M,int N,int K,float alpha,const float* A,const float* B,float beta,float* C,float* W){
    if(M<0||N<0||K<0)return cudaErrorInvalidValue;if(M==0||N==0)return cudaSuccess;
    if(id==25)return launch_narrow9(M,N,K,alpha,A,B,beta,C,W,chunk);
    if(id==0)return launch_mysgemm_v8(M,N,K,alpha,A,B,beta,C,W,workspace12(M,N,K));
    switch(id){
case 1: return candidate9<128,128,16,8,8>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 2: return candidate9<128,128,32,8,8>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 3: return candidate9<128,128,8,8,8>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 4: return candidate9<64,128,16,4,8>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 5: return candidate9<64,128,32,4,8>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 6: return candidate9<128,64,16,8,4>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 7: return candidate9<128,64,32,8,4>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 8: return candidate9<64,64,16,4,4>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 9: return candidate9<64,64,32,4,4>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 10: return candidate9<64,64,16,8,4>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 11: return candidate9<64,128,16,8,8>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 12: return candidate9<128,128,16,8,4>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 13: return candidate9<128,128,16,4,8>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 14: return candidate9<64,256,16,4,8>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 15: return candidate9<128,256,16,8,8>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 16: return candidate9<64,32,32,4,2>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 17: return candidate9<64,16,32,4,1>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 18: return candidate9<32,8,32,4,1>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 19: return candidate9<32,16,32,4,1>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 20: return candidate9<32,32,32,4,2>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 21: return candidate9<32,64,16,4,4>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 22: return candidate9<32,128,16,4,4>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 23: return candidate9<128,32,32,8,2>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 24: return candidate9<128,128,32,8,4>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 26: return candidate9<64,256,16,8,8>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 27: return candidate9<64,256,32,8,8>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 28: return candidate9<128,128,16,16,4>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 29: return candidate9<128,128,32,16,4>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 30: return candidate9<128,256,16,16,8>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 31: return candidate9<64,128,32,8,4>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 32: return candidate9<128,128,16,16,8>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 33: return candidate9<64,64,32,8,8>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 34: return candidate9<32,128,32,4,8>(M,N,K,alpha,A,B,beta,C,W,chunk);
case 35: return candidate9<64,256,8,8,8>(M,N,K,alpha,A,B,beta,C,W,chunk);
default: return cudaErrorInvalidValue;}}






