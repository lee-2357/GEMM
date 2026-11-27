#pragma once
#include <cuda_runtime.h>

#undef METHOD_ASYNC
#undef METHOD_REGPIPE
#define METHOD_ASYNC 0
#define METHOD_REGPIPE 0
namespace method0 {
#ifndef METHOD_ASYNC
#define METHOD_ASYNC 0
#endif
#ifndef METHOD_REGPIPE
#define METHOD_REGPIPE 0
#endif

// 非负整数 a、正整数 b 的向上取整除法。
#define K9_CEIL_DIV(a, b) ((a) / (b) + ((a) % (b) != 0))

template<int BM, int BN, int BK, int TM, int TN>
__global__ void tiled9(
    int M, int N, int K, float alpha,
    const float* __restrict__ A, const float* __restrict__ B, float beta, float* __restrict__ C, int chunks, bool partial)
{
    static_assert(BM > 0 && BN > 0 && BK > 0 && TM > 0 && TN > 0);

    // BM、TM 对应 y（行）；BN、TN 对应 x（列）。
    constexpr int THREADS_X = K9_CEIL_DIV(BN, TN);
    constexpr int THREADS_Y = K9_CEIL_DIV(BM, TM);
    constexpr int NT = THREADS_X * THREADS_Y;
    constexpr int LA = 4 * K9_CEIL_DIV(BM * BK, 4 * NT);
    constexpr int LB = 4 * K9_CEIL_DIV(BK * BN, 4 * NT);
    static_assert(NT <= 1024);

    const int tid = threadIdx.x;
    const int thread_x = tid % THREADS_X;
    const int thread_y = (tid / THREADS_X) * TM;
    const size_t block_x = size_t(blockIdx.x) * BN;
    const size_t block_y = size_t(blockIdx.y) * BM;

    extern __shared__ float storage[]; auto As=reinterpret_cast<float (*)[BK*(BM+1)]>(storage); auto Bs=reinterpret_cast<float (*)[BK*BN]>(storage+2*BK*(BM+1));
    float ar[LA], br[LB]; // 下一 tile 的搬运寄存器
    float af[TM], bf[TN]; // 当前计算使用的片段
    float acc[TM][TN] = {};
    const size_t begin = size_t(blockIdx.z) * chunks;
    const size_t end = min(size_t(K), begin + size_t(chunks));
    if (partial) C += size_t(blockIdx.z) * M * N;

    // Global → 寄存器：按元素编号分工，矩阵边界外补零。
    auto prefetch = [&](size_t k0) {
        if ((K & 3)==0 && (k0 & 3)==0) {
            #pragma unroll
            for(int q=0;q<(BM*BK/4+NT-1)/NT;++q){int p=(q*NT+tid)*4;
                if(p<BM*BK){size_t r=block_y+p/BK,c=k0+p%BK;
                    float4 v=make_float4(0,0,0,0);if(r<size_t(M)&&c+3<end)v=*reinterpret_cast<const float4*>(A+r*K+c);
                    ar[q*4]=v.x;ar[q*4+1]=v.y;ar[q*4+2]=v.z;ar[q*4+3]=v.w;
                }
            }
        } else {
            #pragma unroll
            for(int q=0;q<LA;++q){int p=(q/4*NT+tid)*4+q%4;ar[q]=0;if(p<BM*BK){size_t r=block_y+p/BK,c=k0+p%BK;if(r<size_t(M)&&c<end)ar[q]=A[r*K+c];}}
        }
        if((N&3)==0){
            #pragma unroll
            for(int q=0;q<(BK*BN/4+NT-1)/NT;++q){int p=(q*NT+tid)*4;
                if(p<BK*BN){size_t r=k0+p/BN,c=block_x+p%BN;
                    float4 v=make_float4(0,0,0,0);if(r<end&&c+3<size_t(N))v=*reinterpret_cast<const float4*>(B+r*N+c);
                    br[q*4]=v.x;br[q*4+1]=v.y;br[q*4+2]=v.z;br[q*4+3]=v.w;
                }
            }
        } else {
            #pragma unroll
            for(int q=0;q<LB;++q){int p=(q/4*NT+tid)*4+q%4;br[q]=0;if(p<BK*BN){size_t r=k0+p/BN,c=block_x+p%BN;if(r<end&&c<size_t(N))br[q]=B[r*N+c];}}
        }
    };

    // 寄存器 → 指定的共享内存缓冲区。
    auto publish = [&](int buffer) {
        #pragma unroll
        for (int q = 0; q < LA; ++q) {
            size_t p = size_t(q / 4 * NT + tid) * 4 + q % 4;
            if (p < size_t(BM) * BK) As[buffer][(p % BK) * (BM + 1) + p / BK] = ar[q];
        }
        #pragma unroll
        for (int q = 0; q < LB; ++q) {
            size_t p = size_t(q / 4 * NT + tid) * 4 + q % 4;
            if (p < size_t(BK) * BN) Bs[buffer][p] = br[q];
        }
    };

    auto copy_async = [&](size_t k0,int buffer) {
        for(int p=tid;p<BM*BK;p+=NT){int row=p/BK,k=p%BK;size_t r=block_y+row,c=k0+k;
            bool valid=r<size_t(M)&&c<end;const float* src=valid?A+r*K+c:A;
            unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(&As[buffer][k*(BM+1)+row]));
            int bytes=valid?4:0;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"::"r"(dst),"l"(src),"r"(bytes):"memory");
        }
        for(int p=tid;p<BK*BN;p+=NT){int k=p/BN,col=p%BN;size_t r=k0+k,c=block_x+col;
            bool valid=r<end&&c<size_t(N);const float* src=valid?B+r*N+c:B;
            unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(&Bs[buffer][p]));int bytes=valid?4:0;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"::"r"(dst),"l"(src),"r"(bytes):"memory");
        }
        asm volatile("cp.async.commit_group;":::"memory");
    };
    int current = 0;
    if (begin < end) {
        prefetch(begin);
        publish(current);
        __syncthreads();
    }

    for (size_t k0 = begin; k0 < end; k0 += BK) {
        bool has_next = k0 + BK < end;
        if(has_next){if constexpr(METHOD_ASYNC)copy_async(k0+BK,current^1);else prefetch(k0+BK);} // 提前加载下一 tile

        if constexpr(METHOD_REGPIPE){
            float fa[2][TM],fb[2][TN];
            #pragma unroll
            for(int y=0;y<TM;++y)fa[0][y]=thread_y+y<BM?As[current][thread_y+y]:0;
            #pragma unroll
            for(int x=0;x<TN;++x)fb[0][x]=thread_x+x*THREADS_X<BN?Bs[current][thread_x+x*THREADS_X]:0;
            #pragma unroll
            for(int k=0;k<BK;++k){int now=k&1,nxt=now^1;
                if(k+1<BK){
                    #pragma unroll
                    for(int y=0;y<TM;++y)fa[nxt][y]=thread_y+y<BM?As[current][(k+1)*(BM+1)+thread_y+y]:0;
                    #pragma unroll
                    for(int x=0;x<TN;++x)fb[nxt][x]=thread_x+x*THREADS_X<BN?Bs[current][(k+1)*BN+thread_x+x*THREADS_X]:0;
                }
                #pragma unroll
                for(int y=0;y<TM;++y)
                    #pragma unroll
                    for(int x=0;x<TN;++x)acc[y][x]+=fa[now][y]*fb[now][x];
            }
        } else {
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

        }
        if (has_next) {
            if constexpr(METHOD_ASYNC){asm volatile("cp.async.wait_group 0;":::"memory");}else publish(current^1);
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
    constexpr int NT = THREADS_X * THREADS_Y;
    constexpr int LA = CEIL_DIV(BM * BK, NT);
    constexpr int LB = CEIL_DIV(BK * BN, NT);
    static_assert(NT <= 1024);

    const int tid = threadIdx.x;
    const int thread_x = tid % THREADS_X;
    const int thread_y = (tid / THREADS_X) * TM;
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



__global__ void reduce9(int M,int N,int parts,float alpha,float beta,const float* W,float* C){
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x,count=size_t(M)*N;
    if(i>=count)return;float sum=0;for(int j=0;j<parts;++j)sum+=W[size_t(j)*count+i];
    C[i]=alpha*sum+(beta==0?0.f:beta*C[i]);
}
template<int BM,int BN,int BK,int TM,int TN>
cudaError_t candidate9(int M,int N,int K,float alpha,const float* A,const float* B,float beta,float* C,float* W,int chunk){
    constexpr int smem=2*BK*(BM+1+BN)*sizeof(float); static cudaError_t setup=cudaFuncSetAttribute(tiled9<BM,BN,BK,TM,TN>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem); if(setup!=cudaSuccess)return setup; int parts=(K>0&&chunk<K)?(K-1)/chunk+1:1;
    dim3 grid((N-1)/BN+1,(M-1)/BM+1,parts);
    tiled9<BM,BN,BK,TM,TN><<<grid,((BN-1)/TN+1)*((BM-1)/TM+1),smem>>>(M,N,K,alpha,A,B,beta,parts>1?W:C,chunk,parts>1);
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

inline size_t workspace9(int M,int N,int K){return (N<=128 && K>=512)?size_t(M)*N*((K-1)/1024+1):1;}
inline cudaError_t launch9(int id,int chunk,int M,int N,int K,float alpha,const float* A,const float* B,float beta,float* C,float* W){
    if(M<0||N<0||K<0)return cudaErrorInvalidValue;if(M==0||N==0)return cudaSuccess;
    if(id==25)return launch_narrow9(M,N,K,alpha,A,B,beta,C,W,chunk);
    if(id==0)return launch_mysgemm_v8(M,N,K,alpha,A,B,beta,C,W,workspace9(M,N,K));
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






}

#undef METHOD_ASYNC
#undef METHOD_REGPIPE
#define METHOD_ASYNC 1
#define METHOD_REGPIPE 0
namespace method1 {
#ifndef METHOD_ASYNC
#define METHOD_ASYNC 0
#endif
#ifndef METHOD_REGPIPE
#define METHOD_REGPIPE 0
#endif

// 非负整数 a、正整数 b 的向上取整除法。
#define K9_CEIL_DIV(a, b) ((a) / (b) + ((a) % (b) != 0))

template<int BM, int BN, int BK, int TM, int TN>
__global__ void tiled9(
    int M, int N, int K, float alpha,
    const float* __restrict__ A, const float* __restrict__ B, float beta, float* __restrict__ C, int chunks, bool partial)
{
    static_assert(BM > 0 && BN > 0 && BK > 0 && TM > 0 && TN > 0);

    // BM、TM 对应 y（行）；BN、TN 对应 x（列）。
    constexpr int THREADS_X = K9_CEIL_DIV(BN, TN);
    constexpr int THREADS_Y = K9_CEIL_DIV(BM, TM);
    constexpr int NT = THREADS_X * THREADS_Y;
    constexpr int LA = 4 * K9_CEIL_DIV(BM * BK, 4 * NT);
    constexpr int LB = 4 * K9_CEIL_DIV(BK * BN, 4 * NT);
    static_assert(NT <= 1024);

    const int tid = threadIdx.x;
    const int thread_x = tid % THREADS_X;
    const int thread_y = (tid / THREADS_X) * TM;
    const size_t block_x = size_t(blockIdx.x) * BN;
    const size_t block_y = size_t(blockIdx.y) * BM;

    extern __shared__ float storage[]; auto As=reinterpret_cast<float (*)[BK*(BM+1)]>(storage); auto Bs=reinterpret_cast<float (*)[BK*BN]>(storage+2*BK*(BM+1));
    float ar[LA], br[LB]; // 下一 tile 的搬运寄存器
    float af[TM], bf[TN]; // 当前计算使用的片段
    float acc[TM][TN] = {};
    const size_t begin = size_t(blockIdx.z) * chunks;
    const size_t end = min(size_t(K), begin + size_t(chunks));
    if (partial) C += size_t(blockIdx.z) * M * N;

    // Global → 寄存器：按元素编号分工，矩阵边界外补零。
    auto prefetch = [&](size_t k0) {
        if ((K & 3)==0 && (k0 & 3)==0) {
            #pragma unroll
            for(int q=0;q<(BM*BK/4+NT-1)/NT;++q){int p=(q*NT+tid)*4;
                if(p<BM*BK){size_t r=block_y+p/BK,c=k0+p%BK;
                    float4 v=make_float4(0,0,0,0);if(r<size_t(M)&&c+3<end)v=*reinterpret_cast<const float4*>(A+r*K+c);
                    ar[q*4]=v.x;ar[q*4+1]=v.y;ar[q*4+2]=v.z;ar[q*4+3]=v.w;
                }
            }
        } else {
            #pragma unroll
            for(int q=0;q<LA;++q){int p=(q/4*NT+tid)*4+q%4;ar[q]=0;if(p<BM*BK){size_t r=block_y+p/BK,c=k0+p%BK;if(r<size_t(M)&&c<end)ar[q]=A[r*K+c];}}
        }
        if((N&3)==0){
            #pragma unroll
            for(int q=0;q<(BK*BN/4+NT-1)/NT;++q){int p=(q*NT+tid)*4;
                if(p<BK*BN){size_t r=k0+p/BN,c=block_x+p%BN;
                    float4 v=make_float4(0,0,0,0);if(r<end&&c+3<size_t(N))v=*reinterpret_cast<const float4*>(B+r*N+c);
                    br[q*4]=v.x;br[q*4+1]=v.y;br[q*4+2]=v.z;br[q*4+3]=v.w;
                }
            }
        } else {
            #pragma unroll
            for(int q=0;q<LB;++q){int p=(q/4*NT+tid)*4+q%4;br[q]=0;if(p<BK*BN){size_t r=k0+p/BN,c=block_x+p%BN;if(r<end&&c<size_t(N))br[q]=B[r*N+c];}}
        }
    };

    // 寄存器 → 指定的共享内存缓冲区。
    auto publish = [&](int buffer) {
        #pragma unroll
        for (int q = 0; q < LA; ++q) {
            size_t p = size_t(q / 4 * NT + tid) * 4 + q % 4;
            if (p < size_t(BM) * BK) As[buffer][(p % BK) * (BM + 1) + p / BK] = ar[q];
        }
        #pragma unroll
        for (int q = 0; q < LB; ++q) {
            size_t p = size_t(q / 4 * NT + tid) * 4 + q % 4;
            if (p < size_t(BK) * BN) Bs[buffer][p] = br[q];
        }
    };

    auto copy_async = [&](size_t k0,int buffer) {
        for(int p=tid;p<BM*BK;p+=NT){int row=p/BK,k=p%BK;size_t r=block_y+row,c=k0+k;
            bool valid=r<size_t(M)&&c<end;const float* src=valid?A+r*K+c:A;
            unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(&As[buffer][k*(BM+1)+row]));
            int bytes=valid?4:0;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"::"r"(dst),"l"(src),"r"(bytes):"memory");
        }
        for(int p=tid;p<BK*BN;p+=NT){int k=p/BN,col=p%BN;size_t r=k0+k,c=block_x+col;
            bool valid=r<end&&c<size_t(N);const float* src=valid?B+r*N+c:B;
            unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(&Bs[buffer][p]));int bytes=valid?4:0;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"::"r"(dst),"l"(src),"r"(bytes):"memory");
        }
        asm volatile("cp.async.commit_group;":::"memory");
    };
    int current = 0;
    if (begin < end) {
        prefetch(begin);
        publish(current);
        __syncthreads();
    }

    for (size_t k0 = begin; k0 < end; k0 += BK) {
        bool has_next = k0 + BK < end;
        if(has_next){if constexpr(METHOD_ASYNC)copy_async(k0+BK,current^1);else prefetch(k0+BK);} // 提前加载下一 tile

        if constexpr(METHOD_REGPIPE){
            float fa[2][TM],fb[2][TN];
            #pragma unroll
            for(int y=0;y<TM;++y)fa[0][y]=thread_y+y<BM?As[current][thread_y+y]:0;
            #pragma unroll
            for(int x=0;x<TN;++x)fb[0][x]=thread_x+x*THREADS_X<BN?Bs[current][thread_x+x*THREADS_X]:0;
            #pragma unroll
            for(int k=0;k<BK;++k){int now=k&1,nxt=now^1;
                if(k+1<BK){
                    #pragma unroll
                    for(int y=0;y<TM;++y)fa[nxt][y]=thread_y+y<BM?As[current][(k+1)*(BM+1)+thread_y+y]:0;
                    #pragma unroll
                    for(int x=0;x<TN;++x)fb[nxt][x]=thread_x+x*THREADS_X<BN?Bs[current][(k+1)*BN+thread_x+x*THREADS_X]:0;
                }
                #pragma unroll
                for(int y=0;y<TM;++y)
                    #pragma unroll
                    for(int x=0;x<TN;++x)acc[y][x]+=fa[now][y]*fb[now][x];
            }
        } else {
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

        }
        if (has_next) {
            if constexpr(METHOD_ASYNC){asm volatile("cp.async.wait_group 0;":::"memory");}else publish(current^1);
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
    constexpr int NT = THREADS_X * THREADS_Y;
    constexpr int LA = CEIL_DIV(BM * BK, NT);
    constexpr int LB = CEIL_DIV(BK * BN, NT);
    static_assert(NT <= 1024);

    const int tid = threadIdx.x;
    const int thread_x = tid % THREADS_X;
    const int thread_y = (tid / THREADS_X) * TM;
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



__global__ void reduce9(int M,int N,int parts,float alpha,float beta,const float* W,float* C){
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x,count=size_t(M)*N;
    if(i>=count)return;float sum=0;for(int j=0;j<parts;++j)sum+=W[size_t(j)*count+i];
    C[i]=alpha*sum+(beta==0?0.f:beta*C[i]);
}
template<int BM,int BN,int BK,int TM,int TN>
cudaError_t candidate9(int M,int N,int K,float alpha,const float* A,const float* B,float beta,float* C,float* W,int chunk){
    constexpr int smem=2*BK*(BM+1+BN)*sizeof(float); static cudaError_t setup=cudaFuncSetAttribute(tiled9<BM,BN,BK,TM,TN>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem); if(setup!=cudaSuccess)return setup; int parts=(K>0&&chunk<K)?(K-1)/chunk+1:1;
    dim3 grid((N-1)/BN+1,(M-1)/BM+1,parts);
    tiled9<BM,BN,BK,TM,TN><<<grid,((BN-1)/TN+1)*((BM-1)/TM+1),smem>>>(M,N,K,alpha,A,B,beta,parts>1?W:C,chunk,parts>1);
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

inline size_t workspace9(int M,int N,int K){return (N<=128 && K>=512)?size_t(M)*N*((K-1)/1024+1):1;}
inline cudaError_t launch9(int id,int chunk,int M,int N,int K,float alpha,const float* A,const float* B,float beta,float* C,float* W){
    if(M<0||N<0||K<0)return cudaErrorInvalidValue;if(M==0||N==0)return cudaSuccess;
    if(id==25)return launch_narrow9(M,N,K,alpha,A,B,beta,C,W,chunk);
    if(id==0)return launch_mysgemm_v8(M,N,K,alpha,A,B,beta,C,W,workspace9(M,N,K));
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






}

#undef METHOD_ASYNC
#undef METHOD_REGPIPE
#define METHOD_ASYNC 0
#define METHOD_REGPIPE 1
namespace method2 {
#ifndef METHOD_ASYNC
#define METHOD_ASYNC 0
#endif
#ifndef METHOD_REGPIPE
#define METHOD_REGPIPE 0
#endif

// 非负整数 a、正整数 b 的向上取整除法。
#define K9_CEIL_DIV(a, b) ((a) / (b) + ((a) % (b) != 0))

template<int BM, int BN, int BK, int TM, int TN>
__global__ void tiled9(
    int M, int N, int K, float alpha,
    const float* __restrict__ A, const float* __restrict__ B, float beta, float* __restrict__ C, int chunks, bool partial)
{
    static_assert(BM > 0 && BN > 0 && BK > 0 && TM > 0 && TN > 0);

    // BM、TM 对应 y（行）；BN、TN 对应 x（列）。
    constexpr int THREADS_X = K9_CEIL_DIV(BN, TN);
    constexpr int THREADS_Y = K9_CEIL_DIV(BM, TM);
    constexpr int NT = THREADS_X * THREADS_Y;
    constexpr int LA = 4 * K9_CEIL_DIV(BM * BK, 4 * NT);
    constexpr int LB = 4 * K9_CEIL_DIV(BK * BN, 4 * NT);
    static_assert(NT <= 1024);

    const int tid = threadIdx.x;
    const int thread_x = tid % THREADS_X;
    const int thread_y = (tid / THREADS_X) * TM;
    const size_t block_x = size_t(blockIdx.x) * BN;
    const size_t block_y = size_t(blockIdx.y) * BM;

    extern __shared__ float storage[]; auto As=reinterpret_cast<float (*)[BK*(BM+1)]>(storage); auto Bs=reinterpret_cast<float (*)[BK*BN]>(storage+2*BK*(BM+1));
    float ar[LA], br[LB]; // 下一 tile 的搬运寄存器
    float af[TM], bf[TN]; // 当前计算使用的片段
    float acc[TM][TN] = {};
    const size_t begin = size_t(blockIdx.z) * chunks;
    const size_t end = min(size_t(K), begin + size_t(chunks));
    if (partial) C += size_t(blockIdx.z) * M * N;

    // Global → 寄存器：按元素编号分工，矩阵边界外补零。
    auto prefetch = [&](size_t k0) {
        if ((K & 3)==0 && (k0 & 3)==0) {
            #pragma unroll
            for(int q=0;q<(BM*BK/4+NT-1)/NT;++q){int p=(q*NT+tid)*4;
                if(p<BM*BK){size_t r=block_y+p/BK,c=k0+p%BK;
                    float4 v=make_float4(0,0,0,0);if(r<size_t(M)&&c+3<end)v=*reinterpret_cast<const float4*>(A+r*K+c);
                    ar[q*4]=v.x;ar[q*4+1]=v.y;ar[q*4+2]=v.z;ar[q*4+3]=v.w;
                }
            }
        } else {
            #pragma unroll
            for(int q=0;q<LA;++q){int p=(q/4*NT+tid)*4+q%4;ar[q]=0;if(p<BM*BK){size_t r=block_y+p/BK,c=k0+p%BK;if(r<size_t(M)&&c<end)ar[q]=A[r*K+c];}}
        }
        if((N&3)==0){
            #pragma unroll
            for(int q=0;q<(BK*BN/4+NT-1)/NT;++q){int p=(q*NT+tid)*4;
                if(p<BK*BN){size_t r=k0+p/BN,c=block_x+p%BN;
                    float4 v=make_float4(0,0,0,0);if(r<end&&c+3<size_t(N))v=*reinterpret_cast<const float4*>(B+r*N+c);
                    br[q*4]=v.x;br[q*4+1]=v.y;br[q*4+2]=v.z;br[q*4+3]=v.w;
                }
            }
        } else {
            #pragma unroll
            for(int q=0;q<LB;++q){int p=(q/4*NT+tid)*4+q%4;br[q]=0;if(p<BK*BN){size_t r=k0+p/BN,c=block_x+p%BN;if(r<end&&c<size_t(N))br[q]=B[r*N+c];}}
        }
    };

    // 寄存器 → 指定的共享内存缓冲区。
    auto publish = [&](int buffer) {
        #pragma unroll
        for (int q = 0; q < LA; ++q) {
            size_t p = size_t(q / 4 * NT + tid) * 4 + q % 4;
            if (p < size_t(BM) * BK) As[buffer][(p % BK) * (BM + 1) + p / BK] = ar[q];
        }
        #pragma unroll
        for (int q = 0; q < LB; ++q) {
            size_t p = size_t(q / 4 * NT + tid) * 4 + q % 4;
            if (p < size_t(BK) * BN) Bs[buffer][p] = br[q];
        }
    };

    auto copy_async = [&](size_t k0,int buffer) {
        for(int p=tid;p<BM*BK;p+=NT){int row=p/BK,k=p%BK;size_t r=block_y+row,c=k0+k;
            bool valid=r<size_t(M)&&c<end;const float* src=valid?A+r*K+c:A;
            unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(&As[buffer][k*(BM+1)+row]));
            int bytes=valid?4:0;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"::"r"(dst),"l"(src),"r"(bytes):"memory");
        }
        for(int p=tid;p<BK*BN;p+=NT){int k=p/BN,col=p%BN;size_t r=k0+k,c=block_x+col;
            bool valid=r<end&&c<size_t(N);const float* src=valid?B+r*N+c:B;
            unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(&Bs[buffer][p]));int bytes=valid?4:0;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"::"r"(dst),"l"(src),"r"(bytes):"memory");
        }
        asm volatile("cp.async.commit_group;":::"memory");
    };
    int current = 0;
    if (begin < end) {
        prefetch(begin);
        publish(current);
        __syncthreads();
    }

    for (size_t k0 = begin; k0 < end; k0 += BK) {
        bool has_next = k0 + BK < end;
        if(has_next){if constexpr(METHOD_ASYNC)copy_async(k0+BK,current^1);else prefetch(k0+BK);} // 提前加载下一 tile

        if constexpr(METHOD_REGPIPE){
            float fa[2][TM],fb[2][TN];
            #pragma unroll
            for(int y=0;y<TM;++y)fa[0][y]=thread_y+y<BM?As[current][thread_y+y]:0;
            #pragma unroll
            for(int x=0;x<TN;++x)fb[0][x]=thread_x+x*THREADS_X<BN?Bs[current][thread_x+x*THREADS_X]:0;
            #pragma unroll
            for(int k=0;k<BK;++k){int now=k&1,nxt=now^1;
                if(k+1<BK){
                    #pragma unroll
                    for(int y=0;y<TM;++y)fa[nxt][y]=thread_y+y<BM?As[current][(k+1)*(BM+1)+thread_y+y]:0;
                    #pragma unroll
                    for(int x=0;x<TN;++x)fb[nxt][x]=thread_x+x*THREADS_X<BN?Bs[current][(k+1)*BN+thread_x+x*THREADS_X]:0;
                }
                #pragma unroll
                for(int y=0;y<TM;++y)
                    #pragma unroll
                    for(int x=0;x<TN;++x)acc[y][x]+=fa[now][y]*fb[now][x];
            }
        } else {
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

        }
        if (has_next) {
            if constexpr(METHOD_ASYNC){asm volatile("cp.async.wait_group 0;":::"memory");}else publish(current^1);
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
    constexpr int NT = THREADS_X * THREADS_Y;
    constexpr int LA = CEIL_DIV(BM * BK, NT);
    constexpr int LB = CEIL_DIV(BK * BN, NT);
    static_assert(NT <= 1024);

    const int tid = threadIdx.x;
    const int thread_x = tid % THREADS_X;
    const int thread_y = (tid / THREADS_X) * TM;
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



__global__ void reduce9(int M,int N,int parts,float alpha,float beta,const float* W,float* C){
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x,count=size_t(M)*N;
    if(i>=count)return;float sum=0;for(int j=0;j<parts;++j)sum+=W[size_t(j)*count+i];
    C[i]=alpha*sum+(beta==0?0.f:beta*C[i]);
}
template<int BM,int BN,int BK,int TM,int TN>
cudaError_t candidate9(int M,int N,int K,float alpha,const float* A,const float* B,float beta,float* C,float* W,int chunk){
    constexpr int smem=2*BK*(BM+1+BN)*sizeof(float); static cudaError_t setup=cudaFuncSetAttribute(tiled9<BM,BN,BK,TM,TN>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem); if(setup!=cudaSuccess)return setup; int parts=(K>0&&chunk<K)?(K-1)/chunk+1:1;
    dim3 grid((N-1)/BN+1,(M-1)/BM+1,parts);
    tiled9<BM,BN,BK,TM,TN><<<grid,((BN-1)/TN+1)*((BM-1)/TM+1),smem>>>(M,N,K,alpha,A,B,beta,parts>1?W:C,chunk,parts>1);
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

inline size_t workspace9(int M,int N,int K){return (N<=128 && K>=512)?size_t(M)*N*((K-1)/1024+1):1;}
inline cudaError_t launch9(int id,int chunk,int M,int N,int K,float alpha,const float* A,const float* B,float beta,float* C,float* W){
    if(M<0||N<0||K<0)return cudaErrorInvalidValue;if(M==0||N==0)return cudaSuccess;
    if(id==25)return launch_narrow9(M,N,K,alpha,A,B,beta,C,W,chunk);
    if(id==0)return launch_mysgemm_v8(M,N,K,alpha,A,B,beta,C,W,workspace9(M,N,K));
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






}

#undef METHOD_ASYNC
#undef METHOD_REGPIPE
#define METHOD_ASYNC 1
#define METHOD_REGPIPE 1
namespace method3 {
#ifndef METHOD_ASYNC
#define METHOD_ASYNC 0
#endif
#ifndef METHOD_REGPIPE
#define METHOD_REGPIPE 0
#endif

// 非负整数 a、正整数 b 的向上取整除法。
#define K9_CEIL_DIV(a, b) ((a) / (b) + ((a) % (b) != 0))

template<int BM, int BN, int BK, int TM, int TN>
__global__ void tiled9(
    int M, int N, int K, float alpha,
    const float* __restrict__ A, const float* __restrict__ B, float beta, float* __restrict__ C, int chunks, bool partial)
{
    static_assert(BM > 0 && BN > 0 && BK > 0 && TM > 0 && TN > 0);

    // BM、TM 对应 y（行）；BN、TN 对应 x（列）。
    constexpr int THREADS_X = K9_CEIL_DIV(BN, TN);
    constexpr int THREADS_Y = K9_CEIL_DIV(BM, TM);
    constexpr int NT = THREADS_X * THREADS_Y;
    constexpr int LA = 4 * K9_CEIL_DIV(BM * BK, 4 * NT);
    constexpr int LB = 4 * K9_CEIL_DIV(BK * BN, 4 * NT);
    static_assert(NT <= 1024);

    const int tid = threadIdx.x;
    const int thread_x = tid % THREADS_X;
    const int thread_y = (tid / THREADS_X) * TM;
    const size_t block_x = size_t(blockIdx.x) * BN;
    const size_t block_y = size_t(blockIdx.y) * BM;

    extern __shared__ float storage[]; auto As=reinterpret_cast<float (*)[BK*(BM+1)]>(storage); auto Bs=reinterpret_cast<float (*)[BK*BN]>(storage+2*BK*(BM+1));
    float ar[LA], br[LB]; // 下一 tile 的搬运寄存器
    float af[TM], bf[TN]; // 当前计算使用的片段
    float acc[TM][TN] = {};
    const size_t begin = size_t(blockIdx.z) * chunks;
    const size_t end = min(size_t(K), begin + size_t(chunks));
    if (partial) C += size_t(blockIdx.z) * M * N;

    // Global → 寄存器：按元素编号分工，矩阵边界外补零。
    auto prefetch = [&](size_t k0) {
        if ((K & 3)==0 && (k0 & 3)==0) {
            #pragma unroll
            for(int q=0;q<(BM*BK/4+NT-1)/NT;++q){int p=(q*NT+tid)*4;
                if(p<BM*BK){size_t r=block_y+p/BK,c=k0+p%BK;
                    float4 v=make_float4(0,0,0,0);if(r<size_t(M)&&c+3<end)v=*reinterpret_cast<const float4*>(A+r*K+c);
                    ar[q*4]=v.x;ar[q*4+1]=v.y;ar[q*4+2]=v.z;ar[q*4+3]=v.w;
                }
            }
        } else {
            #pragma unroll
            for(int q=0;q<LA;++q){int p=(q/4*NT+tid)*4+q%4;ar[q]=0;if(p<BM*BK){size_t r=block_y+p/BK,c=k0+p%BK;if(r<size_t(M)&&c<end)ar[q]=A[r*K+c];}}
        }
        if((N&3)==0){
            #pragma unroll
            for(int q=0;q<(BK*BN/4+NT-1)/NT;++q){int p=(q*NT+tid)*4;
                if(p<BK*BN){size_t r=k0+p/BN,c=block_x+p%BN;
                    float4 v=make_float4(0,0,0,0);if(r<end&&c+3<size_t(N))v=*reinterpret_cast<const float4*>(B+r*N+c);
                    br[q*4]=v.x;br[q*4+1]=v.y;br[q*4+2]=v.z;br[q*4+3]=v.w;
                }
            }
        } else {
            #pragma unroll
            for(int q=0;q<LB;++q){int p=(q/4*NT+tid)*4+q%4;br[q]=0;if(p<BK*BN){size_t r=k0+p/BN,c=block_x+p%BN;if(r<end&&c<size_t(N))br[q]=B[r*N+c];}}
        }
    };

    // 寄存器 → 指定的共享内存缓冲区。
    auto publish = [&](int buffer) {
        #pragma unroll
        for (int q = 0; q < LA; ++q) {
            size_t p = size_t(q / 4 * NT + tid) * 4 + q % 4;
            if (p < size_t(BM) * BK) As[buffer][(p % BK) * (BM + 1) + p / BK] = ar[q];
        }
        #pragma unroll
        for (int q = 0; q < LB; ++q) {
            size_t p = size_t(q / 4 * NT + tid) * 4 + q % 4;
            if (p < size_t(BK) * BN) Bs[buffer][p] = br[q];
        }
    };

    auto copy_async = [&](size_t k0,int buffer) {
        for(int p=tid;p<BM*BK;p+=NT){int row=p/BK,k=p%BK;size_t r=block_y+row,c=k0+k;
            bool valid=r<size_t(M)&&c<end;const float* src=valid?A+r*K+c:A;
            unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(&As[buffer][k*(BM+1)+row]));
            int bytes=valid?4:0;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"::"r"(dst),"l"(src),"r"(bytes):"memory");
        }
        for(int p=tid;p<BK*BN;p+=NT){int k=p/BN,col=p%BN;size_t r=k0+k,c=block_x+col;
            bool valid=r<end&&c<size_t(N);const float* src=valid?B+r*N+c:B;
            unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(&Bs[buffer][p]));int bytes=valid?4:0;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"::"r"(dst),"l"(src),"r"(bytes):"memory");
        }
        asm volatile("cp.async.commit_group;":::"memory");
    };
    int current = 0;
    if (begin < end) {
        prefetch(begin);
        publish(current);
        __syncthreads();
    }

    for (size_t k0 = begin; k0 < end; k0 += BK) {
        bool has_next = k0 + BK < end;
        if(has_next){if constexpr(METHOD_ASYNC)copy_async(k0+BK,current^1);else prefetch(k0+BK);} // 提前加载下一 tile

        if constexpr(METHOD_REGPIPE){
            float fa[2][TM],fb[2][TN];
            #pragma unroll
            for(int y=0;y<TM;++y)fa[0][y]=thread_y+y<BM?As[current][thread_y+y]:0;
            #pragma unroll
            for(int x=0;x<TN;++x)fb[0][x]=thread_x+x*THREADS_X<BN?Bs[current][thread_x+x*THREADS_X]:0;
            #pragma unroll
            for(int k=0;k<BK;++k){int now=k&1,nxt=now^1;
                if(k+1<BK){
                    #pragma unroll
                    for(int y=0;y<TM;++y)fa[nxt][y]=thread_y+y<BM?As[current][(k+1)*(BM+1)+thread_y+y]:0;
                    #pragma unroll
                    for(int x=0;x<TN;++x)fb[nxt][x]=thread_x+x*THREADS_X<BN?Bs[current][(k+1)*BN+thread_x+x*THREADS_X]:0;
                }
                #pragma unroll
                for(int y=0;y<TM;++y)
                    #pragma unroll
                    for(int x=0;x<TN;++x)acc[y][x]+=fa[now][y]*fb[now][x];
            }
        } else {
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

        }
        if (has_next) {
            if constexpr(METHOD_ASYNC){asm volatile("cp.async.wait_group 0;":::"memory");}else publish(current^1);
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
    constexpr int NT = THREADS_X * THREADS_Y;
    constexpr int LA = CEIL_DIV(BM * BK, NT);
    constexpr int LB = CEIL_DIV(BK * BN, NT);
    static_assert(NT <= 1024);

    const int tid = threadIdx.x;
    const int thread_x = tid % THREADS_X;
    const int thread_y = (tid / THREADS_X) * TM;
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



__global__ void reduce9(int M,int N,int parts,float alpha,float beta,const float* W,float* C){
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x,count=size_t(M)*N;
    if(i>=count)return;float sum=0;for(int j=0;j<parts;++j)sum+=W[size_t(j)*count+i];
    C[i]=alpha*sum+(beta==0?0.f:beta*C[i]);
}
template<int BM,int BN,int BK,int TM,int TN>
cudaError_t candidate9(int M,int N,int K,float alpha,const float* A,const float* B,float beta,float* C,float* W,int chunk){
    constexpr int smem=2*BK*(BM+1+BN)*sizeof(float); static cudaError_t setup=cudaFuncSetAttribute(tiled9<BM,BN,BK,TM,TN>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem); if(setup!=cudaSuccess)return setup; int parts=(K>0&&chunk<K)?(K-1)/chunk+1:1;
    dim3 grid((N-1)/BN+1,(M-1)/BM+1,parts);
    tiled9<BM,BN,BK,TM,TN><<<grid,((BN-1)/TN+1)*((BM-1)/TM+1),smem>>>(M,N,K,alpha,A,B,beta,parts>1?W:C,chunk,parts>1);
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

inline size_t workspace9(int M,int N,int K){return (N<=128 && K>=512)?size_t(M)*N*((K-1)/1024+1):1;}
inline cudaError_t launch9(int id,int chunk,int M,int N,int K,float alpha,const float* A,const float* B,float beta,float* C,float* W){
    if(M<0||N<0||K<0)return cudaErrorInvalidValue;if(M==0||N==0)return cudaSuccess;
    if(id==25)return launch_narrow9(M,N,K,alpha,A,B,beta,C,W,chunk);
    if(id==0)return launch_mysgemm_v8(M,N,K,alpha,A,B,beta,C,W,workspace9(M,N,K));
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






}

#include <map>
#include <tuple>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <stdexcept>
inline size_t workspace9(int M,int N,int K){return method0::workspace9(M,N,K);}
inline cudaError_t launch9(int id,int chunk,int M,int N,int K,float alpha,const float* A,const float* B,float beta,float* C,float* W){
 static std::map<std::tuple<int,int,int>,int> plan;static bool loaded=false;
 if(!loaded){std::ifstream in("method_plan.csv");std::string line;while(std::getline(in,line)){std::replace(line.begin(),line.end(),',',' ');std::istringstream s(line);int m,n,k,v;if(s>>m>>n>>k>>v)plan[{m,n,k}]=v;}loaded=true;}
 int v=0;auto it=plan.find({M,N,K});if(it!=plan.end())v=it->second;
 switch(v){case 1:return method1::launch9(id,chunk,M,N,K,alpha,A,B,beta,C,W);case 2:return method2::launch9(id,chunk,M,N,K,alpha,A,B,beta,C,W);case 3:return method3::launch9(id,chunk,M,N,K,alpha,A,B,beta,C,W);default:return method0::launch9(id,chunk,M,N,K,alpha,A,B,beta,C,W);}
}
