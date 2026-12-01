#pragma once
#include <cuda_runtime.h>
#include <cuda/barrier>
#include <algorithm>
#include "cutlass_threadblock_swizzle.h"

// RTX SM120 SIMT adaptation of CUTLASS producer/consumer scheduling concepts.
// Arithmetic is kernel7's row-major FP32 8x8 microtile, in increasing K order.
// This is not an SM90 TMA/WGMMA kernel or a CUTLASS library instantiation.
namespace kernel7_ws {
using Barrier = cuda::barrier<cuda::thread_scope_block>;
struct Tile { int m,n; bool valid; };
template<bool Raster> __host__ __device__ inline Tile tile_coord(int task,int mt,int nt) {
    if constexpr(!Raster) return {task/nt, task%nt, task<mt*nt};
    else {
        using S=cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>;
        int log=S::get_log_tile({mt,nt,1}), width=1<<log, gx=mt*width;
        int x=task%gx,y=task/gx;
        int m=x>>log,n=(y<<log)+(x&(width-1));
        return {m,n,m<mt&&n<nt};
    }
}

// Cooperative: Lanes=1, Consumers=256: two 128-thread groups split M.
// Ping-pong: Lanes=2, Consumers=128: one 128-thread group per output tile.
// Hybrid: Lanes=2, Consumers=256: two cooperative groups per tile, two tiles.
template<int Lanes,int Consumers,bool Raster>
__global__ __launch_bounds__(32+Lanes*Consumers,1)
void persistent(int M,int N,int K,float alpha,const float* A,
                           const float* B,float beta,float* C,int tasks) {
    constexpr int BM=128,BN=128,BK=8,Microtiles=256/Consumers;
    constexpr int Producer=32;
    __shared__ float sa[Lanes][2][BM*BK], sb[Lanes][2][BK*BN];
    __shared__ Barrier filled[Lanes][2], empty[Lanes][2];
    if(threadIdx.x==0) {
        for(int lane=0;lane<Lanes;lane++)for(int slot=0;slot<2;slot++) {
            init(&filled[lane][slot],Producer+Consumers);
            init(&empty[lane][slot],Producer+Consumers);
        }
    }
    __syncthreads();
    const int mt=(M+127)/128,nt=(N+127)/128;
    const int kt=K/8+(K%8!=0);
    const int batches=(tasks+Lanes-1)/Lanes;
    const int iterations=(batches-1-int(blockIdx.x))/int(gridDim.x)+1;
    if(threadIdx.x<Producer) {
        int tid=threadIdx.x;
        // Ordered producer visits output lanes 0,1 for each K stage. Each lane
        // has its own two-slot ring and independent empty/filled phase barriers.
        for(int iteration=0;iteration<iterations;iteration++) {
            int batch=blockIdx.x+iteration*gridDim.x;
            for(int k=0;k<kt;k++)for(int lane=0;lane<Lanes;lane++) {
                int seq=iteration*kt+k,slot=seq&1;
                if(seq>=2)empty[lane][slot].arrive_and_wait();
                Tile tile=tile_coord<Raster>(batch*Lanes+lane,mt,nt);
                if(batch*Lanes+lane>=tasks)tile.valid=false;
                for(int p=tid;p<BM*BK;p+=Producer) {
                    int row=tile.m*BM+p/BK,col=k*BK+p%BK;
                    sa[lane][slot][p]=tile.valid&&row<M&&col<K?A[size_t(row)*K+col]:0.f;
                }
                for(int p=tid;p<BK*BN;p+=Producer) {
                    int row=k*BK+p/BN,col=tile.n*BN+p%BN;
                    sb[lane][slot][p]=tile.valid&&row<K&&col<N?B[size_t(row)*N+col]:0.f;
                }
                (void)filled[lane][slot].arrive();
            }
        }
        // Drain the last outstanding consumer releases before reinitialization.
        int total=iterations*kt;
        for(int seq=(total>2?total-2:0);seq<total;seq++)
            for(int lane=0;lane<Lanes;lane++)empty[lane][seq&1].arrive_and_wait();
    } else {
        int lane=(int(threadIdx.x)-Producer)/Consumers;
        int local=(int(threadIdx.x)-Producer)%Consumers;
        for(int iteration=0;iteration<iterations;iteration++) {
            int batch=blockIdx.x+iteration*gridDim.x;
            Tile tile=tile_coord<Raster>(batch*Lanes+lane,mt,nt);
            if(batch*Lanes+lane>=tasks)tile.valid=false;
            float acc[Microtiles][8][8]={};
            for(int k0=0;k0<kt;k0++) {
                int seq=iteration*kt+k0,slot=seq&1;
                filled[lane][slot].arrive_and_wait();
                #pragma unroll
                for(int k=0;k<8;k++) {
                    #pragma unroll
                    for(int q=0;q<Microtiles;q++) {
                        int tid=local+q*Consumers;
                        int ty=(tid/16)*8,tx=(tid%16)*8;
                        float af[8],bf[8];
                        #pragma unroll
                        for(int y=0;y<8;y++)af[y]=sa[lane][slot][(ty+y)*8+k];
                        #pragma unroll
                        for(int x=0;x<8;x++)bf[x]=sb[lane][slot][k*128+tx+x];
                        #pragma unroll
                        for(int y=0;y<8;y++)
                            #pragma unroll
                            for(int x=0;x<8;x++)acc[q][y][x]+=af[y]*bf[x];
                    }
                }
                (void)empty[lane][slot].arrive();
            }
            // Independent lane barriers let the other consumer compute while
            // this lane performs its epilogue (no CTA-wide barrier here).
            #pragma unroll
            for(int q=0;q<Microtiles;q++) {
                int tid=local+q*Consumers;
                int ty=(tid/16)*8,tx=(tid%16)*8;
                for(int y=0;y<8;y++)for(int x=0;x<8;x++) {
                    int row=tile.m*128+ty+y,col=tile.n*128+tx+x;
                    if(tile.valid&&row<M&&col<N) {
                        size_t p=size_t(row)*N+col;
                        C[p]=alpha*acc[q][y][x]+(beta==0.f?0.f:beta*C[p]);
                    }
                }
            }
        }
    }
    __syncthreads();
    if(threadIdx.x==0)for(int lane=0;lane<Lanes;lane++)for(int slot=0;slot<2;slot++) {
        filled[lane][slot].~Barrier();empty[lane][slot].~Barrier();
    }
}

// A plan caches launch resources outside the timed region. No per-call device
// property queries, allocations, host synchronization, or alternate-kernel fallback.
template<int Lanes,int Consumers,bool Raster> struct Plan {
    int sm_count=0,blocks_per_sm=0;
    cudaError_t initialize() {
        int device;auto e=cudaGetDevice(&device);if(e!=cudaSuccess)return e;
        e=cudaDeviceGetAttribute(&sm_count,cudaDevAttrMultiProcessorCount,device);
        if(e!=cudaSuccess)return e;
        return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm,
            persistent<Lanes,Consumers,Raster>,32+Lanes*Consumers,0);
    }
    cudaError_t run(int M,int N,int K,float alpha,const float*A,const float*B,
                    float beta,float*C,cudaStream_t stream=0)const {
        if(M<0||N<0||K<0)return cudaErrorInvalidValue;
        if(!M||!N)return cudaSuccess;
        if(sm_count<=0||blocks_per_sm<=0)return cudaErrorInvalidConfiguration;
        int mt=(M+127)/128,nt=(N+127)/128,tasks=mt*nt;
        if constexpr(Raster) {
            using S=cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>;
            dim3 g=S::get_grid_shape({mt,nt,1});tasks=int(g.x*g.y);
        }
        int blocks=std::min(sm_count,(tasks+Lanes-1)/Lanes);
        persistent<Lanes,Consumers,Raster><<<blocks,32+Lanes*Consumers,0,stream>>>
            (M,N,K,alpha,A,B,beta,C,tasks);
        return cudaGetLastError();
    }
};
}

