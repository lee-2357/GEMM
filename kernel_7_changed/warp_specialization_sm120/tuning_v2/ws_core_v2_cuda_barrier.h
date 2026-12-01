#pragma once
#include <cuda_runtime.h>
#include <cuda/barrier>
#include <cuda_pipeline.h>
#include <algorithm>
#include "../cutlass_threadblock_swizzle.h"

// RTX SM120 SIMT adaptation of CUTLASS producer/consumer scheduling concepts.
// Arithmetic is kernel7's row-major FP32 8x8 microtile, in increasing K order.
// This is not an SM90 TMA/WGMMA kernel or a CUTLASS library instantiation.
namespace kernel7_ws_v2 {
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
template<int Lanes,int BM,int BN,int BK,int TM,int TN,int Producer,bool Raster,int Residency=1>
__global__ __launch_bounds__(Producer+Lanes*((BM/TM)*(BN/TN)),1)
void persistent(int M,int N,int K,float alpha,const float* A,
                           const float* B,float beta,float* C,int tasks) {
    constexpr int Consumers=(BM/TM)*(BN/TN);
    static_assert(BM%TM==0 && BN%TN==0);
    extern __shared__ __align__(16) unsigned char storage[];
    auto sa=reinterpret_cast<float (*)[2][BM*(BK+4)]>(storage);
    auto sb=reinterpret_cast<float (*)[2][BK*BN]>(storage+Lanes*2*BM*(BK+4)*sizeof(float));
    __shared__ Barrier filled[Lanes][2], empty[Lanes][2];
    if(threadIdx.x==0) {
        for(int lane=0;lane<Lanes;lane++)for(int slot=0;slot<2;slot++) {
            init(&filled[lane][slot],(Producer+Consumers)/32);
            init(&empty[lane][slot],(Producer+Consumers)/32);
        }
    }
    __syncthreads();
    const int mt=(M+BM-1)/BM,nt=(N+BN-1)/BN;
    const int kt=K/BK+(K%BK!=0);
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
                if(seq>=2){if((tid&31)==0)empty[lane][slot].arrive_and_wait();__syncwarp();}
                Tile tile=tile_coord<Raster>(batch*Lanes+lane,mt,nt);
                if(batch*Lanes+lane>=tasks)tile.valid=false;
                if ((K&3)==0 && (N&3)==0) {
                    for(int p=tid*4;p<BM*BK;p+=Producer*4){
                        int row=tile.m*BM+p/BK,col=k*BK+p%BK;
                        bool valid=tile.valid&&row<M&&col+3<K;
                        __pipeline_memcpy_async(&sa[lane][slot][(p/BK)*(BK+4)+p%BK], valid?A+size_t(row)*K+col:A,16, valid?0:16);
                    }
                    for(int p=tid*4;p<BK*BN;p+=Producer*4){
                        int row=k*BK+p/BN,col=tile.n*BN+p%BN;
                        bool valid=tile.valid&&row<K&&col+3<N;
                        __pipeline_memcpy_async(&sb[lane][slot][p],valid?B+size_t(row)*N+col:B,16,valid?0:16);
                    }
                    __pipeline_commit();
                    __pipeline_wait_prior(0);
                } else {
                    for(int p=tid;p<BM*BK;p+=Producer){
                        int row=tile.m*BM+p/BK,col=k*BK+p%BK;
                        sa[lane][slot][(p/BK)*(BK+4)+p%BK]=tile.valid&&row<M&&col<K?A[size_t(row)*K+col]:0.f;
                    }
                    for(int p=tid;p<BK*BN;p+=Producer){
                        int row=k*BK+p/BN,col=tile.n*BN+p%BN;
                        sb[lane][slot][p]=tile.valid&&row<K&&col<N?B[size_t(row)*N+col]:0.f;
                    }
                }
                __syncwarp();
                if((tid&31)==0)(void)filled[lane][slot].arrive();
            }
        }
        // Drain the last outstanding consumer releases before reinitialization.
        int total=iterations*kt;
        for(int seq=(total>2?total-2:0);seq<total;seq++)
            for(int lane=0;lane<Lanes;lane++){if((tid&31)==0)empty[lane][seq&1].arrive_and_wait();__syncwarp();}
    } else {
        int lane=(int(threadIdx.x)-Producer)/Consumers;
        int local=(int(threadIdx.x)-Producer)%Consumers;
        for(int iteration=0;iteration<iterations;iteration++) {
            int batch=blockIdx.x+iteration*gridDim.x;
            Tile tile=tile_coord<Raster>(batch*Lanes+lane,mt,nt);
            if(batch*Lanes+lane>=tasks)tile.valid=false;
            float acc[TM][TN]={};
            for(int k0=0;k0<kt;k0++) {
                int seq=iteration*kt+k0,slot=seq&1;
                if((local&31)==0)filled[lane][slot].arrive_and_wait();
                __syncwarp();
                const int ty=local/(BN/TN);
                const int tx=(local%(BN/TN))*(TN>=8?TN/2:TN);
                float af[2][TM],bf[2][TN];
                auto fragment=[&](int k,int slot){
                    #pragma unroll
                    for(int y=0;y<TM;y++)af[slot][y]=sa[lane][seq&1][(ty+y*(BM/TM))*(BK+4)+k];
                    if constexpr(TN==8){
                        float4 lo=*reinterpret_cast<const float4*>(&sb[lane][seq&1][k*BN+tx]);
                        float4 hi=*reinterpret_cast<const float4*>(&sb[lane][seq&1][k*BN+tx+BN/2]);
                        bf[slot][0]=lo.x;bf[slot][1]=lo.y;bf[slot][2]=lo.z;bf[slot][3]=lo.w;
                        bf[slot][4]=hi.x;bf[slot][5]=hi.y;bf[slot][6]=hi.z;bf[slot][7]=hi.w;
                    }else{
                        #pragma unroll
                        for(int x=0;x<TN;x++)bf[slot][x]=sb[lane][seq&1][k*BN+tx+x];
                    }
                };
                fragment(0,0);
                #pragma unroll
                for(int k=0;k<BK;k++) {
                    if(k+1<BK)fragment(k+1,(k+1)&1);
                    #pragma unroll
                    for(int y=0;y<TM;y++)
                        #pragma unroll
                        for(int x=0;x<TN;x++)acc[y][x]+=af[k&1][y]*bf[k&1][x];
                }
                __syncwarp();
                if((local&31)==0)(void)empty[lane][slot].arrive();
            }
            // Independent lane barriers let the other consumer compute while
            // this lane performs its epilogue (no CTA-wide barrier here).
            int ty=local/(BN/TN);
            int tx=(local%(BN/TN))*(TN>=8?TN/2:TN);
            #pragma unroll
            for(int y=0;y<TM;y++)
                #pragma unroll
                for(int x=0;x<TN;x++) {
                    int col=TN>=8?tx+(x%(TN/2))+(x/(TN/2))*(BN/2):tx+x;
                    int row=tile.m*BM+ty+y*(BM/TM);col+=tile.n*BN;
                    if(tile.valid&&row<M&&col<N) {
                        size_t p=size_t(row)*N+col;
                        C[p]=alpha*acc[y][x]+(beta==0.f?0.f:beta*C[p]);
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
template<int Lanes,int BM,int BN,int BK,int TM,int TN,int Producer,bool Raster,int Residency=1> struct Plan {
    int sm_count=0,blocks_per_sm=0;
    cudaError_t initialize() {
        int device;auto e=cudaGetDevice(&device);if(e!=cudaSuccess)return e;
        e=cudaDeviceGetAttribute(&sm_count,cudaDevAttrMultiProcessorCount,device);
        if(e!=cudaSuccess)return e;
        constexpr int shared=Lanes*2*(BM*(BK+4)+BK*BN)*sizeof(float);
        if constexpr(shared>48000){
            e=cudaFuncSetAttribute(persistent<Lanes,BM,BN,BK,TM,TN,Producer,Raster,Residency>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);
            if(e!=cudaSuccess)return e;
        }
        return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm,
            persistent<Lanes,BM,BN,BK,TM,TN,Producer,Raster,Residency>,Producer+Lanes*((BM/TM)*(BN/TN)),shared);
    }
    cudaError_t run(int M,int N,int K,float alpha,const float*A,const float*B,
                    float beta,float*C,cudaStream_t stream=0)const {
        if(M<0||N<0||K<0)return cudaErrorInvalidValue;
        if(!M||!N)return cudaSuccess;
        if(sm_count<=0||blocks_per_sm<=0)return cudaErrorInvalidConfiguration;
        int mt=(M+BM-1)/BM,nt=(N+BN-1)/BN,tasks=mt*nt;
        if constexpr(Raster) {
            using S=cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>;
            dim3 g=S::get_grid_shape({mt,nt,1});tasks=int(g.x*g.y);
        }
        int blocks=std::min(sm_count*std::min(Residency,blocks_per_sm),(tasks+Lanes-1)/Lanes);
        persistent<Lanes,BM,BN,BK,TM,TN,Producer,Raster,Residency><<<blocks,Producer+Lanes*((BM/TM)*(BN/TN)),Lanes*2*(BM*(BK+4)+BK*BN)*sizeof(float),stream>>>
            (M,N,K,alpha,A,B,beta,C,tasks);
        return cudaGetLastError();
    }
};
}

