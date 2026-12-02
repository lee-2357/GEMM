#pragma once
#include <cuda_runtime.h>
#include <cuda/barrier>
#include <cuda_pipeline.h>
#include <algorithm>
// Standalone mapping; no CUTLASS dependency.

/*
输出 tile 列表
  ↓
线性 task 映射到 (m,n)
  ↓
Producer 异步加载 A/B 到双缓冲共享内存
  ↓
具名屏障协调 Producer 和 Consumer
  ↓
Consumer 从共享内存读取数据并做局部 FP32 GEMM
  ↓
alpha*A*B + beta*C 写回全局显存
*/

/*
最主要的特点是：

按线程块 persistent 调度
不是只启动一次就退出的普通 GEMM
Producer 与 Consumer 角色固定
每个 lane 独立做双缓冲流水
每个线程负责规整的局部输出 tile
没有使用 CTA-wide barrier 做 epilogue 同步
*/

/*
对目前代码的核心问题：
1.producer 和 consumer对于blackwell架构的显卡来说，是真正的硬件级别上的区别吗，就是有的thread天生就是producer, 有的天生就是consumer
2.为什么不是只启动一次就退出的普通GEMM, 这段话的意思是这个代码不是只计算一次GEMM运算就退出吗，而是把所有的GEMM运算全部算完才退出吗？这个特性在代码里面怎么体现出来的
*/

// RTX SM120 SIMT adaptation of CUTLASS producer/consumer scheduling concepts.
// Arithmetic is row-major FP32 FMA in increasing K order; microtiles are tuned.
// This is not an SM90 TMA/WGMMA kernel or a CUTLASS library instantiation.
namespace standalone_ws {
    //它执行 PTX 指令 bar.sync：当前线程在编号为 id 的屏障处等待，直到预期的 count 个线程都到达，之后才继续执行。
__device__ __forceinline__ void named_wait(int id,int count){asm volatile("bar.sync %0, %1;"::"r"(id),"r"(count):"memory");}
__device__ __forceinline__ void named_arrive(int id,int count){asm volatile("bar.arrive %0, %1;"::"r"(id),"r"(count):"memory");} // PTX 把参数放入GPU寄存器操作？

struct Tile { int m,n; bool valid; };
/*
task 是第几个输出 tile 的编号，范围通常是 0 到 mt * nt - 1。它不是矩阵元素坐标，也不是 CTA 编号。在 kernel 中它由 batch * Lanes + lane 得到。
mt、nt 分别是 M、N 方向上有多少个 tile。函数返回的 m、n 是 tile 坐标，不是元素下标。
Tile 里还包含 valid，表示 task 是否在有效 tile 范围内。
*/
template<bool Raster,int Width> __host__ __device__ inline Tile tile_coord(int task,int mt,int nt){
 if constexpr(!Raster)return {task/nt,task%nt,task<mt*nt};
 int width;
 if constexpr(Width==0)width=nt%4==0&&nt>=4?4:nt%2==0&&nt>=2?2:1;
 else width=Width<nt?Width:nt;
 int strip=task/(mt*width),n0=strip*width;
 int actual=width<nt-n0?width:nt-n0;
 int offset=task-strip*mt*width;
 return {offset/actual,n0+offset%actual,task<mt*nt};
}

// Tunable persistent SIMT producer/consumer pipeline. Configurations determine
// the tile and consumer count; public plans preserve each schedule family.
/*
Lanes	每个threadblock同时处理多少个输出 tile
BM, BN, BK	共享内存中的大 tile 尺寸
TM, TN	单个thread负责的计算尺寸
Producer	专门负责异步搬运的线程数
Raster	是否启用 tile 坐标 swizzle
Residency	每个 SM 最大驻留线程块倍数限制
*/
template<int Lanes,int BM,int BN,int BK,int TM,int TN,int Producer,bool Raster,int Residency=1,int Width=0>
__global__ __launch_bounds__(Producer+Lanes*((BM/TM)*(BN/TN)),1) // 第一个参数计算的是producer+consumer的总数
void persistent(int M,int N,int K,float alpha,const float* A,
                           const float* B,float beta,float* C,int tasks) {// tasks就是当前threadblock需要执行的task的个数
    constexpr int Consumers=(BM/TM)*(BN/TN); // 这个直接算出来的应该是thread的个数（不考虑ceil floor区别的情况下）
    //那这个也可以表示“每个线程块处理多少个 Consumer”吗？
    static_assert(BM%TM==0 && BN%TN==0); // 检查整除，说明这个在代码中应该是已经设置好了，必须可以整除吗？
    extern __shared__ __align__(16) unsigned char storage[];// __align__强制编译器将该数组的起始地址按 16 字节对齐
    // sa等效于一个三维数组 float sa[N][2][BM*(BK+4)] 的首元素指针
    auto sa=reinterpret_cast<float (*)[2][BM*(BK+4)]>(storage); // +4是属于padding, 环节bank conflict
    auto sb=reinterpret_cast<float (*)[2][BK*BN]>(storage+Lanes*2*BM*(BK+4)*sizeof(float));
    const int mt=(M+BM-1)/BM,nt=(N+BN-1)/BN; // 应该属于DIV_CEIL(M,BM);?
    const int kt=K/BK+(K%BK!=0);
    // kt：K 方向需要多少个迭代阶段
    // batches：计算当前线程块需要执行多少轮
    const int batches=(tasks+Lanes-1)/Lanes; // batches = DIV_CEIL(tasks, Lanes);
    const int iterations=(batches-1-int(blockIdx.x))/int(gridDim.x)+1;// 它做的是整除向上取整，专门用来算“从 blockIdx.x 开始、步长为 gridDim.x、上界为 batches 的等差数列有多少项”。
    // 这是持久化调度：一个线程块可能处理多个线性的任务批次。这是什么意思？
    if(threadIdx.x<Producer) {// 前Producer个thread都作为Producer
        int tid=threadIdx.x;
        // Ordered producer visits output lanes 0,1 for each K stage. Each lane
        // has its own two-slot ring and independent empty/filled phase barriers.
        /*
        batch
            -> lane
                -> k
                    -> 加载 A tile
                    -> 加载 B tile
                    -> 发起具名屏障
                    ?????????
        */
        for(int iteration=0;iteration<iterations;iteration++) {
            int batch=blockIdx.x+iteration*gridDim.x;
            for(int k=0;k<kt;k++)for(int lane=0;lane<Lanes;lane++) {
                // seq：当前 CTA 处理序列中的 K 分块编号。iteration 表示这个 CTA 正在处理第几轮 batch，k 表示该轮里的第几个 K 分块；合起来让编号连续递增。
                // slot：当前 K 分块使用哪个共享内存缓冲槽。
                int seq=iteration*kt+k,slot=seq&1;
                // 不知道这里的id为什么是这个表达式2+lane*4+slot*2？
                if(seq>=2) named_wait(2+lane*4+slot*2,Producer+Consumers);
                Tile tile=tile_coord<Raster,Width>(batch*Lanes+lane,mt,nt);
                if(batch*Lanes+lane>=tasks)tile.valid=false;
                // 等效于K%4==0
                if ((K&3)==0) {
                    for(int p=tid*4;p<BM*BK;p+=Producer*4){
                        // row和col分别表示当前thread需要搬运的（4个float）的全局列坐标起始row和col
                        int row=tile.m*BM+p/BK,col=k*BK+p%BK;
                        bool valid=tile.valid&&row<M&&col+3<K;
                        // __pipeline_memcpy_async 来源于：#include <cuda_pipeline_primitives.h>
                        /*
                        • 所属层级：它是 CUDA 设备端（Device-Callable）底层原语（Primitives）API 的一部分，
                        专门用于在没有 ISO C++11 及以上标准兼容性的编译环境下，提供类似 C 语言风格的底层异步流水线接口。
                        • 硬件映射：在支持 Ampere（计算能力 8.0）及更高架构的 GPU 上，
                        它直接封装了硬件级的异步内存拷贝指令（LDGSTS，即绕过寄存器直接将全局内存 Global Memory 数据加载到共享内存 Shared Memory）。
                        */
                        __pipeline_memcpy_async(&sa[lane][slot][(p/BK)*(BK+4)+p%BK], valid?A+size_t(row)*K+col:A,16, valid?0:16);
                    }
                } else {
                    for(int p=tid;p<BM*BK;p+=Producer){
                        int row=tile.m*BM+p/BK,col=k*BK+p%BK;
                        bool valid=tile.valid&&row<M&&col<K;
                        __pipeline_memcpy_async(&sa[lane][slot][(p/BK)*(BK+4)+p%BK], valid?A+size_t(row)*K+col:A,4,valid?0:4);
                    }
                }
                if ((N&3)==0) {
                    for(int p=tid*4;p<BK*BN;p+=Producer*4){
                        int row=k*BK+p/BN,col=tile.n*BN+p%BN;
                        bool valid=tile.valid&&row<K&&col+3<N;
                        __pipeline_memcpy_async(&sb[lane][slot][p],valid?B+size_t(row)*N+col:B,16,valid?0:16);
                    }
                } else {
                    for(int p=tid;p<BK*BN;p+=Producer){
                        int row=k*BK+p/BN,col=tile.n*BN+p%BN;
                        bool valid=tile.valid&&row<K&&col<N;
                        __pipeline_memcpy_async(&sb[lane][slot][p],valid?B+size_t(row)*N+col:B,4,valid?0:4);
                    }
                }
                __pipeline_commit();__pipeline_wait_prior(0);

                named_arrive(1+lane*4+slot*2,Producer+Consumers);
            }
        }
        // Drain the last outstanding consumer releases before reinitialization.
        int total=iterations*kt;
        for(int seq=(total>2?total-2:0);seq<total;seq++)
            for(int lane=0;lane<Lanes;lane++){named_wait(2+lane*4+(seq&1)*2,Producer+Consumers);}
    } else {// 不是前Producers的thread都是consumer
        int lane=(int(threadIdx.x)-Producer)/Consumers;// lane：该线程负责几个 lane 中的哪一个
        int local=(int(threadIdx.x)-Producer)%Consumers;// local：线程在当前输出 tile 内的编号
        for(int iteration=0;iteration<iterations;iteration++) {
            int batch=blockIdx.x+iteration*gridDim.x;
            Tile tile=tile_coord<Raster,Width>(batch*Lanes+lane,mt,nt);
            if(batch*Lanes+lane>=tasks)tile.valid=false;
            float acc[TM][TN]={};// acc：累加结果片段
            for(int k0=0;k0<kt;k0++) {
                int seq=iteration*kt+k0,slot=seq&1;
                named_wait(1+lane*4+slot*2,Producer+Consumers);
                const int ty=local/(BN/TN);
                const int tx=(local%(BN/TN))*(TN>=8?TN/2:TN);
                float af[2][TM],bf[2][TN];
                // af：A 的局部矩阵片段； bf：B 的局部矩阵片段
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
                        for(int x=0;x<TN;x++){int col=TN>=8?tx+x%(TN/2)+(x/(TN/2))*(BN/2):tx+x;bf[slot][x]=sb[lane][seq&1][k*BN+col];}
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
                named_arrive(2+lane*4+slot*2,Producer+Consumers);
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

}

// A plan caches launch resources outside the timed region. No per-call device
// property queries, allocations, host synchronization, or alternate-kernel fallback.
template<int Lanes,int BM,int BN,int BK,int TM,int TN,int Producer,bool Raster,int Residency=1,int Width=0> struct Plan {
    int sm_count=0,blocks_per_sm=0;
    cudaError_t initialize() {
        int device;auto e=cudaGetDevice(&device);if(e!=cudaSuccess)return e;
        e=cudaDeviceGetAttribute(&sm_count,cudaDevAttrMultiProcessorCount,device);
        if(e!=cudaSuccess)return e;
        constexpr int shared=Lanes*2*(BM*(BK+4)+BK*BN)*sizeof(float);
        if constexpr(shared>48000){
            e=cudaFuncSetAttribute(persistent<Lanes,BM,BN,BK,TM,TN,Producer,Raster,Residency,Width>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);
            if(e!=cudaSuccess)return e;
        }
        return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm,
            persistent<Lanes,BM,BN,BK,TM,TN,Producer,Raster,Residency,Width>,Producer+Lanes*((BM/TM)*(BN/TN)),shared);
    }
    cudaError_t run(int M,int N,int K,float alpha,const float*A,const float*B,
                    float beta,float*C,cudaStream_t stream=0)const {
        if(M<0||N<0||K<0)return cudaErrorInvalidValue;
        if(!M||!N)return cudaSuccess;
        if(sm_count<=0||blocks_per_sm<=0)return cudaErrorInvalidConfiguration;
        int mt=(M+BM-1)/BM,nt=(N+BN-1)/BN,tasks=mt*nt;
        if constexpr(Raster) {

            // No-padding CUTLASS-style rasterization: nt is divisible by the chosen width.
            tasks=mt*nt;
        }
        int blocks=std::min(sm_count*std::min(Residency,blocks_per_sm),(tasks+Lanes-1)/Lanes);
        persistent<Lanes,BM,BN,BK,TM,TN,Producer,Raster,Residency,Width><<<blocks,Producer+Lanes*((BM/TM)*(BN/TN)),Lanes*2*(BM*(BK+4)+BK*BN)*sizeof(float),stream>>>
            (M,N,K,alpha,A,B,beta,C,tasks);
        return cudaGetLastError();
    }
};
}

