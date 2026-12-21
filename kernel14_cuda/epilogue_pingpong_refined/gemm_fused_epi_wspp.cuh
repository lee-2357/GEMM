#pragma once

#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

// Fused Epilogue + WS Ping-Pong Kernel (Kernel-level Fusion of Methods 1 + 2 + 3):
// Based on epilogue_and_pingpong/gemm_epilogue_ws_pingpong.cuh.
// Integrates all 3 microarchitectural kernel fixes:
//   1. Method 1 (Smart Bypass): Bypass SMEM epilogue & named barriers when `S::N < 16` (Tile 8)
//      or `!vector_c` (unaligned N % 4 != 0); zero `epi_smem` allocation for Tile 8.
//   2. Method 2 (No Persistent Straggler): Decoupled `a_in`/`b_in` boundary checks + `#pragma unroll`
//      on boundary `producer_stage_b`.
//   3. Method 3 (512-Row L2 Swizzle): `GroupM = 8` on 64x128 large tiles (Tile 0 & Tile 7).

namespace gemm14_fused_epi_wspp {

struct Plan {
    int tile; // Tile 配置方案的id
    int parts; // 	Split-K 计划划分的份数
};

namespace detail {

struct Problem {
    int m, n, k;
    // a, b, c矩阵的指针
    const float* a;
    const float* b;
    float* c;
    // 指向 GPU Global Memory 中用于存放 Split-K 中间计算结果的临时空间。
    // 如果实际 parts = 1，则不需要 Workspace，直接将计算结果写入 C 矩阵。
    float* workspace;
    float alpha, beta;
};

__device__ __forceinline__ uint32_t smem_ptr_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t arrive_count) {
    const uint32_t addr = smem_ptr_u32(bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(arrive_count) : "memory");
}

__device__ __forceinline__ void fence_mbar_init() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    const uint32_t addr = smem_ptr_u32(bar);
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
    const uint32_t addr = smem_ptr_u32(bar);
    asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];\n" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t phase) {
    const uint32_t addr = smem_ptr_u32(bar);
    const uint32_t ticks = 0x989680;
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n\t"
        "@P1 bra DONE;\n\t"
        "bra LAB_WAIT;\n\t"
        "DONE:\n\t"
        "}\n"
        :: "r"(addr), "r"(phase), "r"(ticks) : "memory");
}

__device__ __forceinline__ void named_barrier_sync(uint32_t barrier_id, uint32_t num_threads) {
    asm volatile("bar.sync %0, %1;\n" :: "r"(barrier_id), "r"(num_threads) : "memory");
}

template<uint32_t RegCount>
__device__ __forceinline__ void wg_reg_dec() {
#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM90_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(RegCount));
#endif
}

template<uint32_t RegCount>
__device__ __forceinline__ void wg_reg_inc() {
#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM90_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(RegCount));
#endif
}

// Pipeline 中 Shared Memory Stage 的总数量
template<int Stages>
struct PipeState {
    int stage;// 当前正在操作的 Shared Memory Stage 编号
    uint32_t phase;// 当前 Barrier 的同步阶段标志，在 0 和 1 之间切换

    __device__ __forceinline__ void step() {
        ++stage;
        if (stage == Stages) {
            stage = 0;
            phase ^= 1u;
        }
    }
};

struct EpilogueOrderBarrier {
    uint64_t* bars;
    int group_id;
    uint32_t phase;

    __device__ __forceinline__ EpilogueOrderBarrier(uint64_t* bar_storage, int gid)
        : bars(bar_storage), group_id(gid), phase(gid == 0 ? 1u : 0u) {}

    __device__ __forceinline__ void wait() {
        mbar_wait(&bars[group_id], phase);
    }

    __device__ __forceinline__ void arrive() {
        mbar_arrive(&bars[group_id ^ 1]);
        phase ^= 1u;
    }
};

template<int BM, int BN, int WM, int WN, int BK, int StagesPerPipe_, int EpiG_, int CtasPerSm_, uint32_t ProdRegs_, uint32_t ConsRegs_, unsigned GroupM_>
// 
struct Shape {
    static constexpr int M = BM, N = BN, K = BK;
    static constexpr int warp_m = WM, warp_n = WN;
    static constexpr int warps_m = BM / WM, warps_n = BN / WN;
    static constexpr int wg_threads = 128;// warp-group-threads, 表示一个warp group里面thread的个数
    static constexpr int cta_threads = 384;
    static constexpr int stages = StagesPerPipe_;
    static constexpr int ctas_per_sm = CtasPerSm_;
    static constexpr uint32_t prod_regs = ProdRegs_;
    static constexpr uint32_t cons_regs = ConsRegs_;
    static constexpr unsigned group_m = GroupM_;

    static constexpr int lanes_m = WM > WN ? 8 : 4;
    static constexpr int lanes_n = 32 / lanes_m;
    static constexpr int rows_per_lane = WM / lanes_m;
    static constexpr int cols_per_lane = WN / lanes_n;
    static constexpr int subtile_m = rows_per_lane < 4 ? rows_per_lane : 4;
    static constexpr int subtile_n = cols_per_lane < 4 ? cols_per_lane : 4;
    static constexpr int stride_a = BM + 4;
    static constexpr int stage_a_floats = BK * stride_a;
    static constexpr int stage_b_floats = BK * BN;
    static constexpr int stage_floats = stage_a_floats + stage_b_floats;
    static constexpr int pipe_floats = stages * stage_floats;

    static constexpr bool use_smem_epi = (BN >= 16);
    static constexpr int epi_pad = (BN % 32 == 0) ? 16 : ((BN % 32 == 16) ? 0 : 8);
    static constexpr int epi_stride = BN + epi_pad;
    static constexpr int epi_base_rows = warps_m * lanes_m;// 一个CTA里面lanes的数目
    static constexpr int epi_rows_per_iter_g = EpiG_;
    static constexpr int epi_slice_rows = epi_rows_per_iter_g * epi_base_rows;
    static constexpr int epi_smem_floats = use_smem_epi ? (epi_slice_rows * epi_stride) : 0;

    static_assert(warps_m * warps_n == 4);
    static_assert(BM % WM == 0 && BN % WN == 0);
    static_assert(WM % lanes_m == 0 && WN % lanes_n == 0 && lanes_m <= 8);
    static_assert(rows_per_lane % subtile_m == 0 && cols_per_lane % subtile_n == 0);
    static_assert(rows_per_lane % epi_rows_per_iter_g == 0);
};

// GroupM = 8 for 64x128 large tiles (Tile 0 & Tile 7); use_smem_epi = false for Tile 8 (BN=8)
// template<int BM, int BN, int WM, int WN, int BK, int StagesPerPipe_, int EpiG_, int CtasPerSm_, uint32_t ProdRegs_, uint32_t ConsRegs_, unsigned GroupM_>
#define GEMM14_FEWSPP_SHAPES(X) \
    X(0,   64, 128, 32, 64, 16, 3, 4, 1, 72, 168, 8) \
    X(1,  128,  64, 64, 32, 16, 3, 2, 1, 72, 168, 4) \
    X(2,   64, 128, 32, 64, 16, 3, 4, 1, 72, 168, 4) \
    X(3,   64,  64, 32, 32, 16, 3, 4, 1, 72, 168, 4) \
    X(4,   32,  64, 16, 32, 16, 2, 4, 2, 64,  88, 4) \
    X(5,   64,  32, 32, 16, 16, 2, 4, 2, 64,  88, 4) \
    X(6,   32,  32, 16, 16, 16, 2, 4, 2, 64,  88, 4) \
    X(7,   64, 128, 32, 64, 16, 3, 4, 1, 72, 168, 8) \
    X(8,   32,   8,  8,  8, 32, 2, 2, 2, 64,  88, 4) \
    X(9,   32,  16,  8, 16, 32, 2, 2, 2, 64,  88, 4) \
    X(10,  64,  16, 16, 16, 32, 2, 4, 2, 64,  88, 4)

inline unsigned blocks(size_t count, unsigned width) {
    return static_cast<unsigned>((count + width - 1) / width);
}

inline int cached_sm_count() {
    static int count = []() {
        int dev = 0, sms = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        return sms > 0 ? sms : 26;
    }();
    return count;
}

template<int Bytes>
__device__ __forceinline__ void copy_async(float* dst, const float* src, bool valid) {
    __pipeline_memcpy_async(dst, src, Bytes, valid ? 0 : Bytes);
}

template<class S>
__device__ __forceinline__ void producer_stage_a_fast4(
    const Problem& p, float* tile, size_t origin, size_t k0, int tid) {
    constexpr int elements = S::M * S::K;
    constexpr int batch = S::wg_threads * 4;
    constexpr int iters = (elements + batch - 1) / batch;
    float4 vals[iters];
    #pragma unroll
    for (int it = 0; it < iters; ++it) {
        const int i = it * batch + tid * 4;
        if (elements % batch == 0 || i < elements) {
            const int r = i / S::K, c = i % S::K;
            vals[it] = *reinterpret_cast<const float4*>(p.a + (origin + r) * p.k + k0 + c);
        }
    }
    #pragma unroll
    for (int it = 0; it < iters; ++it) {
        const int i = it * batch + tid * 4;
        if (elements % batch == 0 || i < elements) {
            const int r = i / S::K, c = i % S::K;
            tile[(c + 0) * S::stride_a + r] = vals[it].x;
            tile[(c + 1) * S::stride_a + r] = vals[it].y;
            tile[(c + 2) * S::stride_a + r] = vals[it].z;
            tile[(c + 3) * S::stride_a + r] = vals[it].w;
        }
    }
}

template<class S>
__device__ __forceinline__ void producer_stage_b_fast4(
    const Problem& p, float* tile, size_t origin, size_t k0, int tid) {
    constexpr int elements = S::K * S::N;
    constexpr int batch = S::wg_threads * 4;
    #pragma unroll
    for (int base = 0; base < elements; base += batch) {
        const int i = base + tid * 4;
        if (elements % batch != 0 && i >= elements) continue;
        const int r = i / S::N, c = i % S::N;
        __pipeline_memcpy_async(tile + i, p.b + (k0 + r) * p.n + origin + c, 16);
    }
}

template<class S>
__device__ __forceinline__ void producer_stage_b_fast1(
    const Problem& p, float* tile, size_t origin, size_t k0, int tid) {
    constexpr int elements = S::K * S::N;
    constexpr int batch = S::wg_threads;
    #pragma unroll
    for (int base = 0; base < elements; base += batch) {
        const int i = base + tid;
        if (elements % batch != 0 && i >= elements) continue;
        const int r = i / S::N, c = i % S::N;
        __pipeline_memcpy_async(tile + i, p.b + (k0 + r) * p.n + origin + c, 4);
    }
}

template<class S, int Width>
__device__ __forceinline__ void producer_stage_a(
    const Problem& p, float* tile, size_t origin, size_t k0, size_t end, bool interior, int tid) {
    constexpr int elements = S::M * S::K;
    constexpr int batch = S::wg_threads * Width;
    if constexpr (Width == 4) {
        constexpr int iters = (elements + batch - 1) / batch;
        float4 vals[iters];
        #pragma unroll
        for (int it = 0; it < iters; ++it) {
            const int i = it * batch + tid * 4;
            if (elements % batch == 0 || i < elements) {
                const int r = i / S::K, c = i % S::K;
                const bool valid = interior || (origin + r < size_t(p.m) && k0 + c < end);
                vals[it] = valid ? *reinterpret_cast<const float4*>(p.a + (origin + r) * p.k + k0 + c) : float4{0, 0, 0, 0};
            }
        }
        #pragma unroll
        for (int it = 0; it < iters; ++it) {
            const int i = it * batch + tid * 4;
            if (elements % batch == 0 || i < elements) {
                const int r = i / S::K, c = i % S::K;
                tile[(c + 0) * S::stride_a + r] = vals[it].x;
                tile[(c + 1) * S::stride_a + r] = vals[it].y;
                tile[(c + 2) * S::stride_a + r] = vals[it].z;
                tile[(c + 3) * S::stride_a + r] = vals[it].w;
            }
        }
    } else {
        #pragma unroll 1
        for (int base = 0; base < elements; base += batch) {
            const int i = base + tid;
            if (elements % batch != 0 && i >= elements) continue;
            const int r = i / S::K, c = i % S::K;
            const bool valid = interior || (origin + r < size_t(p.m) && k0 + c < end);
            tile[c * S::stride_a + r] = valid ? p.a[(origin + r) * p.k + k0 + c] : 0.0f;
        }
    }
}

template<class S, int Width>
__device__ __forceinline__ void producer_stage_b(
    const Problem& p, float* tile, size_t origin, size_t k0, size_t end, bool interior, int tid) {
    constexpr int elements = S::K * S::N;
    constexpr int batch = S::wg_threads * Width;
    #pragma unroll
    for (int base = 0; base < elements; base += batch) {
        const int i = base + tid * Width;
        if (elements % batch != 0 && i >= elements) continue;
        const int r = i / S::N, c = i % S::N;
        const bool valid = interior || (k0 + r < end && origin + c < size_t(p.n));
        const float* src = valid ? p.b + (k0 + r) * p.n + origin + c : p.b;
        copy_async<Width * sizeof(float)>(tile + i, src, valid);
    }
}

template<int Width>
__device__ __forceinline__ void load_shared_vec(const float* ptr, float* fragment) {
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    if constexpr (Width == 4) {
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
                     : "=f"(fragment[0]), "=f"(fragment[1]), "=f"(fragment[2]), "=f"(fragment[3])
                     : "r"(address));
    } else if constexpr (Width == 2) {
        asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];"
                     : "=f"(fragment[0]), "=f"(fragment[1]) : "r"(address));
    } else {
        static_assert(Width == 1);
        fragment[0] = *ptr;
    }
}

template<int Width>
__device__ __forceinline__ void store_shared_epi(float* ptr, const float* vals) {
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    if constexpr (Width == 4) {
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
                     :: "r"(address), "f"(vals[0]), "f"(vals[1]), "f"(vals[2]), "f"(vals[3])
                     : "memory");
    } else if constexpr (Width == 2) {
        asm volatile("st.shared.v2.b32 [%0], {%1, %2};"
                     :: "r"(address), "f"(vals[0]), "f"(vals[1])
                     : "memory");
    } else {
        static_assert(Width == 1);
        *ptr = vals[0];
    }
}

__device__ __forceinline__ void store(float* c, float sum, float alpha, float beta) {
    *c = beta == 0.0f ? alpha * sum : fmaf(alpha, sum, beta * *c);
}

// 保存当前计算任务的完整描述信息
struct WorkDesc {
    unsigned row_u;
    unsigned col_u;
    unsigned begin_u;
    unsigned end_u;
    unsigned k_steps;// 当前任务总共需要搬运多少组 A、B Tile，k_steps=CEIL_DIV((end_u-begin_u),S::K);
    unsigned split_id;
    bool full_tile;
};

// 确定当前任务在M,N,K方向的计算范围，以及其他一些辅助信息
template<class S, bool Split>
__device__ __forceinline__ WorkDesc decode_work(
    const Problem& p, size_t work_id, unsigned tiles_m, unsigned tiles_n, unsigned parts, unsigned k_tiles) {
    const size_t tiles_mn = size_t(tiles_m) * tiles_n;
    const unsigned split_id = Split ? static_cast<unsigned>(work_id / tiles_mn) : 0u;
    const unsigned tile_id = Split ? static_cast<unsigned>(work_id % tiles_mn) : static_cast<unsigned>(work_id);

    constexpr unsigned GroupM = S::group_m;
    const unsigned group = tile_id / (GroupM * tiles_n);
    const unsigned first_m = group * GroupM;
    const unsigned remaining_m = tiles_m - first_m;
    const unsigned height = remaining_m < GroupM ? remaining_m : GroupM;
    const unsigned in_group = tile_id - group * (GroupM * tiles_n);
    const unsigned row_u = (first_m + in_group % height) * S::M;
    const unsigned col_u = (in_group / height) * S::N;

    const unsigned begin_u = Split ? static_cast<unsigned>((size_t(k_tiles) * split_id / parts) * S::K) : 0u;
    const size_t boundary = Split ? (size_t(k_tiles) * (split_id + 1) / parts) * S::K : size_t(p.k);
    const unsigned end_u = static_cast<unsigned>(boundary < size_t(p.k) ? boundary : size_t(p.k));
    const unsigned k_steps = end_u > begin_u ? (end_u - begin_u + S::K - 1) / S::K : 0u;
    const bool full_tile = (row_u + S::M <= unsigned(p.m)) && (col_u + S::N <= unsigned(p.n));
    return {row_u, col_u, begin_u, end_u, k_steps, split_id, full_tile};
}

template<class S>
__device__ __forceinline__ void consumer_mainloop(
    const float* pipe_base,
    uint64_t* full_bars,
    uint64_t* empty_bars,
    PipeState<S::stages>& cons_state,
    unsigned k_steps,
    int r0, int c0,
    float (&accum)[S::rows_per_lane][S::cols_per_lane]) {
    constexpr int RM = S::rows_per_lane; // 每个lane的m规模
    constexpr int RN = S::cols_per_lane; // 每个lane的n规模
    auto row_offset = [](int i) {
        return (i / S::subtile_m) * S::lanes_m * S::subtile_m + i % S::subtile_m;
    };
    auto col_offset = [](int j) {
        return (j / S::subtile_n) * S::lanes_n * S::subtile_n + j % S::subtile_n;
    };

    for (unsigned step = 0; step < k_steps; ++step) {
        const int slot = cons_state.stage;
        mbar_wait(&full_bars[slot], cons_state.phase);

        const float* as_slot = pipe_base + size_t(slot) * S::stage_floats;
        const float* bs_slot = as_slot + S::stage_a_floats;

        float a_fragments[2][RM], b_fragments[2][RN];
        auto load_fragment = [&](int k, float* av, float* bv) {
            #pragma unroll
            for (int i = 0; i < RM; i += S::subtile_m) {
                load_shared_vec<S::subtile_m>(as_slot + k * S::stride_a + r0 + row_offset(i), av + i);
            }
            #pragma unroll
            for (int j = 0; j < RN; j += S::subtile_n) {
                load_shared_vec<S::subtile_n>(bs_slot + k * S::N + c0 + col_offset(j), bv + j);
            }
        };

        load_fragment(0, a_fragments[0], b_fragments[0]);
        #pragma unroll
        for (int k = 0; k < S::K; ++k) {
            const int current = k & 1;// 确定当前用于计算的寄存器缓冲区
            if (k + 1 < S::K)
                load_fragment(k + 1, a_fragments[current ^ 1], b_fragments[current ^ 1]);// current ^ 1：确定用于预加载下一轮数据的缓冲区
            const float* av = a_fragments[current];
            const float* bv = b_fragments[current];
            #pragma unroll
            for (int i = 0; i < RM; ++i) {
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    accum[i][j] = fmaf(av[i], bv[j], accum[i][j]);
            }
        }

        mbar_arrive(&empty_bars[slot]);
        cons_state.step();
    }
}

template<class S, int Iter, int MaxIter>
__device__ __forceinline__ void store_accum_slice_dispatch(
    int iter, float* epi_smem, int warp_m, int lane_m, int c0,
    const float (&accum)[S::rows_per_lane][S::cols_per_lane]) {
    if (iter == Iter) {
        constexpr int G = S::epi_rows_per_iter_g;
        constexpr int RN = S::cols_per_lane;
        constexpr int stride = S::epi_stride;
        constexpr int i_base = Iter * G;
        auto col_offset = [](int j) {
            return (j / S::subtile_n) * S::lanes_n * S::subtile_n + j % S::subtile_n;
        };
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const int smem_row = (g * S::warps_m + warp_m) * S::lanes_m + lane_m;
            float* smem_row_ptr = epi_smem + smem_row * stride;
            #pragma unroll
            for (int j = 0; j < RN; j += S::subtile_n) {
                const int smem_col = c0 + col_offset(j);
                store_shared_epi<S::subtile_n>(smem_row_ptr + smem_col, &accum[i_base + g][j]);
            }
        }
        return;
    }
    if constexpr (Iter + 1 < MaxIter) {
        store_accum_slice_dispatch<S, Iter + 1, MaxIter>(iter, epi_smem, warp_m, lane_m, c0, accum);
    }
}

template<class S, bool Split, bool SourceNeeded>
__device__ __forceinline__ void run_wg_epilogue_vec4(
    const Problem& p, float* epi_smem, float* out,
    size_t row, size_t col, bool full_tile,
    int wg_tid, int c0,
    const float (&accum)[S::rows_per_lane][S::cols_per_lane]) {
    constexpr int RM = S::rows_per_lane;
    constexpr int G = S::epi_rows_per_iter_g;
    constexpr int kIterations = RM / G;
    constexpr int slice_rows = S::epi_slice_rows;
    constexpr int stride = S::epi_stride;
    constexpr int vecs_per_row = S::N / 4;
    constexpr uint32_t EPI_BAR_ID = 1u;

    const int warp = wg_tid / 32;
    const int lane = wg_tid % 32;
    constexpr int interleave = 2;
    constexpr int lane_stride = S::lanes_n * interleave;
    const int warp_m = warp / S::warps_n;
    const int lane_m = (lane / lane_stride) * interleave + lane % interleave;

    auto row_offset = [](int i) {
        return (i / S::subtile_m) * S::lanes_m * S::subtile_m + i % S::subtile_m;
    };

    #pragma unroll 1
    for (int iter = 0; iter < kIterations; ++iter) {
        const int i_base = iter * G;
        if (iter > 0) {
            named_barrier_sync(EPI_BAR_ID, S::wg_threads);
        }

        store_accum_slice_dispatch<S, 0, kIterations>(iter, epi_smem, warp_m, lane_m, c0, accum);

        named_barrier_sync(EPI_BAR_ID, S::wg_threads);

        constexpr int total_vecs = slice_rows * vecs_per_row;
        #pragma unroll
        for (int idx = wg_tid; idx < total_vecs; idx += S::wg_threads) {
            const int smem_row = idx / vecs_per_row;
            const int v_col = idx % vecs_per_row;
            const int g = smem_row / S::epi_base_rows;
            const int rem = smem_row % S::epi_base_rows;
            const int wm = rem / S::lanes_m;
            const int lm = rem % S::lanes_m;
            const int i = i_base + g;
            const size_t global_r = row + wm * S::warp_m + lm * S::subtile_m + row_offset(i);
            const size_t global_c = col + v_col * 4;

            if (full_tile || (global_r < size_t(p.m) && global_c < size_t(p.n))) {
                float4 acc = *reinterpret_cast<const float4*>(epi_smem + smem_row * stride + v_col * 4);
                float4* dst = reinterpret_cast<float4*>(out + global_r * p.n + global_c);
                if constexpr (Split) {
                    *dst = acc;
                } else if constexpr (!SourceNeeded) {
                    float4 res{p.alpha * acc.x, p.alpha * acc.y, p.alpha * acc.z, p.alpha * acc.w};
                    *dst = res;
                } else {
                    float4 src = *dst;
                    float4 res{
                        fmaf(p.alpha, acc.x, p.beta * src.x),
                        fmaf(p.alpha, acc.y, p.beta * src.y),
                        fmaf(p.alpha, acc.z, p.beta * src.z),
                        fmaf(p.alpha, acc.w, p.beta * src.w)
                    };
                    *dst = res;
                }
            }
        }
    }
}

template<class S, bool Split, bool SourceNeeded, bool UseEpi>
__global__ __launch_bounds__(S::cta_threads, S::ctas_per_sm) void epilogue_ws_pingpong_kernel(
    Problem p, unsigned tiles_m, unsigned tiles_n, unsigned parts,
    bool vector_a, bool vector_b) {
    extern __shared__ __align__(128) unsigned char smem_raw[];// __align__(128)表示按照128bytes对齐的动态共享内存数组

    float* pipe0_base = reinterpret_cast<float*>(smem_raw);
    float* pipe1_base = pipe0_base + S::pipe_floats;
    const size_t epi_offset = ((size_t(2) * S::pipe_floats * sizeof(float) + 127) & ~size_t(127));// 128bytes向上对齐的措施
    float* epi_smem = reinterpret_cast<float*>(smem_raw + epi_offset);
    constexpr size_t epi_bytes = UseEpi ? (size_t(S::epi_smem_floats) * sizeof(float)) : 0;
    const size_t bar_offset = UseEpi
        ? ((epi_offset + epi_bytes + 15) & ~size_t(15))
        : ((size_t(2) * S::pipe_floats * sizeof(float) + 15) & ~size_t(15));
    // 为什么barrier 要用uint64_t？
    uint64_t* full0 = reinterpret_cast<uint64_t*>(smem_raw + bar_offset);
    uint64_t* empty0 = full0 + S::stages;
    uint64_t* full1 = empty0 + S::stages;
    uint64_t* empty1 = full1 + S::stages;
    uint64_t* epi_order_bars = empty1 + S::stages;

    if (threadIdx.x == 0) {
        #pragma unroll
        for (int s = 0; s < S::stages; ++s) {
            mbar_init(&full0[s], S::wg_threads);
            mbar_init(&empty0[s], S::wg_threads);
            mbar_init(&full1[s], S::wg_threads);
            mbar_init(&empty1[s], S::wg_threads);
        }
        mbar_init(&epi_order_bars[0], S::wg_threads);
        mbar_init(&epi_order_bars[1], S::wg_threads);
        fence_mbar_init();
    }
    __syncthreads();

    // total_work 就是整体的“任务数量”，一个任务表示一个CTA需要执行一次
    const size_t total_work = size_t(tiles_m) * tiles_n * parts;
    const unsigned k_tiles = (unsigned(p.k) + S::K - 1) / S::K;
    const bool paired = total_work >= size_t(2) * gridDim.x;

    auto get_work_id = [&](unsigned local_idx) -> size_t {
        if (paired) return (size_t(local_idx >> 1) * gridDim.x + blockIdx.x) * 2 + (local_idx & 1u);// 这一行没看懂？
        return size_t(local_idx) * gridDim.x + blockIdx.x;
    };

    const int wg_id = threadIdx.x / S::wg_threads;
    const int wg_tid = threadIdx.x % S::wg_threads;

    if (wg_id == 0) {
        wg_reg_dec<S::prod_regs>();

        PipeState<S::stages> pstate0{0, 1u};
        PipeState<S::stages> pstate1{0, 1u};

        #pragma unroll 1
        for (unsigned pair_iter = 0; ; ++pair_iter) {
            const size_t wid0 = get_work_id(2u * pair_iter);
            if (wid0 >= total_work) break;
            const WorkDesc w0 = decode_work<S, Split>(p, wid0, tiles_m, tiles_n, parts, k_tiles);

            const size_t wid1 = get_work_id(2u * pair_iter + 1u);
            const bool has1 = (wid1 < total_work);
            const WorkDesc w1 = has1 ? decode_work<S, Split>(p, wid1, tiles_m, tiles_n, parts, k_tiles) : WorkDesc{};

            // lead 表示 Producer 优先向 Pipeline 0 推送的 K Tile 数量
            const unsigned lead = has1 ? (w0.k_steps < unsigned(S::stages) ? w0.k_steps : unsigned(S::stages)) : w0.k_steps;
            // total_pushes 表示 Producer 完成当前这一组 Work 需要执行的数据推送总次数。
            const unsigned total_pushes = w0.k_steps + (has1 ? w1.k_steps : 0u);
            unsigned s0 = 0u, s1 = 0u;// 表示这两个 Work Tile 当前已经分配了多少次数据搬运任务，K 方向的任务进度计数器

            #pragma unroll 1
            for (unsigned step = 0; step < total_pushes; ++step) {
                // 决定为哪个 Consumer 供数
                bool pick0;
                if (!has1 || s1 >= w1.k_steps) pick0 = true;
                else if (s0 >= w0.k_steps) pick0 = false;
                else if (s0 < lead) pick0 = true;
                else pick0 = ((s0 - lead) <= s1);

                float* pipe_base = pick0 ? pipe0_base : pipe1_base;
                uint64_t* full_b = pick0 ? full0 : full1;
                uint64_t* empty_b = pick0 ? empty0 : empty1;
                PipeState<S::stages>& st = pick0 ? pstate0 : pstate1;
                const WorkDesc& w = pick0 ? w0 : w1;
                const unsigned ks = pick0 ? s0++ : s1++;
                const unsigned k0 = w.begin_u + ks * S::K;

                // 等待 Stage 空闲并计算写入地址
                const int slot = st.stage; // 就是获取当前选中的 Pipeline 即将写入的 Stage 编号。
                mbar_wait(&empty_b[slot], st.phase);
                float* as_slot = pipe_base + size_t(slot) * S::stage_floats;
                float* bs_slot = as_slot + S::stage_a_floats;

                const bool k_in = (k0 + S::K <= w.end_u);// 当前 K Tile 是否完整
                const bool b_in = k_in && (w.col_u + S::N <= unsigned(p.n));// A Tile 是否完全位于有效范围内
                const bool a_in = k_in && (w.row_u + S::M <= unsigned(p.m));// B Tile 是否完全位于有效范围内

                if (a_in && b_in) {
                    if (vector_b)
                        producer_stage_b_fast4<S>(p, bs_slot, w.col_u, k0, wg_tid);
                    else
                        producer_stage_b_fast1<S>(p, bs_slot, w.col_u, k0, wg_tid);
                    cp_async_mbar_arrive(&full_b[slot]);
                    if (vector_a)
                        producer_stage_a_fast4<S>(p, as_slot, w.row_u, k0, wg_tid);
                    else
                        producer_stage_a<S, 1>(p, as_slot, w.row_u, k0, w.end_u, true, wg_tid);
                    mbar_arrive(&full_b[slot]);
                } else {
                    if (b_in) {
                        if (vector_b)
                            producer_stage_b_fast4<S>(p, bs_slot, w.col_u, k0, wg_tid);
                        else
                            producer_stage_b_fast1<S>(p, bs_slot, w.col_u, k0, wg_tid);
                    } else {
                        if (vector_b)
                            producer_stage_b<S, 4>(p, bs_slot, w.col_u, k0, w.end_u, false, wg_tid);
                        else
                            producer_stage_b<S, 1>(p, bs_slot, w.col_u, k0, w.end_u, false, wg_tid);
                    }
                    cp_async_mbar_arrive(&full_b[slot]);

                    if (a_in) {
                        if (vector_a)
                            producer_stage_a_fast4<S>(p, as_slot, w.row_u, k0, wg_tid);
                        else
                            producer_stage_a<S, 1>(p, as_slot, w.row_u, k0, w.end_u, true, wg_tid);
                    } else {
                        if (vector_a)
                            producer_stage_a<S, 4>(p, as_slot, w.row_u, k0, w.end_u, false, wg_tid);
                        else
                            producer_stage_a<S, 1>(p, as_slot, w.row_u, k0, w.end_u, false, wg_tid);
                    }
                    mbar_arrive(&full_b[slot]);
                }
                st.step();
            }
        }
    } else {
        wg_reg_inc<S::cons_regs>();

        const int consumer_id = wg_id - 1;
        EpilogueOrderBarrier epi_order(epi_order_bars, consumer_id);
        float* my_pipe = consumer_id == 0 ? pipe0_base : pipe1_base;
        uint64_t* my_full = consumer_id == 0 ? full0 : full1;
        uint64_t* my_empty = consumer_id == 0 ? empty0 : empty1;
        PipeState<S::stages> cons_state{0, 0u};

        const int warp = wg_tid / 32;
        const int lane = wg_tid % 32;
        constexpr int interleave = 2;
        constexpr int lane_stride = S::lanes_n * interleave;
        const int lane_m = (lane / lane_stride) * interleave + lane % interleave;
        const int lane_n = (lane % lane_stride) / interleave;
        constexpr int RM = S::rows_per_lane, RN = S::cols_per_lane;
        const int r0 = (warp / S::warps_n) * S::warp_m + lane_m * S::subtile_m;
        const int c0 = (warp % S::warps_n) * S::warp_n + lane_n * S::subtile_n;
        auto row_offset = [](int i) {
            return (i / S::subtile_m) * S::lanes_m * S::subtile_m + i % S::subtile_m;
        };
        auto col_offset = [](int j) {
            return (j / S::subtile_n) * S::lanes_n * S::subtile_n + j % S::subtile_n;
        };

        for (unsigned local_idx = static_cast<unsigned>(consumer_id); ; local_idx += 2u) {
            const size_t work_id = get_work_id(local_idx);
            if (work_id >= total_work) break;

            unsigned k_steps;
            if constexpr (Split) {
                const size_t tiles_mn = size_t(tiles_m) * tiles_n;
                const unsigned split_id = static_cast<unsigned>(work_id / tiles_mn);
                const unsigned begin_u = static_cast<unsigned>((size_t(k_tiles) * split_id / parts) * S::K);
                const size_t boundary = (size_t(k_tiles) * (split_id + 1) / parts) * S::K;
                const unsigned end_u = static_cast<unsigned>(boundary < size_t(p.k) ? boundary : size_t(p.k));
                k_steps = end_u > begin_u ? (end_u - begin_u + S::K - 1) / S::K : 0u;
            } else {
                k_steps = k_tiles;
            }

            float accum[RM][RN] = {};
            consumer_mainloop<S>(my_pipe, my_full, my_empty, cons_state, k_steps, r0, c0, accum);

            epi_order.wait();

            const WorkDesc w = decode_work<S, Split>(p, work_id, tiles_m, tiles_n, parts, k_tiles);
            float* out = p.c;
            if constexpr (Split)
                out = p.workspace + size_t(w.split_id) * p.m * p.n;

            if constexpr (UseEpi) {
                run_wg_epilogue_vec4<S, Split, SourceNeeded>(
                    p, epi_smem, out, w.row_u, w.col_u, w.full_tile, wg_tid, c0, accum);
            } else {
                #pragma unroll
                for (int i = 0; i < RM; ++i) {
                    const size_t r = size_t(w.row_u) + r0 + row_offset(i);
                    #pragma unroll
                    for (int j = 0; j < RN; ++j) {
                        const size_t c = size_t(w.col_u) + c0 + col_offset(j);
                        if (w.full_tile || (r < size_t(p.m) && c < size_t(p.n))) {
                            float* dst = out + r * p.n + c;
                            if constexpr (Split) *dst = accum[i][j];
                            else store(dst, accum[i][j], p.alpha, p.beta);
                        }
                    }
                }
            }

            epi_order.arrive();
        }
    }
}

static __global__ void direct(Problem p, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (p.k == 0 || p.alpha == 0.0f) {
        if (p.beta == 0.0f) p.c[i] = 0.0f;
        else if (p.beta != 1.0f) p.c[i] *= p.beta;
        return;
    }
    size_t r = i / p.n, c = i % p.n;
    float sum = 0.0f;
    for (int k = 0; k < p.k; ++k)
        sum = fmaf(p.a[r * p.k + k], p.b[size_t(k) * p.n + c], sum);
    store(p.c + i, sum, p.alpha, p.beta);
}

template<int Groups>
__global__ void reduce(Problem p, size_t count, int parts) {
    constexpr int columns = Groups == 1 ? 256 : 32;
    __shared__ float sums[Groups][columns];
    size_t i = size_t(blockIdx.x) * columns + threadIdx.x;
    float sum = 0.0f;
    if (i < count) {
        for (int part = threadIdx.y; part < parts; part += Groups)
            sum += p.workspace[size_t(part) * count + i];
    }
    if constexpr (Groups > 1) {
        sums[threadIdx.y][threadIdx.x] = sum;
        __syncthreads();
        if (threadIdx.y != 0) return;
        #pragma unroll
        for (int g = 1; g < Groups; ++g) sum += sums[g][threadIdx.x];
    }
    if (i < count) store(p.c + i, sum, p.alpha, p.beta);
}

template<int Groups>
__global__ void reduce_vec4(Problem p, size_t vec_count, int parts) {
    constexpr int columns = Groups == 1 ? 256 : 32;
    __shared__ float4 sums[Groups][columns];
    size_t vi = size_t(blockIdx.x) * columns + threadIdx.x;
    float4 sum{0.0f, 0.0f, 0.0f, 0.0f};
    if (vi < vec_count) {
        const float4* ws = reinterpret_cast<const float4*>(p.workspace);
        for (int part = threadIdx.y; part < parts; part += Groups) {
            float4 v = ws[size_t(part) * vec_count + vi];
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
    }
    if constexpr (Groups > 1) {
        sums[threadIdx.y][threadIdx.x] = sum;
        __syncthreads();
        if (threadIdx.y != 0) return;
        #pragma unroll
        for (int g = 1; g < Groups; ++g) {
            float4 v = sums[g][threadIdx.x];
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
    }
    if (vi < vec_count) {
        float4* dst = reinterpret_cast<float4*>(p.c) + vi;
        if (p.beta == 0.0f) {
            float4 res{p.alpha * sum.x, p.alpha * sum.y, p.alpha * sum.z, p.alpha * sum.w};
            *dst = res;
        } else {
            float4 src = *dst;
            float4 res{
                fmaf(p.alpha, sum.x, p.beta * src.x),
                fmaf(p.alpha, sum.y, p.beta * src.y),
                fmaf(p.alpha, sum.z, p.beta * src.z),
                fmaf(p.alpha, sum.w, p.beta * src.w)
            };
            *dst = res;
        }
    }
}

template<class S, bool Split, bool SourceNeeded, bool UseEpi>// SourceNeeded表示的是是否需要读取原始的C
cudaError_t launch_kernel(const Problem& p, unsigned grid_x, unsigned mt, unsigned nt, unsigned parts,
                          bool vector_a, bool vector_b, cudaStream_t stream) {
    constexpr size_t epi_offset = ((size_t(2) * S::pipe_floats * sizeof(float) + 127) & ~size_t(127));// Epilogue SEME区域的起始偏移量，按 128 字节对齐
    constexpr size_t epi_bytes = UseEpi ? (size_t(S::epi_smem_floats) * sizeof(float)) : 0;// Epilogue 区域占用的SEME大小
    constexpr size_t bar_offset = UseEpi// Barrier（同步屏障）区域的起始偏移量，按 16 字节对齐（也是在SEME中）
        ? ((epi_offset + epi_bytes + 15) & ~size_t(15))
        : ((size_t(2) * S::pipe_floats * sizeof(float) + 15) & ~size_t(15));
    // (4 * S::stages + 2) * sizeof(uint64_t)是barrier空间，每个pipeline的每个stage都需要一个full barrier 和 一个empty barrier，我的代码设计有两个pipeline，并且最后独立于pipeline之外还有Epilogue Order需要两个barrier
    constexpr int shared_bytes = static_cast<int>(bar_offset + (4 * S::stages + 2) * sizeof(uint64_t));// 表示每个 CTA需要分配的动态SEME总大小，单位bytes

    // CUDA Kernel 使用超过 48 KB 的每 Block 共享内存时，需要显式申请更大的动态共享内存上限。 
    if constexpr (shared_bytes > 48 * 1024) {
        cudaError_t status = cudaFuncSetAttribute(// cudaFuncSetAttribute：设置指定 Kernel 的属性。
            epilogue_ws_pingpong_kernel<S, Split, SourceNeeded, UseEpi>,
            // cudaFuncAttributeMaxDynamicSharedMemorySize：指定要设置的属性为动态共享内存大小上限。
            // shared_bytes：需要设置的上限大小。
            cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
        if (status != cudaSuccess) return status;
    }
    epilogue_ws_pingpong_kernel<S, Split, SourceNeeded, UseEpi><<<grid_x, S::cta_threads, shared_bytes, stream>>>(
        p, mt, nt, parts, vector_a, vector_b);
    return cudaGetLastError();
}

template<class S>
cudaError_t launch_tiled(const Problem& p, int parts, cudaStream_t stream) {
    // blocks(int count, int width);在这里就是向上取整函数
    const unsigned mt = blocks(p.m, S::M), nt = blocks(p.n, S::N);// 所以mt和nt分别是m方向的CTA数量和n方向的CTA数量；
    const size_t count = size_t(p.m) * p.n;
    const bool vector_a = (p.k & 3) == 0 && (reinterpret_cast<std::uintptr_t>(p.a) & 15) == 0;
    const bool vector_b = (p.n & 3) == 0 && (reinterpret_cast<std::uintptr_t>(p.b) & 15) == 0;
    const float* out_base = parts == 1 ? p.c : p.workspace;
    const bool vector_c = (p.n & 3) == 0 && (reinterpret_cast<std::uintptr_t>(out_base) & 15) == 0;
    const bool use_epi = S::use_smem_epi && vector_c;
    const size_t total_work = size_t(mt) * nt * parts; // 总的Tile数量，一个CTA可能需要执行多个tile，因为Persistent CTA
    const unsigned max_ctas = static_cast<unsigned>(cached_sm_count() * S::ctas_per_sm);
    const unsigned grid_x = static_cast<unsigned>(std::min<size_t>(total_work, max_ctas));// 实际启动的CTA数量

    if (parts == 1) {
        if (p.beta == 0.0f) {
            if constexpr (S::use_smem_epi) {
                if (use_epi) return launch_kernel<S, false, false, true>(p, grid_x, mt, nt, 1u, vector_a, vector_b, stream);
            }
            return launch_kernel<S, false, false, false>(p, grid_x, mt, nt, 1u, vector_a, vector_b, stream);
        } else {
            if constexpr (S::use_smem_epi) {
                if (use_epi) return launch_kernel<S, false, true, true>(p, grid_x, mt, nt, 1u, vector_a, vector_b, stream);
            }
            return launch_kernel<S, false, true, false>(p, grid_x, mt, nt, 1u, vector_a, vector_b, stream);
        }
    }
    // parts != 1的情况，也就是Split == ture;
    cudaError_t status;
    if constexpr (S::use_smem_epi) {
        if (use_epi) status = launch_kernel<S, true, false, true>(p, grid_x, mt, nt, static_cast<unsigned>(parts), vector_a, vector_b, stream);
        else status = launch_kernel<S, true, false, false>(p, grid_x, mt, nt, static_cast<unsigned>(parts), vector_a, vector_b, stream);
    } else {
        status = launch_kernel<S, true, false, false>(p, grid_x, mt, nt, static_cast<unsigned>(parts), vector_a, vector_b, stream);
    }
    if (status != cudaSuccess) return status;

    const bool enough_blocks = (parts >= 32) ? (count >= 4ULL * 32 * 26) : (count >= 4ULL * 256 * 26);// count表示C总的entries的个数
    const bool reduce_v4 = enough_blocks && (count & 3) == 0 &&
        (reinterpret_cast<std::uintptr_t>(p.c) & 15) == 0 &&
        (reinterpret_cast<std::uintptr_t>(p.workspace) & 15) == 0;
    if (reduce_v4) {
        const size_t vec_count = count / 4;
        if (parts >= 32)
            reduce_vec4<8><<<blocks(vec_count, 32), dim3(32, 8), 0, stream>>>(p, vec_count, parts);
        else
            reduce_vec4<1><<<blocks(vec_count, 256), 256, 0, stream>>>(p, vec_count, parts);
    } else {
        if (parts >= 32)
            reduce<8><<<blocks(count, 32), dim3(32, 8), 0, stream>>>(p, count, parts);
        else
            reduce<1><<<blocks(count, 256), 256, 0, stream>>>(p, count, parts);
    }
    return cudaGetLastError();
}

}  // namespace detail

inline Plan select_plan(int m, int n, int k) {
    if (m <= 0 || n <= 0 || k <= 8 ||
        (size_t(m) * n <= 1024 && k <= 64) ||
        ((m == 1 || n == 1) && k <= 512)) return {-1, 1};// tile=-1表示不用tiled gemm, 改成运算Direct gemm

    if (n <= 8 && k >= 256) return {8, k >= 16384 ? 256 : 8};
    if (n <= 16 && k >= 256) {
        if (k >= 16384) return {9, 128};
        return {10, m < 4096 ? 8 : 4};
    }
    if (n <= 32) return {5, k >= 512 ? 4 : 1};
    if (m <= 64) return {4, k >= 1024 ? 4 : 1};
    if (n <= 64) return {1, k >= 512 ? 4 : 1};
    if (m <= 256 && n <= 256) return {6, k >= 512 ? 4 : 1};
    if (m <= 256 || n <= 256) return {2, k >= 512 ? 4 : 1};
    if (m >= 1536 && n >= 1536 && k >= 512) return {7, 1};
    return {0, 1};
}

// 确定实际要用到的split-k的个数
inline int effective_parts(Plan plan, int k) {
    if (plan.tile == -1 || k <= 0) return 1;
    int tile_k = plan.tile >= 8 ? 32 : 16;
    return std::min(plan.parts, (k - 1) / tile_k + 1);
}

inline size_t workspace_bytes(int m, int n, int k, Plan plan) {
    constexpr size_t limit = std::numeric_limits<size_t>::max();
    if (m < 0 || n < 0 || k < 0 || plan.parts < 1 || plan.parts > 65535 ||
        plan.tile < -1 || plan.tile > 10) return limit;
    int parts = effective_parts(plan, k);
    if (parts == 1 || m == 0 || n == 0) return 0;
    const size_t count = size_t(m) * n;
    return count <= (limit / sizeof(float)) / parts ? count * parts * sizeof(float) : limit;
}

inline cudaError_t launch(
    int m, int n, int k, float alpha, const float* a, const float* b,
    float beta, float* c, float* workspace, size_t bytes, Plan plan,
    cudaStream_t stream = nullptr) {
    const size_t needed = workspace_bytes(m, n, k, plan);
    if (needed == std::numeric_limits<size_t>::max()) return cudaErrorInvalidValue;
    if (m == 0 || n == 0) return cudaSuccess;
    const size_t count = size_t(m) * n;
    if (!c || count > size_t(2147483647) * 32) return cudaErrorInvalidValue;
    const detail::Problem p{m, n, k, a, b, c, workspace, alpha, beta};
    if (k == 0 || alpha == 0.0f) {
        if (beta == 1.0f) return cudaSuccess;
        detail::direct<<<detail::blocks(count, 256), 256, 0, stream>>>(p, count);
        return cudaGetLastError();
    }
    if (!a || !b) return cudaErrorInvalidValue;
    if (plan.tile == -1) {
        detail::direct<<<detail::blocks(count, 256), 256, 0, stream>>>(p, count);
        return cudaGetLastError();
    }
    if (needed && (!workspace || bytes < needed)) return cudaErrorInvalidValue;
    const int parts = effective_parts(plan, k);
    switch (plan.tile) {
#define GEMM14_FEWSPP_DISPATCH(ID, BM, BN, WM, WN, BK, ST, EG, CPS, PR, CR, GM) \
        case ID: return detail::launch_tiled<detail::Shape<BM, BN, WM, WN, BK, ST, EG, CPS, PR, CR, GM>>(p, parts, stream);
        GEMM14_FEWSPP_SHAPES(GEMM14_FEWSPP_DISPATCH)
#undef GEMM14_FEWSPP_DISPATCH
        default: return cudaErrorInvalidValue;
    }
}

#undef GEMM14_FEWSPP_SHAPES
}  // namespace gemm14_fused_epi_wspp
