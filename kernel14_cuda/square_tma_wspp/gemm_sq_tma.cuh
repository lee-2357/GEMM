#pragma once
// gemm_sq_tma: FP32 SIMT SGEMM for sm_120a (RTX 50 / Blackwell GeForce), square-matrix focused.
// Row-major: C[M,N] = alpha * A[M,K] * B[K,N] + beta * C.
//
// Key Microarchitectural Innovations over gemm_fused_epi_wspp:
//   1. Native SM120a Hardware TMA (cp.async.bulk.tensor.2d.shared::cta -> UTMALDG.2D) with 64B/128B Swizzle:
//      Eliminates producer register round-trip & scalar transpose of A; hardware OOB zero-fill eliminates
//      boundary stragglers. K-contiguous A in SMEM enables bank-conflict-free LDS.128 along K and N.
//   2. Pure 32-bit Shared-Space Addressing (non-volatile ld.shared.v4.f32 -> LDS.128 [R+UR+imm]):
//      Avoids 64-bit generic pointer window translation (LD.E.128) and allows ptxas to software-pipeline
//      LDS.128 prefetches directly inside the FFMA stream with .reuse operand cache hits.
//   3. Asymmetric CTA Register Reallocation (setmaxnreg 24 / 240) + Cooperative 2-Consumer-WG Large Tiles
//      (128x128 6-stage/3-stage, 256x128 & 128x256 BK=32/BK=16):
//      Both consumer WGs share A or B in SMEM, cutting L2->SMEM traffic in half and doubling tile reuse
//      to 42.67 FLOP/byte with 128 accumulators/thread and 0 bytes register spill.
//   4. Lock-Free In-Kernel Hybrid Stream-K (Data-Parallel full waves + L2-coherent release/acquire peer
//      fixup with monotonic generation counters):
//      Eliminates 26-SM wave quantization on 256..3072 squares with zero cudaMemset and zero extra kernel launch.
//   5. Adaptive 32MB L2 Strip Swizzle + High-Occupancy cp.async Split-K Small-Square Kernel (N <= 264).

#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace gemm_sq_tma {
namespace detail {

// ------------------------------------------------------------------------------------------------
// PTX helpers (pure 32-bit shared memory addressing -> native LDS.128 & UTMALDG.2D on sm_120a)
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void fence_barrier_init() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n\t"
        "@!P1 bra WAIT_%=;\n\t"
        "}\n"
        :: "r"(bar), "r"(parity), "r"(0x989680) : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst_smem, const CUtensorMap* map, uint32_t bar, int x, int y) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(dst_smem), "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(bar)
        : "memory");
}
__device__ __forceinline__ void tma_prefetch_desc(const CUtensorMap* map) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(map)) : "memory");
}
__device__ __forceinline__ float4 ld_shared_f4(uint32_t addr) {
    float4 v;
    asm("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "r"(addr));
    return v;
}
__device__ __forceinline__ void st_global_cg_f4(float* ptr, float4 v) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ float4 ld_global_cg_f4(const float* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr) : "memory");
    return v;
}
template<uint32_t R> __device__ __forceinline__ void reg_dec() {
#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM90_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(R));
#endif
}
template<uint32_t R> __device__ __forceinline__ void reg_inc() {
#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM90_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(R));
#endif
}

struct Params {
    int m, n, k;
    float alpha, beta;
    float* c;
    unsigned tiles_m, tiles_n;
    unsigned group_m;
    unsigned dp_tiles;
    unsigned sk_units;
    float* sk_buf;
    uint32_t* sk_flags;
    uint32_t sk_gen;
};

template<int BM, int BN>
__device__ __forceinline__ void decode_tile_dyn(unsigned tile, unsigned tiles_m, unsigned tiles_n,
                                                unsigned G, int& row0, int& col0) {
    const unsigned group = tile / (G * tiles_n);
    const unsigned first_m = group * G;
    const unsigned rem = tiles_m - first_m;
    const unsigned h = rem < G ? rem : G;
    const unsigned in_group = tile - group * (G * tiles_n);
    row0 = int((first_m + in_group % h) * BM);
    col0 = int((in_group / h) * BN);
}

template<int BK, int SWZ_BITS>
__host__ __device__ constexpr int swz_row(int r) {
    return ((r * BK * 4) >> 7) & ((1 << SWZ_BITS) - 1);
}

// ------------------------------------------------------------------------------------------------
// Architecture 1: Dual-Pipe Ping-Pong WS TMA Kernel (2 independent 64x128 tiles/pipelines per CTA)
// ------------------------------------------------------------------------------------------------
template<int BM_, int BN_, int BK_, int STAGES_, int LM_, int LN_, int WARPS_M_,
         uint32_t PROD_REGS_ = 24, uint32_t CONS_REGS_ = 240>
struct DualCfg {
    static constexpr int BM = BM_, BN = BN_, BK = BK_, STAGES = STAGES_;
    static constexpr int LM = LM_, LN = LN_;
    static constexpr int WARPS_M = WARPS_M_, WARPS_N = 4 / WARPS_M_;
    static constexpr int WTM = BM / WARPS_M, WTN = BN / WARPS_N;
    static constexpr int TM = WTM / LM, TN = WTN / LN;
    static constexpr int TNV = TN / 4;
    static constexpr int KC = BK / 4;
    static constexpr uint32_t PROD_REGS = PROD_REGS_, CONS_REGS = CONS_REGS_;
    static constexpr int THREADS = 384;
    static constexpr int A_BYTES = BM * BK * 4;
    static constexpr int B_BYTES = BK * BN * 4;
    static constexpr int STAGE_BYTES = ((A_BYTES + B_BYTES) + 1023) & ~1023;
    static constexpr int PIPE_BYTES = STAGES * STAGE_BYTES;
    static constexpr int SMEM_BYTES = 1024 + 2 * PIPE_BYTES + 4 * STAGES * 8 + 64;
    static constexpr int SWZ_BITS = (BK == 32) ? 3 : (BK == 16 ? 2 : 1);
    static_assert(BK == 8 || BK == 16 || BK == 32, "BK");
    static_assert(LM * LN == 32 && WARPS_M * WARPS_N == 4, "layout");
    static_assert(WTM % LM == 0 && WTN % (LN * 4) == 0, "thread tile");
    static_assert(A_BYTES % 1024 == 0, "1024B align");
    static_assert(SMEM_BYTES <= 101376, "shared memory");
};

template<class C, bool BetaZero>
__global__ void __launch_bounds__(384, 1)
dual_tma_kernel(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB, Params p) {
    extern __shared__ unsigned char smem_raw[];
    const uint32_t smem = (smem_u32(smem_raw) + 1023u) & ~1023u;
    const uint32_t bars = smem + uint32_t(2 * C::PIPE_BYTES);
    auto full_bar = [&](int pipe, int s) -> uint32_t { return bars + uint32_t((pipe * C::STAGES + s) * 8); };
    auto empty_bar = [&](int pipe, int s) -> uint32_t { return bars + uint32_t((2 * C::STAGES + pipe * C::STAGES + s) * 8); };

    const int tid = threadIdx.x;
    if (tid == 0) {
        #pragma unroll
        for (int pp = 0; pp < 2; ++pp)
            #pragma unroll
            for (int s = 0; s < C::STAGES; ++s) {
                mbar_init(full_bar(pp, s), 1);
                mbar_init(empty_bar(pp, s), 4);
            }
        fence_barrier_init();
    }
    __syncthreads();

    const unsigned total = p.tiles_m * p.tiles_n;
    const unsigned k_tiles = (unsigned(p.k) + C::BK - 1) / C::BK;
    const int wg = tid / 128;

    if (wg == 0) {
        reg_dec<C::PROD_REGS>();
        const int warp = tid / 32, lane = tid % 32;
        if (warp < 2 && lane == 0) {
            const int pipe = warp;
            tma_prefetch_desc(&tmA);
            tma_prefetch_desc(&tmB);
            const uint32_t pipe_base = smem + uint32_t(pipe * C::PIPE_BYTES);
            int stage = 0;
            uint32_t phase = 0;
            for (unsigned it = 0;; ++it) {
                const unsigned tile = (it * gridDim.x + blockIdx.x) * 2u + unsigned(pipe);
                if (tile >= total) break;
                int row0, col0;
                decode_tile_dyn<C::BM, C::BN>(tile, p.tiles_m, p.tiles_n, p.group_m, row0, col0);
                for (unsigned ks = 0; ks < k_tiles; ++ks) {
                    mbar_wait(empty_bar(pipe, stage), phase ^ 1u);
                    const uint32_t sa = pipe_base + uint32_t(stage * C::STAGE_BYTES);
                    const uint32_t sb = sa + uint32_t(C::A_BYTES);
                    const uint32_t fb = full_bar(pipe, stage);
                    mbar_arrive_expect_tx(fb, C::A_BYTES + C::B_BYTES);
                    const int k0 = int(ks) * C::BK;
                    tma_load_2d(sa, &tmA, fb, k0, row0);
                    tma_load_2d(sb, &tmB, fb, col0, k0);
                    if (++stage == C::STAGES) { stage = 0; phase ^= 1u; }
                }
            }
        }
    } else {
        reg_inc<C::CONS_REGS>();
        const int cons = wg - 1;
        const int wtid = tid % 128;
        const int warp = wtid / 32, lane = wtid % 32;
        const int warp_m = warp / C::WARPS_N, warp_n = warp % C::WARPS_N;
        const int lm = lane / C::LN, ln = lane % C::LN;
        const int wr0 = warp_m * C::WTM;
        const int wc0 = warp_n * C::WTN;
        const uint32_t pipe_base = smem + uint32_t(cons * C::PIPE_BYTES);

        uint32_t a_off[C::KC];
        #pragma unroll
        for (int c = 0; c < C::KC; ++c)
            a_off[c] = uint32_t((wr0 + lm) * C::BK * 4 + ((c ^ swz_row<C::BK, C::SWZ_BITS>(lm)) << 4));
        const uint32_t b_off = uint32_t(C::A_BYTES + (wc0 + ln * 4) * 4);

        int stage = 0;
        uint32_t phase = 0;
        for (unsigned it = 0;; ++it) {
            const unsigned tile = (it * gridDim.x + blockIdx.x) * 2u + unsigned(cons);
            if (tile >= total) break;

            float acc[C::TM][C::TN];
            #pragma unroll
            for (int i = 0; i < C::TM; ++i)
                #pragma unroll
                for (int j = 0; j < C::TN; ++j) acc[i][j] = 0.0f;

            for (unsigned ks = 0; ks < k_tiles; ++ks) {
                mbar_wait(full_bar(cons, stage), phase);
                const uint32_t sbase = pipe_base + uint32_t(stage * C::STAGE_BYTES);
                #pragma unroll
                for (int kc = 0; kc < C::KC; ++kc) {
                    float4 a[C::TM];
                    #pragma unroll
                    for (int i = 0; i < C::TM; ++i) {
                        const int swz_i = swz_row<C::BK, C::SWZ_BITS>(C::LM * i);
                        a[i] = ld_shared_f4(sbase + a_off[kc ^ swz_i] + uint32_t(C::LM * i * C::BK * 4));
                    }
                    #pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        float b[C::TN];
                        #pragma unroll
                        for (int g = 0; g < C::TNV; ++g) {
                            const float4 v = ld_shared_f4(sbase + b_off + uint32_t(((kc * 4 + kk) * C::BN + g * C::LN * 4) * 4));
                            b[4 * g + 0] = v.x; b[4 * g + 1] = v.y; b[4 * g + 2] = v.z; b[4 * g + 3] = v.w;
                        }
                        #pragma unroll
                        for (int i = 0; i < C::TM; ++i) {
                            const float av = kk == 0 ? a[i].x : kk == 1 ? a[i].y : kk == 2 ? a[i].z : a[i].w;
                            #pragma unroll
                            for (int j = 0; j < C::TN; ++j) acc[i][j] = fmaf(av, b[j], acc[i][j]);
                        }
                    }
                }
                __syncwarp();
                if (lane == 0) mbar_arrive(empty_bar(cons, stage));
                if (++stage == C::STAGES) { stage = 0; phase ^= 1u; }
            }

            int row0, col0;
            decode_tile_dyn<C::BM, C::BN>(tile, p.tiles_m, p.tiles_n, p.group_m, row0, col0);
            const bool full = (row0 + C::BM <= p.m) && (col0 + C::BN <= p.n);
            #pragma unroll
            for (int i = 0; i < C::TM; ++i) {
                const int r = row0 + wr0 + lm + C::LM * i;
                #pragma unroll
                for (int g = 0; g < C::TNV; ++g) {
                    const int c = col0 + wc0 + ln * 4 + g * C::LN * 4;
                    if (full || (r < p.m && c < p.n)) {
                        float4* dst = reinterpret_cast<float4*>(p.c + size_t(r) * p.n + c);
                        float4 v;
                        if constexpr (BetaZero) {
                            v = make_float4(p.alpha * acc[i][4 * g + 0], p.alpha * acc[i][4 * g + 1],
                                            p.alpha * acc[i][4 * g + 2], p.alpha * acc[i][4 * g + 3]);
                        } else {
                            const float4 s = *dst;
                            v = make_float4(fmaf(p.alpha, acc[i][4 * g + 0], p.beta * s.x),
                                            fmaf(p.alpha, acc[i][4 * g + 1], p.beta * s.y),
                                            fmaf(p.alpha, acc[i][4 * g + 2], p.beta * s.z),
                                            fmaf(p.alpha, acc[i][4 * g + 3], p.beta * s.w));
                        }
                        *dst = v;
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Architecture 2: Cooperative 2-Consumer-WG Large-Tile TMA Kernel + Optional Hybrid Stream-K
// ------------------------------------------------------------------------------------------------
template<int BM_CTA_, int BN_CTA_, int BK_, int STAGES_, int SPLIT_M_, int LM_, int LN_, int WARPS_M_,
         uint32_t PROD_REGS_ = 24, uint32_t CONS_REGS_ = 240>
struct CoopCfg {
    static constexpr int BM = BM_CTA_, BN = BN_CTA_, BK = BK_, STAGES = STAGES_;
    static constexpr int SPLIT_M = SPLIT_M_;
    static constexpr int WG_BM = SPLIT_M ? (BM / 2) : BM;
    static constexpr int WG_BN = SPLIT_M ? BN : (BN / 2);
    static constexpr int LM = LM_, LN = LN_;
    static constexpr int WARPS_M = WARPS_M_, WARPS_N = 4 / WARPS_M_;
    static constexpr int WTM = WG_BM / WARPS_M, WTN = WG_BN / WARPS_N;
    static constexpr int TM = WTM / LM, TN = WTN / LN;
    static constexpr int TNV = TN / 4;
    static constexpr int KC = BK / 4;
    static constexpr uint32_t PROD_REGS = PROD_REGS_, CONS_REGS = CONS_REGS_;
    static constexpr int THREADS = 384;
    static constexpr int A_BYTES = BM * BK * 4;
    static constexpr int B_BYTES = BK * BN * 4;
    static constexpr int STAGE_BYTES = ((A_BYTES + B_BYTES) + 1023) & ~1023;
    static constexpr int PIPE_BYTES = STAGES * STAGE_BYTES;
    static constexpr int SMEM_BYTES = 1024 + PIPE_BYTES + 2 * STAGES * 8 + 64;
    static constexpr int SWZ_BITS = (BK == 32) ? 3 : (BK == 16 ? 2 : 1);
    static_assert(BM <= 256 && BN <= 256 && (BK == 16 || BK == 32), "TMA box limits");
    static_assert(LM * LN == 32 && WARPS_M * WARPS_N == 4, "layout");
    static_assert(WTM % LM == 0 && WTN % (LN * 4) == 0, "thread tile");
    static_assert(A_BYTES % 1024 == 0, "1024B align");
    static_assert(SMEM_BYTES <= 101376, "shared memory");
};

template<class C, bool BetaZero, bool StreamK>
__global__ void __launch_bounds__(384, 1)
coop_tma_kernel(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB, Params p) {
    extern __shared__ unsigned char smem_raw[];
    const uint32_t smem = (smem_u32(smem_raw) + 1023u) & ~1023u;
    const uint32_t bars = smem + uint32_t(C::PIPE_BYTES);
    auto full_bar = [&](int s) -> uint32_t { return bars + uint32_t(s * 8); };
    auto empty_bar = [&](int s) -> uint32_t { return bars + uint32_t((C::STAGES + s) * 8); };

    const int tid = threadIdx.x;
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < C::STAGES; ++s) {
            mbar_init(full_bar(s), 1);
            mbar_init(empty_bar(s), 8);
        }
        fence_barrier_init();
    }
    __syncthreads();

    const unsigned k_tiles = (unsigned(p.k) + C::BK - 1) / C::BK;
    const int wg = tid / 128;

    if (wg == 0) {
        reg_dec<C::PROD_REGS>();
        if (tid == 0) {
            tma_prefetch_desc(&tmA);
            tma_prefetch_desc(&tmB);
            int stage = 0;
            uint32_t phase = 0;
            for (unsigned tile = blockIdx.x; tile < p.dp_tiles; tile += gridDim.x) {
                int row0, col0;
                decode_tile_dyn<C::BM, C::BN>(tile, p.tiles_m, p.tiles_n, p.group_m, row0, col0);
                for (unsigned ks = 0; ks < k_tiles; ++ks) {
                    mbar_wait(empty_bar(stage), phase ^ 1u);
                    const uint32_t sa = smem + uint32_t(stage * C::STAGE_BYTES);
                    const uint32_t sb = sa + uint32_t(C::A_BYTES);
                    const uint32_t fb = full_bar(stage);
                    mbar_arrive_expect_tx(fb, C::A_BYTES + C::B_BYTES);
                    const int k0 = int(ks) * C::BK;
                    tma_load_2d(sa, &tmA, fb, k0, row0);
                    tma_load_2d(sb, &tmB, fb, col0, k0);
                    if (++stage == C::STAGES) { stage = 0; phase ^= 1u; }
                }
            }
            if constexpr (StreamK) {
                unsigned cur = static_cast<unsigned>((uint64_t(p.sk_units) * blockIdx.x) / gridDim.x);
                const unsigned u_end = static_cast<unsigned>((uint64_t(p.sk_units) * (blockIdx.x + 1u)) / gridDim.x);
                while (cur < u_end) {
                    const unsigned sk_idx = cur / k_tiles;
                    const unsigned ks_begin = cur % k_tiles;
                    const unsigned rem_u = u_end - cur;
                    const unsigned ks_cnt = (k_tiles - ks_begin < rem_u) ? (k_tiles - ks_begin) : rem_u;
                    const unsigned ks_end = ks_begin + ks_cnt;
                    cur += ks_cnt;
                    int row0, col0;
                    decode_tile_dyn<C::BM, C::BN>(p.dp_tiles + sk_idx, p.tiles_m, p.tiles_n, p.group_m, row0, col0);
                    for (unsigned ks = ks_begin; ks < ks_end; ++ks) {
                        mbar_wait(empty_bar(stage), phase ^ 1u);
                        const uint32_t sa = smem + uint32_t(stage * C::STAGE_BYTES);
                        const uint32_t sb = sa + uint32_t(C::A_BYTES);
                        const uint32_t fb = full_bar(stage);
                        mbar_arrive_expect_tx(fb, C::A_BYTES + C::B_BYTES);
                        const int k0 = int(ks) * C::BK;
                        tma_load_2d(sa, &tmA, fb, k0, row0);
                        tma_load_2d(sb, &tmB, fb, col0, k0);
                        if (++stage == C::STAGES) { stage = 0; phase ^= 1u; }
                    }
                }
            }
        }
    } else {
        reg_inc<C::CONS_REGS>();
        const int cons = wg - 1;
        const int wtid = tid % 128;
        const int warp = wtid / 32, lane = wtid % 32;
        const int warp_m = warp / C::WARPS_N, warp_n = warp % C::WARPS_N;
        const int lm = lane / C::LN, ln = lane % C::LN;
        const int wr0 = (C::SPLIT_M ? cons * C::WG_BM : 0) + warp_m * C::WTM;
        const int wc0 = (C::SPLIT_M ? 0 : cons * C::WG_BN) + warp_n * C::WTN;

        uint32_t a_off[C::KC];
        #pragma unroll
        for (int c = 0; c < C::KC; ++c)
            a_off[c] = uint32_t((wr0 + lm) * C::BK * 4 + ((c ^ swz_row<C::BK, C::SWZ_BITS>(lm)) << 4));
        const uint32_t b_off = uint32_t(C::A_BYTES + (wc0 + ln * 4) * 4);

        int stage = 0;
        uint32_t phase = 0;

        auto run_ks = [&](unsigned ks_cnt, float (&acc)[C::TM][C::TN]) {
            for (unsigned ks = 0; ks < ks_cnt; ++ks) {
                mbar_wait(full_bar(stage), phase);
                const uint32_t sbase = smem + uint32_t(stage * C::STAGE_BYTES);
                #pragma unroll
                for (int kc = 0; kc < C::KC; ++kc) {
                    float4 a[C::TM];
                    #pragma unroll
                    for (int i = 0; i < C::TM; ++i) {
                        const int swz_i = swz_row<C::BK, C::SWZ_BITS>(C::LM * i);
                        a[i] = ld_shared_f4(sbase + a_off[kc ^ swz_i] + uint32_t(C::LM * i * C::BK * 4));
                    }
                    #pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        float b[C::TN];
                        #pragma unroll
                        for (int g = 0; g < C::TNV; ++g) {
                            const float4 v = ld_shared_f4(sbase + b_off + uint32_t(((kc * 4 + kk) * C::BN + g * C::LN * 4) * 4));
                            b[4 * g + 0] = v.x; b[4 * g + 1] = v.y; b[4 * g + 2] = v.z; b[4 * g + 3] = v.w;
                        }
                        #pragma unroll
                        for (int i = 0; i < C::TM; ++i) {
                            const float av = kk == 0 ? a[i].x : kk == 1 ? a[i].y : kk == 2 ? a[i].z : a[i].w;
                            #pragma unroll
                            for (int j = 0; j < C::TN; ++j) acc[i][j] = fmaf(av, b[j], acc[i][j]);
                        }
                    }
                }
                __syncwarp();
                if (lane == 0) mbar_arrive(empty_bar(stage));
                if (++stage == C::STAGES) { stage = 0; phase ^= 1u; }
            }
        };

        auto write_c = [&](unsigned tile, const float (&acc)[C::TM][C::TN]) {
            int row0, col0;
            decode_tile_dyn<C::BM, C::BN>(tile, p.tiles_m, p.tiles_n, p.group_m, row0, col0);
            const bool full = (row0 + C::BM <= p.m) && (col0 + C::BN <= p.n);
            #pragma unroll
            for (int i = 0; i < C::TM; ++i) {
                const int r = row0 + wr0 + lm + C::LM * i;
                #pragma unroll
                for (int g = 0; g < C::TNV; ++g) {
                    const int c = col0 + wc0 + ln * 4 + g * C::LN * 4;
                    if (full || (r < p.m && c < p.n)) {
                        float4* dst = reinterpret_cast<float4*>(p.c + size_t(r) * p.n + c);
                        float4 v;
                        if constexpr (BetaZero) {
                            v = make_float4(p.alpha * acc[i][4 * g + 0], p.alpha * acc[i][4 * g + 1],
                                            p.alpha * acc[i][4 * g + 2], p.alpha * acc[i][4 * g + 3]);
                        } else {
                            const float4 s = *dst;
                            v = make_float4(fmaf(p.alpha, acc[i][4 * g + 0], p.beta * s.x),
                                            fmaf(p.alpha, acc[i][4 * g + 1], p.beta * s.y),
                                            fmaf(p.alpha, acc[i][4 * g + 2], p.beta * s.z),
                                            fmaf(p.alpha, acc[i][4 * g + 3], p.beta * s.w));
                        }
                        *dst = v;
                    }
                }
            }
        };

        for (unsigned tile = blockIdx.x; tile < p.dp_tiles; tile += gridDim.x) {
            float acc[C::TM][C::TN];
            #pragma unroll
            for (int i = 0; i < C::TM; ++i)
                #pragma unroll
                for (int j = 0; j < C::TN; ++j) acc[i][j] = 0.0f;
            run_ks(k_tiles, acc);
            write_c(tile, acc);
        }

        if constexpr (StreamK) {
            unsigned cur = static_cast<unsigned>((uint64_t(p.sk_units) * blockIdx.x) / gridDim.x);
            const unsigned u_end = static_cast<unsigned>((uint64_t(p.sk_units) * (blockIdx.x + 1u)) / gridDim.x);
            while (cur < u_end) {
                const unsigned sk_idx = cur / k_tiles;
                const unsigned ks_begin = cur % k_tiles;
                const unsigned rem_u = u_end - cur;
                const unsigned ks_cnt = (k_tiles - ks_begin < rem_u) ? (k_tiles - ks_begin) : rem_u;
                const unsigned ks_end = ks_begin + ks_cnt;
                cur += ks_cnt;

                float acc[C::TM][C::TN];
                #pragma unroll
                for (int i = 0; i < C::TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < C::TN; ++j) acc[i][j] = 0.0f;
                run_ks(ks_cnt, acc);

                if (ks_begin > 0) {
                    float* my_buf = p.sk_buf + size_t(blockIdx.x) * (C::BM * C::BN);
                    #pragma unroll
                    for (int i = 0; i < C::TM; ++i) {
                        const int lr = wr0 + lm + C::LM * i;
                        #pragma unroll
                        for (int g = 0; g < C::TNV; ++g) {
                            const int lc = wc0 + ln * 4 + g * C::LN * 4;
                            st_global_cg_f4(my_buf + lr * C::BN + lc,
                                            make_float4(acc[i][4 * g + 0], acc[i][4 * g + 1],
                                                        acc[i][4 * g + 2], acc[i][4 * g + 3]));
                        }
                    }
                    asm volatile("bar.sync 1, 256;\n" ::: "memory");
                    if (tid == 128) {
                        asm volatile("fence.acq_rel.gpu;\n"
                                     "st.global.release.gpu.b32 [%0], %1;\n"
                                     :: "l"(p.sk_flags + blockIdx.x), "r"(p.sk_gen) : "memory");
                    }
                } else {
                    if (ks_end < k_tiles) {
                        const unsigned tile_unit_end = (sk_idx + 1u) * k_tiles;
                        for (unsigned peer = blockIdx.x + 1u; peer < gridDim.x; ++peer) {
                            const unsigned p_begin = static_cast<unsigned>((uint64_t(p.sk_units) * peer) / gridDim.x);
                            const unsigned p_end   = static_cast<unsigned>((uint64_t(p.sk_units) * (peer + 1u)) / gridDim.x);
                            if (p_begin >= tile_unit_end) break;
                            if (p_end == p_begin) continue;
                            if (tid == 128) {
                                uint32_t flag = 0;
                                do {
                                    asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\n"
                                                 : "=r"(flag) : "l"(p.sk_flags + peer) : "memory");
                                } while (flag != p.sk_gen);
                            }
                            asm volatile("bar.sync 1, 256;\n" ::: "memory");
                            const float* pbuf = p.sk_buf + size_t(peer) * (C::BM * C::BN);
                            #pragma unroll
                            for (int i = 0; i < C::TM; ++i) {
                                const int lr = wr0 + lm + C::LM * i;
                                #pragma unroll
                                for (int g = 0; g < C::TNV; ++g) {
                                    const int lc = wc0 + ln * 4 + g * C::LN * 4;
                                    const float4 pv = ld_global_cg_f4(pbuf + lr * C::BN + lc);
                                    acc[i][4 * g + 0] += pv.x;
                                    acc[i][4 * g + 1] += pv.y;
                                    acc[i][4 * g + 2] += pv.z;
                                    acc[i][4 * g + 3] += pv.w;
                                }
                            }
                        }
                    }
                    write_c(p.dp_tiles + sk_idx, acc);
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Architecture 3: High-Occupancy 128-thread cp.async + LDS.128 + STG.128 Small-Square SIMT Kernel
// Both A ([BM][BK+4] K-contiguous) and B ([BK][BN] N-contiguous) use hardware zero-fill cp.async
// and bank-conflict-free float4 LDS.128, with coalesced float4 STG.128 epilogue.
// ------------------------------------------------------------------------------------------------
template<int BM, int BN, int BK, bool SplitK>
__global__ void __launch_bounds__(128, 6)
fast_small_simt_kernel(int m, int n, int k, float alpha, const float* __restrict__ a,
                       const float* __restrict__ b, float beta, float* __restrict__ out,
                       int parts, int k_tiles_total) {
    constexpr int STRIDE_A = BK + 4;   // 20 floats = 80B (16B aligned, 0 bank conflicts for lm=0..3)
    __shared__ __align__(16) float as[2][BM][STRIDE_A];
    __shared__ __align__(16) float bs[2][BK][BN];

    const int tid = threadIdx.x;
    const int warp = tid / 32, lane = tid % 32;
    constexpr int WARPS_N = (BN >= 64) ? 2 : 1;
    constexpr int WARPS_M = 4 / WARPS_N;
    constexpr int WTM = BM / WARPS_M, WTN = BN / WARPS_N;
    constexpr int LM = 4, LN = 8;
    constexpr int TM = WTM / LM, TN = WTN / LN;
    static_assert(BK == 16 && TN == 4, "small simt tile");

    const int wm = (warp / WARPS_N) * WTM;
    const int wn = (warp % WARPS_N) * WTN;
    const int lm = lane / LN, ln = lane % LN;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;
    const int part = SplitK ? int(blockIdx.z) : 0;
    const int kt_begin = SplitK ? ((k_tiles_total * part) / parts) : 0;
    const int kt_end   = SplitK ? ((k_tiles_total * (part + 1)) / parts) : k_tiles_total;
    const int steps = kt_end - kt_begin;
    const int k_end_elem = (k < kt_end * BK) ? k : (kt_end * BK);

    const bool vec_a = ((k & 3) == 0) && ((reinterpret_cast<uintptr_t>(a) & 15) == 0);
    const bool vec_b = ((n & 3) == 0) && ((reinterpret_cast<uintptr_t>(b) & 15) == 0);
    const bool vec_c = ((n & 3) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15) == 0);
    const bool a_rows_in = (row0 + BM <= m);
    const bool b_cols_in = (col0 + BN <= n);

    auto load_stage = [&](int s, int k0) {
        const bool full_k = (k0 + BK <= k_end_elem);
        if (vec_a) {
            #pragma unroll
            for (int idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
                const int r = idx / BK, kc = idx % BK;
                const bool ok = (a_rows_in || row0 + r < m) && (full_k || k0 + kc < k_end_elem);
                const uint32_t dst = smem_u32(&as[s][r][kc]);
                const float* src = ok ? (a + size_t(row0 + r) * k + k0 + kc) : a;
                const int src_bytes = ok ? 16 : 0;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                             :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
            }
        } else {
            #pragma unroll
            for (int idx = tid; idx < BM * BK; idx += 128) {
                const int r = idx / BK, kc = idx % BK;
                as[s][r][kc] = (row0 + r < m && k0 + kc < k_end_elem) ? a[size_t(row0 + r) * k + k0 + kc] : 0.0f;
            }
        }
        if (vec_b) {
            #pragma unroll
            for (int idx = tid * 4; idx < BK * BN; idx += 128 * 4) {
                const int kc = idx / BN, nc = idx % BN;
                const bool ok = (full_k || k0 + kc < k_end_elem) && (b_cols_in || col0 + nc < n);
                const uint32_t dst = smem_u32(&bs[s][kc][nc]);
                const float* src = ok ? (b + size_t(k0 + kc) * n + col0 + nc) : b;
                const int src_bytes = ok ? 16 : 0;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                             :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
            }
        } else {
            #pragma unroll
            for (int idx = tid; idx < BK * BN; idx += 128) {
                const int kc = idx / BN, nc = idx % BN;
                bs[s][kc][nc] = (k0 + kc < k_end_elem && col0 + nc < n) ? b[size_t(k0 + kc) * n + col0 + nc] : 0.0f;
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float acc[TM][4] = {};
    if (steps > 0) load_stage(0, kt_begin * BK);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    for (int st = 0; st < steps; ++st) {
        const int cur = st & 1;
        if (st + 1 < steps) load_stage(cur ^ 1, (kt_begin + st + 1) * BK);
        #pragma unroll
        for (int kc = 0; kc < BK / 4; ++kc) {
            float4 av[TM];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                av[i] = *reinterpret_cast<const float4*>(&as[cur][wm + lm + LM * i][kc * 4]);
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const float4 bv = *reinterpret_cast<const float4*>(&bs[cur][kc * 4 + kk][wn + ln * 4]);
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const float a_s = kk == 0 ? av[i].x : kk == 1 ? av[i].y : kk == 2 ? av[i].z : av[i].w;
                    acc[i][0] = fmaf(a_s, bv.x, acc[i][0]);
                    acc[i][1] = fmaf(a_s, bv.y, acc[i][1]);
                    acc[i][2] = fmaf(a_s, bv.z, acc[i][2]);
                    acc[i][3] = fmaf(a_s, bv.w, acc[i][3]);
                }
            }
        }
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
    }

    float* c_plane = SplitK ? (out + size_t(part) * m * n) : out;
    const int cc0 = col0 + wn + ln * 4;
    if (vec_c && cc0 < n) {
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int r = row0 + wm + lm + LM * i;
            if (r < m) {
                float4* dst = reinterpret_cast<float4*>(c_plane + size_t(r) * n + cc0);
                if constexpr (SplitK) {
                    *dst = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                } else if (beta == 0.0f) {
                    *dst = make_float4(alpha * acc[i][0], alpha * acc[i][1], alpha * acc[i][2], alpha * acc[i][3]);
                } else {
                    const float4 old = *dst;
                    *dst = make_float4(fmaf(alpha, acc[i][0], beta * old.x),
                                       fmaf(alpha, acc[i][1], beta * old.y),
                                       fmaf(alpha, acc[i][2], beta * old.z),
                                       fmaf(alpha, acc[i][3], beta * old.w));
                }
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int r = row0 + wm + lm + LM * i;
            if (r < m) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int cc = cc0 + j;
                    if (cc < n) {
                        float* dst = c_plane + size_t(r) * n + cc;
                        if constexpr (SplitK) *dst = acc[i][j];
                        else *dst = (beta == 0.0f) ? (alpha * acc[i][j]) : fmaf(alpha, acc[i][j], beta * (*dst));
                    }
                }
            }
        }
    }
}

__global__ void splitk_reduce_vec4_kernel(const float4* __restrict__ ws, float4* __restrict__ c,
                                          size_t vec_cnt, int parts, float alpha, float beta) {
    const size_t vi = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vi >= vec_cnt) return;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < parts; ++p) {
        float4 v = ws[size_t(p) * vec_cnt + vi];
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    if (beta == 0.0f) {
        c[vi] = make_float4(alpha * s.x, alpha * s.y, alpha * s.z, alpha * s.w);
    } else {
        float4 old = c[vi];
        c[vi] = make_float4(fmaf(alpha, s.x, beta * old.x), fmaf(alpha, s.y, beta * old.y),
                            fmaf(alpha, s.z, beta * old.z), fmaf(alpha, s.w, beta * old.w));
    }
}

__global__ void splitk_reduce_scalar_kernel(const float* __restrict__ ws, float* __restrict__ c,
                                            size_t cnt, int parts, float alpha, float beta) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= cnt) return;
    float s = 0.0f;
    for (int p = 0; p < parts; ++p) s += ws[size_t(p) * cnt + i];
    c[i] = (beta == 0.0f) ? (alpha * s) : fmaf(alpha, s, beta * c[i]);
}

__global__ void scale_c_kernel(float* c, size_t cnt, float beta) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < cnt) c[i] = (beta == 0.0f) ? 0.0f : (beta * c[i]);
}

// ------------------------------------------------------------------------------------------------
// Host side & persistent scratch state (allocated once, zero per-launch cudaMemset)
// ------------------------------------------------------------------------------------------------
struct ScratchState {
    float* sk_buf = nullptr;       // 64 * 256 * 256 floats (16 MB max, serves both Stream-K and Split-K)
    uint32_t* sk_flags = nullptr;  // 64 uint32_t generation flags
    uint32_t gen = 0;
    std::mutex mu;

    bool ensure(cudaStream_t stream, uint32_t& out_gen) {
        std::lock_guard<std::mutex> lock(mu);
        if (!sk_buf) {
            if (cudaMalloc(&sk_buf, 64ULL * 256 * 256 * sizeof(float)) != cudaSuccess) return false;
            if (cudaMalloc(&sk_flags, 64ULL * sizeof(uint32_t)) != cudaSuccess) return false;
            cudaMemsetAsync(sk_flags, 0, 64ULL * sizeof(uint32_t), stream);
            gen = 0;
        }
        ++gen;
        if (gen == 0) {
            cudaMemsetAsync(sk_flags, 0, 64ULL * sizeof(uint32_t), stream);
            gen = 1;
        }
        out_gen = gen;
        return true;
    }
};

inline ScratchState& scratch() {
    static ScratchState st;
    return st;
}

inline PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = []() {
        void* ptr = nullptr;
        cudaDriverEntryPointQueryResult q{};
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &q);
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
    }();
    return fn;
}

inline bool make_map(CUtensorMap* map, const float* base, uint64_t rows, uint64_t cols,
                     uint32_t box_rows, uint32_t box_cols, CUtensorMapSwizzle swz) {
    struct Entry { const float* base; uint64_t rows, cols; uint32_t br, bc; int swz; CUtensorMap map; bool used; };
    static Entry cache[32];
    static int next = 0;
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    for (auto& e : cache)
        if (e.used && e.base == base && e.rows == rows && e.cols == cols && e.br == box_rows &&
            e.bc == box_cols && e.swz == int(swz)) { *map = e.map; return true; }
    auto fn = encode_fn();
    if (!fn) return false;
    cuuint64_t dims[2] = {cols, rows};
    cuuint64_t strides[1] = {cols * sizeof(float)};
    cuuint32_t box[2] = {box_cols, box_rows};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = fn(map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, const_cast<float*>(base), dims, strides, box, estr,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, swz, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) return false;
    Entry& e = cache[next];
    next = (next + 1) % 32;
    e = {base, rows, cols, box_rows, box_cols, int(swz), *map, true};
    return true;
}

inline int sm_count() {
    static int n = []() {
        int d = 0, s = 0;
        cudaGetDevice(&d);
        cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, d);
        return s > 0 ? s : 26;
    }();
    return n;
}

inline unsigned pick_group_m(int k, int bm) {
    const int target_rows = std::max(bm, std::min(1024, (16 * 1024 * 1024) / std::max(k * 4, 1)));
    return static_cast<unsigned>(std::clamp(target_rows / bm, 1, 16));
}

template<class C>
cudaError_t launch_dual(int m, int n, int k, float alpha, const float* a, const float* b, float beta, float* c,
                        cudaStream_t stream) {
    CUtensorMap ta, tb;
    const CUtensorMapSwizzle swz = C::SWZ_BITS == 3 ? CU_TENSOR_MAP_SWIZZLE_128B
                                 : C::SWZ_BITS == 2 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B;
    if (!make_map(&ta, a, uint64_t(m), uint64_t(k), C::BM, C::BK, swz)) return cudaErrorInvalidValue;
    if (!make_map(&tb, b, uint64_t(k), uint64_t(n), C::BK, C::BN, CU_TENSOR_MAP_SWIZZLE_NONE)) return cudaErrorInvalidValue;
    const unsigned tm = unsigned((m + C::BM - 1) / C::BM), tn = unsigned((n + C::BN - 1) / C::BN);
    const unsigned total = tm * tn;
    Params p{m, n, k, alpha, beta, c, tm, tn, pick_group_m(k, C::BM), total, 0u, nullptr, nullptr, 0u};
    const unsigned grid = std::min<unsigned>(unsigned(sm_count()), (total + 1) / 2);
    auto kern = beta == 0.0f ? dual_tma_kernel<C, true> : dual_tma_kernel<C, false>;
    static bool attr_done[2] = {false, false};
    const int which = beta == 0.0f ? 0 : 1;
    if (!attr_done[which]) {
        cudaError_t s = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM_BYTES);
        if (s != cudaSuccess) return s;
        attr_done[which] = true;
    }
    kern<<<grid, C::THREADS, C::SMEM_BYTES, stream>>>(ta, tb, p);
    return cudaGetLastError();
}

template<class C, bool UseStreamK>
cudaError_t launch_coop(int m, int n, int k, float alpha, const float* a, const float* b, float beta, float* c,
                        cudaStream_t stream) {
    CUtensorMap ta, tb;
    const CUtensorMapSwizzle swz = C::SWZ_BITS == 3 ? CU_TENSOR_MAP_SWIZZLE_128B
                                 : C::SWZ_BITS == 2 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B;
    if (!make_map(&ta, a, uint64_t(m), uint64_t(k), C::BM, C::BK, swz)) return cudaErrorInvalidValue;
    if (!make_map(&tb, b, uint64_t(k), uint64_t(n), C::BK, C::BN, CU_TENSOR_MAP_SWIZZLE_NONE)) return cudaErrorInvalidValue;

    const unsigned tm = unsigned((m + C::BM - 1) / C::BM);
    const unsigned tn = unsigned((n + C::BN - 1) / C::BN);
    const unsigned total = tm * tn;
    const unsigned k_tiles = unsigned((k + C::BK - 1) / C::BK);
    const unsigned P = unsigned(sm_count());
    const unsigned rem = total % P;

    unsigned dp_tiles = total;
    unsigned sk_units = 0;
    unsigned grid = std::min<unsigned>(P, total);
    uint32_t gen = 0;
    float* sk_buf = nullptr;
    uint32_t* sk_flags = nullptr;

    const bool do_sk = UseStreamK && (rem != 0) && (k_tiles >= 2) && (total < 16u * P) && (total * k_tiles >= 2u);
    if (do_sk) {
        if (!scratch().ensure(stream, gen)) return cudaErrorMemoryAllocation;
        sk_buf = scratch().sk_buf;
        sk_flags = scratch().sk_flags;
        if (total < P) {
            dp_tiles = 0;
            sk_units = total * k_tiles;
            grid = std::min<unsigned>(P, sk_units);
        } else {
            dp_tiles = ((total / P) - 1u) * P;
            sk_units = (total - dp_tiles) * k_tiles;
            grid = P;
        }
    }

    Params p{m, n, k, alpha, beta, c, tm, tn, pick_group_m(k, C::BM), dp_tiles, sk_units, sk_buf, sk_flags, gen};

    if (do_sk) {
        auto kern = beta == 0.0f ? coop_tma_kernel<C, true, true> : coop_tma_kernel<C, false, true>;
        static bool attr_sk[2] = {false, false};
        const int w = beta == 0.0f ? 0 : 1;
        if (!attr_sk[w]) {
            cudaError_t s = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM_BYTES);
            if (s != cudaSuccess) return s;
            attr_sk[w] = true;
        }
        kern<<<grid, C::THREADS, C::SMEM_BYTES, stream>>>(ta, tb, p);
    } else {
        auto kern = beta == 0.0f ? coop_tma_kernel<C, true, false> : coop_tma_kernel<C, false, false>;
        static bool attr_dp[2] = {false, false};
        const int w = beta == 0.0f ? 0 : 1;
        if (!attr_dp[w]) {
            cudaError_t s = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM_BYTES);
            if (s != cudaSuccess) return s;
            attr_dp[w] = true;
        }
        kern<<<grid, C::THREADS, C::SMEM_BYTES, stream>>>(ta, tb, p);
    }
    return cudaGetLastError();
}

template<int BM, int BN>
cudaError_t launch_small(int m, int n, int k, float alpha, const float* a, const float* b, float beta, float* c,
                         int req_parts, cudaStream_t stream) {
    constexpr int BK = 16;
    const int k_tiles = (k + BK - 1) / BK;
    const int gx = (n + BN - 1) / BN, gy = (m + BM - 1) / BM;
    int parts = std::min(req_parts, k_tiles);
    const size_t cnt = size_t(m) * n;
    if (parts > 1 && cnt * size_t(parts) <= 64ULL * 256 * 256) {
        uint32_t dummy = 0;
        if (!scratch().ensure(stream, dummy)) return cudaErrorMemoryAllocation;
        float* ws = scratch().sk_buf;
        dim3 grid(gx, gy, parts);
        fast_small_simt_kernel<BM, BN, BK, true><<<grid, 128, 0, stream>>>(m, n, k, alpha, a, b, beta, ws, parts, k_tiles);
        const bool v4 = ((cnt & 3) == 0) && ((reinterpret_cast<uintptr_t>(c) & 15) == 0);
        if (v4) {
            const size_t vc = cnt / 4;
            splitk_reduce_vec4_kernel<<<unsigned((vc + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const float4*>(ws), reinterpret_cast<float4*>(c), vc, parts, alpha, beta);
        } else {
            splitk_reduce_scalar_kernel<<<unsigned((cnt + 255) / 256), 256, 0, stream>>>(ws, c, cnt, parts, alpha, beta);
        }
        return cudaGetLastError();
    }
    dim3 grid(gx, gy, 1);
    fast_small_simt_kernel<BM, BN, BK, false><<<grid, 128, 0, stream>>>(m, n, k, alpha, a, b, beta, c, 1, k_tiles);
    return cudaGetLastError();
}

}  // namespace detail

inline int num_variants() { return 14; }

inline const char* variant_name(int v) {
    switch (v) {
        case  0: return "dual_64x128_bk32_s2";
        case  1: return "dual_64x128_bk16_s4";
        case  2: return "sk_128x128_bk16_s6";
        case  3: return "sk_128x128_bk32_s3";
        case  4: return "sk_256x128_bk32_s2";
        case  5: return "sk_128x256_bk32_s2";
        case  6: return "sk_128x256_bk16_s4";
        case  7: return "dp_128x256_bk32_s2";
        case  8: return "dp_256x128_bk32_s2";
        case  9: return "small_32x32_p1";
        case 10: return "small_32x32_splitk";
        case 11: return "small_32x64_p1";
        case 12: return "sk_64x128_bk32_s4";
        case 13: return "sk_64x128_bk16_s7";
        default: return "?";
    }
}

inline bool tma_supported(int m, int n, int k, const float* a, const float* b, const float* c) {
    return m > 0 && n > 0 && k > 0 && (k % 4) == 0 && (n % 4) == 0 &&
           (reinterpret_cast<uintptr_t>(a) % 16) == 0 && (reinterpret_cast<uintptr_t>(b) % 16) == 0 &&
           (reinterpret_cast<uintptr_t>(c) % 16) == 0;
}

inline bool variant_supported(int v, int m, int n, int k) {
    if (v >= 9 && v <= 11) return m > 0 && n > 0 && k > 0;
    return ((v >= 0 && v < 9) || v == 12 || v == 13) && m > 0 && n > 0 && k > 0 && k % 4 == 0 && n % 4 == 0;
}

inline cudaError_t launch_variant(int v, int m, int n, int k, float alpha, const float* a, const float* b,
                                  float beta, float* c, cudaStream_t stream = nullptr) {
    using namespace detail;
    switch (v) {
        case  0: return launch_dual<DualCfg< 64, 128, 32, 2, 4, 8, 2>>(m, n, k, alpha, a, b, beta, c, stream);
        case  1: return launch_dual<DualCfg< 64, 128, 16, 4, 4, 8, 2>>(m, n, k, alpha, a, b, beta, c, stream);
        case  2: return launch_coop<CoopCfg<128, 128, 16, 6, 1, 4, 8, 2>, true >(m, n, k, alpha, a, b, beta, c, stream);
        case  3: return launch_coop<CoopCfg<128, 128, 32, 3, 1, 4, 8, 2>, true >(m, n, k, alpha, a, b, beta, c, stream);
        case  4: return launch_coop<CoopCfg<256, 128, 32, 2, 1, 4, 8, 2>, true >(m, n, k, alpha, a, b, beta, c, stream);
        case  5: return launch_coop<CoopCfg<128, 256, 32, 2, 0, 4, 8, 2>, true >(m, n, k, alpha, a, b, beta, c, stream);
        case  6: return launch_coop<CoopCfg<128, 256, 16, 4, 0, 4, 8, 2>, true >(m, n, k, alpha, a, b, beta, c, stream);
        case  7: return launch_coop<CoopCfg<128, 256, 32, 2, 0, 4, 8, 2>, false>(m, n, k, alpha, a, b, beta, c, stream);
        case  8: return launch_coop<CoopCfg<256, 128, 32, 2, 1, 4, 8, 2>, false>(m, n, k, alpha, a, b, beta, c, stream);
        case  9: return launch_small<32, 32>(m, n, k, alpha, a, b, beta, c, 1, stream);
        case 10: {
            const int tiles = ((m + 31) / 32) * ((n + 31) / 32);
            const int parts = tiles < 26 ? 4 : (tiles < 78 ? 2 : 1);
            return launch_small<32, 32>(m, n, k, alpha, a, b, beta, c, parts, stream);
        }
        case 11: return launch_small<32, 64>(m, n, k, alpha, a, b, beta, c, 1, stream);
        case 12: return launch_coop<CoopCfg< 64, 128, 32, 4, 0, 8, 4, 2>, true >(m, n, k, alpha, a, b, beta, c, stream);
        case 13: return launch_coop<CoopCfg< 64, 128, 16, 7, 0, 8, 4, 2>, true >(m, n, k, alpha, a, b, beta, c, stream);
        default: return cudaErrorInvalidValue;
    }
}

inline int select_variant(int m, int n, int k) {
    (void)k;
    const long long mn = 1LL * m * n;
    if (mn <= 220LL * 220) return 9;
    if (mn <= 300LL * 300) return ((m % 64 == 0) && (n % 128 == 0)) ? 13 : 11;
    const double eff128 = double(mn) / (double(((m + 127) / 128) * 128) * double(((n + 127) / 128) * 128));
    if (mn <= 1400LL * 1400) {
        if (eff128 < 0.85) return 1;          // dual_64x128_bk16_s4 (low padding + 64 acc/thread for 520, 1032)
        if (mn <= 640LL * 640) return 2;      // sk_128x128_bk16_s6 (fine-grained Stream-K for 384, 512)
        if (mn <= 960LL * 960) return 3;      // sk_128x128_bk32_s3 (128B TMA + Stream-K for 768)
        const double eff256 = double(mn) / (double(((m + 255) / 256) * 256) * double(((n + 127) / 128) * 128));
        return eff256 >= 0.90 ? 4 : 3;        // sk_256x128_bk32_s2 for 1024
    }
    if (mn <= 5000LL * 5000) return 4;        // sk_256x128_bk32_s2 (1536..4096)
    return 8;                                 // dp_256x128_bk32_s2 (6144..8192+)
}

inline cudaError_t launch(int m, int n, int k, float alpha, const float* a, const float* b, float beta, float* c,
                          cudaStream_t stream = nullptr) {
    if (m <= 0 || n <= 0) return cudaSuccess;
    if (k <= 0 || alpha == 0.0f) {
        if (beta == 1.0f) return cudaSuccess;
        const size_t cnt = size_t(m) * n;
        detail::scale_c_kernel<<<unsigned((cnt + 255) / 256), 256, 0, stream>>>(c, cnt, beta);
        return cudaGetLastError();
    }
    if (!tma_supported(m, n, k, a, b, c)) {
        const long long mn = 1LL * m * n;
        return launch_variant((mn <= 200LL * 200 && k >= 96) ? 10 : (mn <= 160LL * 160 ? 9 : 11),
                              m, n, k, alpha, a, b, beta, c, stream);
    }
    return launch_variant(select_variant(m, n, k), m, n, k, alpha, a, b, beta, c, stream);
}

}  // namespace gemm_sq_tma
