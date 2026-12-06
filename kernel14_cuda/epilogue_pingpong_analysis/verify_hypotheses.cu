// Controlled microarchitectural verification suite for Kernel 14 Epilogue & WS Ping-Pong
// Strictly self-contained inside kernel14_cuda/epilogue_pingpong_analysis/
// Read-only includes of ../combined_optimizations/gemm.cuh and ../epilogue_and_pingpong/*.cuh

#include "../epilogue_and_pingpong/gemm.cuh"
#include "../epilogue_and_pingpong/gemm_epilogue.cuh"
#include "../epilogue_and_pingpong/gemm_ws_pingpong.cuh"
#include "../epilogue_and_pingpong/gemm_epilogue_ws_pingpong.cuh"

#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace verify_ab {

inline void check(cudaError_t s, const char* msg = "") {
    if (s != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(s));
    }
}

struct DevBuf {
    float* p = nullptr;
    explicit DevBuf(size_t n_floats) {
        if (n_floats > 0) check(cudaMalloc(&p, n_floats * sizeof(float)), "cudaMalloc");
    }
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

// ============================================================================
// AB Variant 1: Epilogue with Occupancy-Preserving Launch Bounds & Smart Bypass
// Tests Hypothesis H1: In gemm_epilogue.cuh, `__launch_bounds__(S::threads, S::threads == 256 ? 2 : 1)`
// allowed ptxas to inflate registers on 128-thread / 64-thread tiles (Tiles 4, 5, 8, 9, 10),
// dropping occupancy from 4-5 CTAs/SM down to 2-3 CTAs/SM, and staging tiny/unaligned rows
// through SMEM added barrier + div/mod overhead.
// ============================================================================
namespace epi_occ_fix {

using Problem = gemm14_epilogue::detail::Problem;

template<int BM, int BN, int WM, int WN, int BK, int LN, int MinBlocks>
struct Shape : gemm14_epilogue::detail::Shape<BM, BN, WM, WN, BK, LN> {
    static constexpr int min_blocks = MinBlocks;
};

template<class S, bool Split, bool SourceNeeded>
__global__ __launch_bounds__(S::threads, S::min_blocks) void tiled_occ_fixed(
    Problem p, unsigned tiles_m, unsigned tiles_n, bool vector_a, bool vector_b, bool vector_c) {
    extern __shared__ __align__(16) float storage[];
    auto as = reinterpret_cast<float (*)[S::K * S::stride_a]>(storage);
    auto bs = reinterpret_cast<float (*)[S::K * S::N]>(storage + 2 * S::K * S::stride_a);

    const unsigned group = blockIdx.x / (4 * tiles_n);
    const unsigned first_m = group * 4;
    const unsigned remaining_m = tiles_m - first_m;
    const unsigned height = remaining_m < 4 ? remaining_m : 4;
    const unsigned in_group = blockIdx.x - group * (4 * tiles_n);
    const size_t row = size_t(first_m + in_group % height) * S::M;
    const size_t col = size_t(in_group / height) * S::N;

    const size_t k_tiles = (size_t(p.k) + S::K - 1) / S::K;
    const size_t begin = Split ? (k_tiles * blockIdx.y / gridDim.y) * S::K : 0;
    const size_t boundary = Split ? (k_tiles * (blockIdx.y + 1) / gridDim.y) * S::K : p.k;
    const size_t end = boundary < size_t(p.k) ? boundary : size_t(p.k);
    const bool full_tile = row + S::M <= size_t(p.m) && col + S::N <= size_t(p.n);

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    constexpr int interleave = 2;
    constexpr int lane_stride = S::lanes_n * interleave;
    const int lane_m = (lane / lane_stride) * interleave + lane % interleave;
    const int lane_n = (lane % lane_stride) / interleave;
    constexpr int RM = S::rows_per_lane, RN = S::cols_per_lane;
    const int r0 = warp / S::warps_n * S::warp_m + lane_m * S::subtile_m;
    const int c0 = warp % S::warps_n * S::warp_n + lane_n * S::subtile_n;
    auto row_offset = [](int i) {
        return (i / S::subtile_m) * S::lanes_m * S::subtile_m + i % S::subtile_m;
    };
    auto col_offset = [](int j) {
        return (j / S::subtile_n) * S::lanes_n * S::subtile_n + j % S::subtile_n;
    };
    float accum[RM][RN] = {};

    auto load = [&](size_t k0, int slot) {
        const bool interior = full_tile && k0 + S::K <= end;
        if (vector_b)
            gemm14_epilogue::detail::stage_b<S, 4>(p, bs[slot], col, k0, end, interior);
        else
            gemm14_epilogue::detail::stage_b<S, 1>(p, bs[slot], col, k0, end, interior);
        if (vector_a)
            gemm14_epilogue::detail::stage_a<S, 4>(p, as[slot], row, k0, end, interior);
        else
            gemm14_epilogue::detail::stage_a<S, 1>(p, as[slot], row, k0, end, interior);
        __pipeline_commit();
    };

    int slot = 0;
    load(begin, slot);
    gemm14_epilogue::detail::wait_stage();
    for (size_t k0 = begin; k0 < end; k0 += S::K) {
        const bool next = k0 + S::K < end;
        if (next) load(k0 + S::K, slot ^ 1);

        float a_fragments[2][RM], b_fragments[2][RN];
        auto load_fragment = [&](int k, float* av, float* bv) {
            constexpr int Width = S::subtile_m;
            #pragma unroll
            for (int i = 0; i < RM; i += Width) {
                const int r = r0 + row_offset(i);
                gemm14_epilogue::detail::load_shared_a<Width>(as[slot] + k * S::stride_a + r, av + i);
            }
            #pragma unroll
            for (int j = 0; j < RN; ++j)
                bv[j] = bs[slot][k * S::N + c0 + col_offset(j)];
        };
        load_fragment(0, a_fragments[0], b_fragments[0]);
        #pragma unroll
        for (int k = 0; k < S::K; ++k) {
            const int current = k & 1;
            if (k + 1 < S::K)
                load_fragment(k + 1, a_fragments[current ^ 1], b_fragments[current ^ 1]);
            const float* av = a_fragments[current];
            const float* bv = b_fragments[current];
            #pragma unroll
            for (int i = 0; i < RM; ++i) {
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    accum[i][j] = fmaf(av[i], bv[j], accum[i][j]);
            }
        }
        if (next) gemm14_epilogue::detail::wait_stage();
        slot ^= 1;
    }

    float* out = p.c;
    if constexpr (Split)
        out = p.workspace + size_t(blockIdx.y) * p.m * p.n;

    // Only use SMEM-staged vectorized epilogue when vector_c is true AND BN >= 32;
    // when N is unaligned or BN <= 16, direct register store avoids 2 barriers + div/mod loop!
    if (vector_c && S::N >= 32) {
        gemm14_epilogue::detail::run_epilogue<S, Split, SourceNeeded>(
            p, storage, out, tiles_m, tiles_n, true, c0, accum);
    } else {
        #pragma unroll
        for (int i = 0; i < RM; ++i) {
            const size_t r = row + r0 + row_offset(i);
            #pragma unroll
            for (int j = 0; j < RN; ++j) {
                const size_t c = col + c0 + col_offset(j);
                if (full_tile || (r < size_t(p.m) && c < size_t(p.n))) {
                    float* dst = out + r * p.n + c;
                    if constexpr (Split) *dst = accum[i][j];
                    else gemm14_epilogue::detail::store(dst, accum[i][j], p.alpha, p.beta);
                }
            }
        }
    }
}

template<class S>
void launch_occ_fixed(int m, int n, int k, const float* a, const float* b, float* c, float* ws, int parts) {
    Problem p{m, n, k, a, b, c, ws, 1.0f, 0.0f};
    const unsigned mt = gemm14_epilogue::detail::blocks(m, S::M);
    const unsigned nt = gemm14_epilogue::detail::blocks(n, S::N);
    const size_t count = size_t(m) * n;
    const bool va = (k & 3) == 0;
    const bool vb = (n & 3) == 0;
    const bool vc = (n & 3) == 0;
    const dim3 grid(mt * nt, parts);
    constexpr int smem = sizeof(float) * S::mainloop_smem_floats;
    if (parts == 1) {
        if constexpr (smem > 48 * 1024)
            cudaFuncSetAttribute(tiled_occ_fixed<S, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        tiled_occ_fixed<S, false, false><<<grid, S::threads, smem>>>(p, mt, nt, va, vb, vc);
    } else {
        if constexpr (smem > 48 * 1024)
            cudaFuncSetAttribute(tiled_occ_fixed<S, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        tiled_occ_fixed<S, true, false><<<grid, S::threads, smem>>>(p, mt, nt, va, vb, vc);
        if ((count & 3) == 0) {
            size_t vc_cnt = count / 4;
            if (parts >= 32)
                gemm14_epilogue::detail::reduce_vec4<8><<<gemm14_epilogue::detail::blocks(vc_cnt, 32), dim3(32, 8)>>>(p, vc_cnt, parts);
            else
                gemm14_epilogue::detail::reduce_vec4<1><<<gemm14_epilogue::detail::blocks(vc_cnt, 256), 256>>>(p, vc_cnt, parts);
        } else {
            if (parts >= 32)
                gemm14_epilogue::detail::reduce<8><<<gemm14_epilogue::detail::blocks(count, 32), dim3(32, 8)>>>(p, count, parts);
            else
                gemm14_epilogue::detail::reduce<1><<<gemm14_epilogue::detail::blocks(count, 256), 256>>>(p, count, parts);
        }
    }
}

} // namespace epi_occ_fix

// ============================================================================
// AB Variant 2: WS Ping-Pong Controlled Probes:
//   (A) SmemCarveoutProbe: exact same kernel as ws_pingpong<64,128>, launched with
//       93,888 B dynamic SMEM (matching epilogue_ws_pingpong) vs 75,328 B (ws_pingpong)
//       to isolate pure L1 cache carveout degradation!
//   (B) SwizzleGroup8 & Decoupled Boundary Probe: tests 8-M-tile swizzle (512 rows,
//       matching baseline Tile 7's 4x128=512 rows) AND decoupled full_m / full_n
//       boundary checks (fixing M=35 where row=32 forced B into #pragma unroll 1!).
// ============================================================================
namespace wspp_probes {

using namespace gemm14_ws_pingpong::detail;

template<class S>
void launch_wspp_custom_smem(int m, int n, int k, const float* a, const float* b, float* c, int custom_smem_bytes) {
    Problem p{m, n, k, a, b, c, nullptr, 1.0f, 0.0f};
    const unsigned mt = blocks(m, S::M), nt = blocks(n, S::N);
    const size_t total_work = size_t(mt) * nt;
    const unsigned grid_x = static_cast<unsigned>(std::min<size_t>(total_work, cached_sm_count() * S::ctas_per_sm));
    check(cudaFuncSetAttribute(ws_pingpong_kernel<S, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, custom_smem_bytes), "setAttr");
    ws_pingpong_kernel<S, false><<<grid_x, S::cta_threads, custom_smem_bytes>>>(
        p, mt, nt, 1u, (k & 3) == 0, (n & 3) == 0);
}

template<class S, bool Split, unsigned GroupM>
__global__ __launch_bounds__(S::cta_threads, S::ctas_per_sm) void ws_pingpong_decoupled_kernel(
    Problem p, unsigned tiles_m, unsigned tiles_n, unsigned parts,
    bool vector_a, bool vector_b) {
    extern __shared__ __align__(128) unsigned char smem_raw[];
    float* pipe0_base = reinterpret_cast<float*>(smem_raw);
    float* pipe1_base = pipe0_base + S::pipe_floats;
    const size_t bar_offset = ((size_t(2) * S::pipe_floats * sizeof(float) + 15) & ~size_t(15));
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

    const size_t total_work = size_t(tiles_m) * tiles_n * parts;
    const unsigned k_tiles = (unsigned(p.k) + S::K - 1) / S::K;
    const bool paired = total_work >= size_t(2) * gridDim.x;

    auto get_work_id = [&](unsigned local_idx) -> size_t {
        if (paired) return (size_t(local_idx >> 1) * gridDim.x + blockIdx.x) * 2 + (local_idx & 1u);
        return size_t(local_idx) * gridDim.x + blockIdx.x;
    };

    auto decode_grouped = [&](size_t work_id) -> WorkDesc {
        const size_t tiles_mn = size_t(tiles_m) * tiles_n;
        const unsigned split_id = Split ? static_cast<unsigned>(work_id / tiles_mn) : 0u;
        const unsigned tile_id = Split ? static_cast<unsigned>(work_id % tiles_mn) : static_cast<unsigned>(work_id);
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
    };

    const int wg_id = threadIdx.x / S::wg_threads;
    const int wg_tid = threadIdx.x % S::wg_threads;

    if (wg_id == 0) {
        wg_reg_dec<S::prod_regs>();
        PipeState<S::stages> pstate0{0, 1u}, pstate1{0, 1u};
        #pragma unroll 1
        for (unsigned pair_iter = 0; ; ++pair_iter) {
            const size_t wid0 = get_work_id(2u * pair_iter);
            if (wid0 >= total_work) break;
            const WorkDesc w0 = decode_grouped(wid0);
            const size_t wid1 = get_work_id(2u * pair_iter + 1u);
            const bool has1 = (wid1 < total_work);
            const WorkDesc w1 = has1 ? decode_grouped(wid1) : WorkDesc{};
            const unsigned lead = has1 ? (w0.k_steps < unsigned(S::stages) ? w0.k_steps : unsigned(S::stages)) : w0.k_steps;
            const unsigned total_pushes = w0.k_steps + (has1 ? w1.k_steps : 0u);
            unsigned s0 = 0u, s1 = 0u;

            #pragma unroll 1
            for (unsigned step = 0; step < total_pushes; ++step) {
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

                const int slot = st.stage;
                mbar_wait(&empty_b[slot], st.phase);
                float* as_slot = pipe_base + size_t(slot) * S::stage_floats;
                float* bs_slot = as_slot + S::stage_a_floats;

                // DECOUPLED M/N/K interior checks:
                // Even when row_u + S::M > p.m (e.g., M=35!), B can still use the unrolled fast path!
                const bool k_in = (k0 + S::K <= w.end_u);
                const bool b_in = k_in && (w.col_u + S::N <= unsigned(p.n));
                const bool a_in = k_in && (w.row_u + S::M <= unsigned(p.m));

                if (b_in) {
                    if (vector_b) producer_stage_b_fast4<S>(p, bs_slot, w.col_u, k0, wg_tid);
                    else producer_stage_b_fast1<S>(p, bs_slot, w.col_u, k0, wg_tid);
                } else {
                    if (vector_b) producer_stage_b<S, 4>(p, bs_slot, w.col_u, k0, w.end_u, false, wg_tid);
                    else producer_stage_b<S, 1>(p, bs_slot, w.col_u, k0, w.end_u, false, wg_tid);
                }
                cp_async_mbar_arrive(&full_b[slot]);

                if (a_in) {
                    if (vector_a) producer_stage_a_fast4<S>(p, as_slot, w.row_u, k0, wg_tid);
                    else producer_stage_a<S, 1>(p, as_slot, w.row_u, k0, w.end_u, true, wg_tid);
                } else {
                    if (vector_a) producer_stage_a<S, 4>(p, as_slot, w.row_u, k0, w.end_u, false, wg_tid);
                    else producer_stage_a<S, 1>(p, as_slot, w.row_u, k0, w.end_u, false, wg_tid);
                }
                mbar_arrive(&full_b[slot]);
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

        const int warp = wg_tid / 32, lane = wg_tid % 32;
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
            const WorkDesc w = decode_grouped(work_id);
            float accum[RM][RN] = {};
            consumer_mainloop<S>(my_pipe, my_full, my_empty, cons_state, w.k_steps, r0, c0, accum);
            epi_order.wait();
            float* out = Split ? (p.workspace + size_t(w.split_id) * p.m * p.n) : p.c;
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
            epi_order.arrive();
        }
    }
}

template<class S, unsigned GroupM>
void launch_wspp_decoupled(int m, int n, int k, const float* a, const float* b, float* c, float* ws, int parts) {
    Problem p{m, n, k, a, b, c, ws, 1.0f, 0.0f};
    const unsigned mt = blocks(m, S::M), nt = blocks(n, S::N);
    const size_t count = size_t(m) * n;
    const size_t total_work = size_t(mt) * nt * parts;
    const unsigned grid_x = static_cast<unsigned>(std::min<size_t>(total_work, cached_sm_count() * S::ctas_per_sm));
    constexpr size_t bar_offset = ((size_t(2) * S::pipe_floats * sizeof(float) + 15) & ~size_t(15));
    constexpr int smem = static_cast<int>(bar_offset + (4 * S::stages + 2) * sizeof(uint64_t));
    if (parts == 1) {
        if constexpr (smem > 48 * 1024)
            cudaFuncSetAttribute(ws_pingpong_decoupled_kernel<S, false, GroupM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        ws_pingpong_decoupled_kernel<S, false, GroupM><<<grid_x, S::cta_threads, smem>>>(
            p, mt, nt, 1u, (k & 3) == 0, (n & 3) == 0);
    } else {
        if constexpr (smem > 48 * 1024)
            cudaFuncSetAttribute(ws_pingpong_decoupled_kernel<S, true, GroupM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        ws_pingpong_decoupled_kernel<S, true, GroupM><<<grid_x, S::cta_threads, smem>>>(
            p, mt, nt, unsigned(parts), (k & 3) == 0, (n & 3) == 0);
        reduce<1><<<blocks(count, 256), 256>>>(p, count, parts);
    }
}

} // namespace wspp_probes

// Interleaved median timing helper to eliminate GPU Boost drift between compared methods
template<size_t K>
std::array<double, K> bench_interleaved(const std::array<std::function<void()>, K>& fns, int reps, int rounds = 7) {
    cudaEvent_t ev0, ev1;
    check(cudaEventCreate(&ev0));
    check(cudaEventCreate(&ev1));
    for (size_t m = 0; m < K; ++m) {
        for (int w = 0; w < 3; ++w) fns[m]();
    }
    check(cudaDeviceSynchronize());

    std::vector<std::vector<double>> samples(K, std::vector<double>(rounds));
    for (int r = 0; r < rounds; ++r) {
        for (size_t off = 0; off < K; ++off) {
            size_t m = (r + off) % K;
            check(cudaEventRecord(ev0));
            for (int i = 0; i < reps; ++i) fns[m]();
            check(cudaEventRecord(ev1));
            check(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            check(cudaEventElapsedTime(&ms, ev0, ev1));
            samples[m][r] = double(ms) / reps;
        }
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);

    std::array<double, K> med{};
    for (size_t m = 0; m < K; ++m) {
        std::sort(samples[m].begin(), samples[m].end());
        med[m] = samples[m][rounds / 2];
    }
    return med;
}

template<class KernelPtr>
int query_occ(KernelPtr fn, int threads, int smem_bytes) {
    if (smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    }
    int blocks = 0;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, threads, smem_bytes), "occ");
    return blocks;
}

void dump_occupancy_table(std::ostream& out) {
    out << "=== [Exp 1A] Hardware Runtime Occupancy Query (RTX 5060 Laptop SM 12.0) ===\n";
    out << "Tile | Base Tile (thr, smem) -> CTAs/SM (math warps) | Epi Tile -> CTAs/SM (math warps) | WSPP Tile -> CTAs/SM (math/total warps) | Both Tile -> CTAs/SM (math/total warps)\n";

    auto row = [&](int id, auto s_base, auto s_epi, auto s_wspp, auto s_both, bool split) {
        using SB = decltype(s_base);
        using SE = decltype(s_epi);
        using SW = decltype(s_wspp);
        using SBo = decltype(s_both);

        constexpr int smem_b = 2 * sizeof(float) * (SB::K * SB::stride_a + SB::K * SB::N);
        constexpr int smem_e = sizeof(float) * SE::mainloop_smem_floats;
        constexpr size_t bar_w = ((size_t(2) * SW::pipe_floats * sizeof(float) + 15) & ~size_t(15));
        constexpr int smem_w = static_cast<int>(bar_w + (4 * SW::stages + 2) * sizeof(uint64_t));
        constexpr size_t epi_off = ((size_t(2) * SBo::pipe_floats * sizeof(float) + 127) & ~size_t(127));
        constexpr size_t bar_bo = ((epi_off + size_t(SBo::epi_smem_floats) * sizeof(float) + 15) & ~size_t(15));
        constexpr int smem_bo = static_cast<int>(bar_bo + (4 * SBo::stages + 2) * sizeof(uint64_t));

        int ob = split ? query_occ(gemm14_combined_optimizations::detail::tiled<SB, true>, SB::threads, smem_b)
                       : query_occ(gemm14_combined_optimizations::detail::tiled<SB, false>, SB::threads, smem_b);
        int oe = split ? query_occ(gemm14_epilogue::detail::tiled<SE, true, false>, SE::threads, smem_e)
                       : query_occ(gemm14_epilogue::detail::tiled<SE, false, false>, SE::threads, smem_e);
        int ow = split ? query_occ(gemm14_ws_pingpong::detail::ws_pingpong_kernel<SW, true>, SW::cta_threads, smem_w)
                       : query_occ(gemm14_ws_pingpong::detail::ws_pingpong_kernel<SW, false>, SW::cta_threads, smem_w);
        int obo = split ? query_occ(gemm14_epilogue_ws_pingpong::detail::epilogue_ws_pingpong_kernel<SBo, true, false>, SBo::cta_threads, smem_bo)
                        : query_occ(gemm14_epilogue_ws_pingpong::detail::epilogue_ws_pingpong_kernel<SBo, false, false>, SBo::cta_threads, smem_bo);

        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "T%-2d (%s) | %3dx%-3d (%3dt, %4.1fKB) -> %d CTA (%2d mw) | %4.1fKB -> %d CTA (%2d mw) | %3dx%-3d (%4.1fKB) -> %d CTA (%2d/%2d w) | %4.1fKB -> %d CTA (%2d/%2d w)\n",
            id, split ? "Split" : "NoSpl",
            SB::M, SB::N, SB::threads, smem_b / 1024.0, ob, ob * (SB::threads / 32),
            smem_e / 1024.0, oe, oe * (SE::threads / 32),
            SW::M, SW::N, smem_w / 1024.0, ow, ow * 8, ow * 12,
            smem_bo / 1024.0, obo, obo * 8, obo * 12);
        out << buf;
    };

    row(0, gemm14_combined_optimizations::detail::Shape<128,128,32,64,16,8>{},
           gemm14_epilogue::detail::Shape<128,128,32,64,16,8>{},
           gemm14_ws_pingpong::detail::Shape<64,128,32,64,16,3,1,72,168>{},
           gemm14_epilogue_ws_pingpong::detail::Shape<64,128,32,64,16,3,4,1,72,168>{}, false);
    row(1, gemm14_combined_optimizations::detail::Shape<128,64,32,32,16,8>{},
           gemm14_epilogue::detail::Shape<128,64,32,32,16,8>{},
           gemm14_ws_pingpong::detail::Shape<128,64,64,32,16,3,1,72,168>{},
           gemm14_epilogue_ws_pingpong::detail::Shape<128,64,64,32,16,3,2,1,72,168>{}, true);
    row(2, gemm14_combined_optimizations::detail::Shape<64,128,32,32,16,8>{},
           gemm14_epilogue::detail::Shape<64,128,32,32,16,8>{},
           gemm14_ws_pingpong::detail::Shape<64,128,32,64,16,3,1,72,168>{},
           gemm14_epilogue_ws_pingpong::detail::Shape<64,128,32,64,16,3,4,1,72,168>{}, true);
    row(4, gemm14_combined_optimizations::detail::Shape<32,64,16,32,16,8>{},
           gemm14_epilogue::detail::Shape<32,64,16,32,16,8>{},
           gemm14_ws_pingpong::detail::Shape<32,64,16,32,16,2,2,64,88>{},
           gemm14_epilogue_ws_pingpong::detail::Shape<32,64,16,32,16,2,4,2,64,88>{}, true);
    row(5, gemm14_combined_optimizations::detail::Shape<64,32,32,16,16,4>{},
           gemm14_epilogue::detail::Shape<64,32,32,16,16,4>{},
           gemm14_ws_pingpong::detail::Shape<64,32,32,16,16,2,2,64,88>{},
           gemm14_epilogue_ws_pingpong::detail::Shape<64,32,32,16,16,2,4,2,64,88>{}, true);
    row(7, gemm14_combined_optimizations::detail::Shape<128,256,32,64,16,8>{},
           gemm14_epilogue::detail::Shape<128,256,32,64,16,8>{},
           gemm14_ws_pingpong::detail::Shape<64,128,32,64,16,3,1,72,168>{},
           gemm14_epilogue_ws_pingpong::detail::Shape<64,128,32,64,16,3,4,1,72,168>{}, false);
    row(8, gemm14_combined_optimizations::detail::Shape<32,8,8,8,32,8>{},
           gemm14_epilogue::detail::Shape<32,8,8,8,32,8>{},
           gemm14_ws_pingpong::detail::Shape<32,8,8,8,32,2,2,64,88>{},
           gemm14_epilogue_ws_pingpong::detail::Shape<32,8,8,8,32,2,2,2,64,88>{}, true);
    row(9, gemm14_combined_optimizations::detail::Shape<32,16,8,16,32,8>{},
           gemm14_epilogue::detail::Shape<32,16,8,16,32,8>{},
           gemm14_ws_pingpong::detail::Shape<32,16,8,16,32,2,2,64,88>{},
           gemm14_epilogue_ws_pingpong::detail::Shape<32,16,8,16,32,2,2,2,64,88>{}, true);
    row(10, gemm14_combined_optimizations::detail::Shape<64,16,16,16,32,8>{},
            gemm14_epilogue::detail::Shape<64,16,16,16,32,8>{},
            gemm14_ws_pingpong::detail::Shape<64,16,16,16,32,2,2,64,88>{},
            gemm14_epilogue_ws_pingpong::detail::Shape<64,16,16,16,32,2,4,2,64,88>{}, true);
}

} // namespace verify_ab

int main() {
    using namespace verify_ab;
    std::ofstream report("verification_results.txt");
    auto tee = [&](const std::string& s) {
        std::cout << s << std::flush;
        report << s << std::flush;
    };

    std::ostringstream oss;
    dump_occupancy_table(oss);
    tee(oss.str());

    // Allocate reusable buffers large enough for up to 7680x24000x2560
    const size_t max_a = size_t(7680) * 2560;
    const size_t max_b = size_t(2560) * 24000;
    const size_t max_c = size_t(7680) * 24000;
    const size_t max_ws = size_t(8448) * 128 * 8;
    DevBuf da(max_a), db(max_b), dc(max_c), dws(max_ws);
    check(cudaMemset(da.p, 0, max_a * sizeof(float)));
    check(cudaMemset(db.p, 0, max_b * sizeof(float)));
    check(cudaMemset(dc.p, 0, max_c * sizeof(float)));

    // ------------------------------------------------------------------------
    // Exp 1B: Verify Epilogue Occupancy Fix & Smart Bypass on Tiles 4, 5, 8, 10
    // ------------------------------------------------------------------------
    tee("\n=== [Exp 1B] Epilogue Launch-Bounds Occupancy & Unaligned/Tiny-N Bypass Verification ===\n");
    struct T1Case { int m, n, k, tile, parts, reps; };
    std::vector<T1Case> t1_cases = {
        {35, 1500, 2048, 4, 4, 80},
        {35, 8457, 2048, 4, 4, 30},
        {2560, 32, 2560, 5, 4, 60},
        {3072, 32, 1024, 5, 4, 80},
        {4608, 4, 1536, 8, 8, 100},
        {4608, 2, 1536, 8, 8, 100},
        {3072, 16, 1024, 10, 8, 80},
    };
    for (auto tc : t1_cases) {
        size_t wbytes = gemm14_combined_optimizations::workspace_bytes(tc.m, tc.n, tc.k, {tc.tile, tc.parts});
        auto f_base = [&]() {
            gemm14_combined_optimizations::launch(tc.m, tc.n, tc.k, 1.0f, da.p, db.p, 0.0f, dc.p, dws.p, wbytes, {tc.tile, tc.parts});
        };
        auto f_epi = [&]() {
            gemm14_epilogue::launch(tc.m, tc.n, tc.k, 1.0f, da.p, db.p, 0.0f, dc.p, dws.p, wbytes, {tc.tile, tc.parts});
        };
        auto f_fix = [&]() {
            if (tc.tile == 4)
                epi_occ_fix::launch_occ_fixed<epi_occ_fix::Shape<32,64,16,32,16,8,5>>(tc.m, tc.n, tc.k, da.p, db.p, dc.p, dws.p, tc.parts);
            else if (tc.tile == 5)
                epi_occ_fix::launch_occ_fixed<epi_occ_fix::Shape<64,32,32,16,16,4,4>>(tc.m, tc.n, tc.k, da.p, db.p, dc.p, dws.p, tc.parts);
            else if (tc.tile == 8)
                epi_occ_fix::launch_occ_fixed<epi_occ_fix::Shape<32,8,8,8,32,8,5>>(tc.m, tc.n, tc.k, da.p, db.p, dc.p, dws.p, tc.parts);
            else if (tc.tile == 10)
                epi_occ_fix::launch_occ_fixed<epi_occ_fix::Shape<64,16,16,16,32,8,3>>(tc.m, tc.n, tc.k, da.p, db.p, dc.p, dws.p, tc.parts);
        };
        auto med = bench_interleaved<3>({f_base, f_epi, f_fix}, tc.reps);
        double flops = 2.0 * tc.m * tc.n * tc.k;
        double gb = flops / (med[0] * 1e6), ge = flops / (med[1] * 1e6), gf = flops / (med[2] * 1e6);
        char line[256];
        std::snprintf(line, sizeof(line),
            "  %4dx%4dx%4d (T%-2d p=%d) | base=%7.1f | orig_epi=%7.1f (%5.3fx) | occ_fixed_epi=%7.1f (%5.3fx)\n",
            tc.m, tc.n, tc.k, tc.tile, tc.parts, gb, ge, ge / gb, gf, gf / gb);
        tee(line);
    }

    // ------------------------------------------------------------------------
    // Exp 2: Decoupled M/N Boundary & Group-8 Swizzle on WS Ping-Pong
    // ------------------------------------------------------------------------
    tee("\n=== [Exp 2] WS Ping-Pong Decoupled M/N Boundary (M=35) & 512-Row Swizzle (GroupM=8) ===\n");
    {
        using S4 = gemm14_ws_pingpong::detail::Shape<32,64,16,32,16,2,2,64,88>;
        for (auto [m, n, k, reps] : std::vector<std::tuple<int,int,int,int>>{
                {35, 1500, 2048, 80}, {35, 8457, 2048, 30}, {35, 8457, 4096, 20}}) {
            size_t wbytes = gemm14_combined_optimizations::workspace_bytes(m, n, k, {4, 4});
            auto f_base = [&]() { gemm14_combined_optimizations::launch(m, n, k, 1.0f, da.p, db.p, 0.0f, dc.p, dws.p, wbytes, {4, 4}); };
            auto f_wspp = [&]() { gemm14_ws_pingpong::launch(m, n, k, 1.0f, da.p, db.p, 0.0f, dc.p, dws.p, wbytes, {4, 4}); };
            auto f_dec  = [&]() { wspp_probes::launch_wspp_decoupled<S4, 4>(m, n, k, da.p, db.p, dc.p, dws.p, 4); };
            auto med = bench_interleaved<3>({f_base, f_wspp, f_dec}, reps);
            double flops = 2.0 * m * n * k;
            char line[256];
            std::snprintf(line, sizeof(line),
                "  M=35 Boundary %4dx%4dx%4d | base=%7.1f | orig_wspp=%7.1f (%5.3fx) | decoupled_b_wspp=%7.1f (%5.3fx, +%4.1f%% over wspp)\n",
                m, n, k, flops/(med[0]*1e6), flops/(med[1]*1e6), med[0]/med[1],
                flops/(med[2]*1e6), med[0]/med[2], 100.0*(med[1]/med[2] - 1.0));
            tee(line);
        }

        using S7 = gemm14_ws_pingpong::detail::Shape<64,128,32,64,16,3,1,72,168>;
        for (auto [m, n, k, reps] : std::vector<std::tuple<int,int,int,int>>{
                {2048, 7000, 2048, 12}, {3072, 24000, 1024, 8}, {6144, 24000, 2048, 4}, {7680, 24000, 2560, 3}}) {
            auto f_base = [&]() { gemm14_combined_optimizations::launch(m, n, k, 1.0f, da.p, db.p, 0.0f, dc.p, nullptr, 0, {7, 1}); };
            auto f_w4   = [&]() { gemm14_ws_pingpong::launch(m, n, k, 1.0f, da.p, db.p, 0.0f, dc.p, nullptr, 0, {7, 1}); };
            auto f_w8   = [&]() { wspp_probes::launch_wspp_decoupled<S7, 8>(m, n, k, da.p, db.p, dc.p, nullptr, 1); };
            auto med = bench_interleaved<3>({f_base, f_w4, f_w8}, reps, 5);
            double flops = 2.0 * m * n * k;
            char line[256];
            std::snprintf(line, sizeof(line),
                "  L2 Swizzle    %4dx%5dx%4d | base(128x256,512r)=%7.1f | wspp(64x128,256r)=%7.1f (%5.3fx) | wspp_512r=%7.1f (%5.3fx)\n",
                m, n, k, flops/(med[0]*1e6), flops/(med[1]*1e6), med[0]/med[1], flops/(med[2]*1e6), med[0]/med[2]);
            tee(line);
        }
    }

    // ------------------------------------------------------------------------
    // Exp 3: Pure SMEM/L1 Cache Carveout Isolation (73.5 KB vs 91.6 KB SMEM)
    // ------------------------------------------------------------------------
    tee("\n=== [Exp 3] Pure SMEM/L1 Cache Carveout Isolation on ws_pingpong<64,128> ===\n");
    {
        using S0 = gemm14_ws_pingpong::detail::Shape<64,128,32,64,16,3,1,72,168>;
        constexpr size_t bar_w = ((size_t(2) * S0::pipe_floats * sizeof(float) + 15) & ~size_t(15));
        constexpr int smem_73k = static_cast<int>(bar_w + (4 * S0::stages + 2) * sizeof(uint64_t)); // 75,376 B
        constexpr int smem_92k = 93936; // Matches epilogue_ws_pingpong SMEM (73.5KB + 18KB epi_smem)

        for (auto [m, n, k, tid, reps] : std::vector<std::tuple<int,int,int,int,int>>{
                {1024, 6000, 2560, 0, 12},
                {5124, 1500, 2560, 0, 12},
                {2560, 7000, 2560, 7, 8},
                {4224, 1500, 176,  0, 50},
                {3072, 1500, 128,  0, 60}}) {
            auto f_w73  = [&]() { wspp_probes::launch_wspp_custom_smem<S0>(m, n, k, da.p, db.p, dc.p, smem_73k); };
            auto f_w92  = [&]() { wspp_probes::launch_wspp_custom_smem<S0>(m, n, k, da.p, db.p, dc.p, smem_92k); };
            auto f_both = [&]() { gemm14_epilogue_ws_pingpong::launch(m, n, k, 1.0f, da.p, db.p, 0.0f, dc.p, nullptr, 0, {tid, 1}); };
            auto med = bench_interleaved<3>({f_w73, f_w92, f_both}, reps);
            double flops = 2.0 * m * n * k;
            char line[256];
            std::snprintf(line, sizeof(line),
                "  %4dx%4dx%4d | wspp@73.6KB=%7.1f | wspp@91.7KB(dummy)=%7.1f (%+5.2f%%) | both@91.7KB(STG.128)=%7.1f (%+5.2f%% vs wspp73)\n",
                m, n, k, flops/(med[0]*1e6), flops/(med[1]*1e6), 100.0*(med[0]/med[1]-1.0),
                flops/(med[2]*1e6), 100.0*(med[0]/med[2]-1.0));
            tee(line);
        }
    }

    // ------------------------------------------------------------------------
    // Exp 4: Controlled Wave-Quantization Sweep on Tile 0 (Varying M at fixed N=1536, K=1536)
    // ------------------------------------------------------------------------
    tee("\n=== [Exp 4] Controlled Wave-Quantization Sweep (N=1536, K=1536, Tile 0) ===\n");
    for (int m : {256, 384, 512, 640, 768, 896, 1024, 1280, 1408}) {
        const int n = 1536, k = 1536;
        const int w_work = ((m + 63) / 64) * ((n + 127) / 128);
        const double pairs_per_cta = w_work / 52.0;
        const int waves = (w_work + 51) / 52;
        const double wave_eff = 100.0 * double(w_work) / (waves * 52);

        auto f_base = [&]() { gemm14_combined_optimizations::launch(m, n, k, 1.0f, da.p, db.p, 0.0f, dc.p, nullptr, 0, {0, 1}); };
        auto f_epi  = [&]() { gemm14_epilogue::launch(m, n, k, 1.0f, da.p, db.p, 0.0f, dc.p, nullptr, 0, {0, 1}); };
        auto f_wspp = [&]() { gemm14_ws_pingpong::launch(m, n, k, 1.0f, da.p, db.p, 0.0f, dc.p, nullptr, 0, {0, 1}); };
        auto f_both = [&]() { gemm14_epilogue_ws_pingpong::launch(m, n, k, 1.0f, da.p, db.p, 0.0f, dc.p, nullptr, 0, {0, 1}); };
        auto med = bench_interleaved<4>({f_base, f_epi, f_wspp, f_both}, 25, 5);
        double flops = 2.0 * m * n * k;
        char line[300];
        std::snprintf(line, sizeof(line),
            "  M=%4d (w_work=%3d, pairs/CTA=%4.2f, pair_wave_eff=%5.1f%%) | base=%7.1f | epi=%5.3fx | wspp=%5.3fx | both=%5.3fx\n",
            m, w_work, pairs_per_cta, wave_eff, flops/(med[0]*1e6), med[0]/med[1], med[0]/med[2], med[0]/med[3]);
        tee(line);
    }

    // ------------------------------------------------------------------------
    // Exp 5: Split-K Synergy Decomposition (Mainloop vs Reduction Kernel Vec4)
    // ------------------------------------------------------------------------
    tee("\n=== [Exp 5] Split-K Synergy Decomposition (Mainloop + Workspace STG.128 + reduce_vec4) ===\n");
    for (auto [m, n, k, tid, parts, reps] : std::vector<std::tuple<int,int,int,int,int,int>>{
            {3072, 128, 1024, 2, 4, 50},
            {2048,  16, 2048, 10, 8, 80},
            {4608,  16, 1536, 10, 4, 80},
            {3072,  64, 1024, 1, 4, 60},
            {1024,  32,  512, 5, 4, 100}}) {
        size_t wbytes = gemm14_combined_optimizations::workspace_bytes(m, n, k, {tid, parts});
        auto f_base = [&]() { gemm14_combined_optimizations::launch(m, n, k, 1.0f, da.p, db.p, 0.0f, dc.p, dws.p, wbytes, {tid, parts}); };
        auto f_epi  = [&]() { gemm14_epilogue::launch(m, n, k, 1.0f, da.p, db.p, 0.0f, dc.p, dws.p, wbytes, {tid, parts}); };
        auto f_wspp = [&]() { gemm14_ws_pingpong::launch(m, n, k, 1.0f, da.p, db.p, 0.0f, dc.p, dws.p, wbytes, {tid, parts}); };
        auto f_both = [&]() { gemm14_epilogue_ws_pingpong::launch(m, n, k, 1.0f, da.p, db.p, 0.0f, dc.p, dws.p, wbytes, {tid, parts}); };
        auto med = bench_interleaved<4>({f_base, f_epi, f_wspp, f_both}, reps, 7);
        double flops = 2.0 * m * n * k;
        char line[300];
        std::snprintf(line, sizeof(line),
            "  %4dx%3dx%4d (T%-2d p=%d) | base=%7.1f | epi=%5.3fx | wspp=%5.3fx | both=%5.3fx (expected_mult=%5.3fx)\n",
            m, n, k, tid, parts, flops/(med[0]*1e6), med[0]/med[1], med[0]/med[2], med[0]/med[3],
            (med[0]/med[1])*(med[0]/med[2]));
        tee(line);
    }

    return 0;
}
