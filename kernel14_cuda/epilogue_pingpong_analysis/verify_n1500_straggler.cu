// Direct verification of the N % 128 != 0 Persistent Straggler Mechanism in Q1 ("Only Epilogue Wins")
// Tests why 512x1500x1536, 1024x700x512, 1024x3000x2048, 512x6000x1536 dropped in ws_pingpong
// while 512x1536x1536 gained +7.2%!

#include "../epilogue_and_pingpong/gemm.cuh"
#include "../epilogue_and_pingpong/gemm_epilogue.cuh"
#include "../epilogue_and_pingpong/gemm_ws_pingpong.cuh"
#include "../epilogue_and_pingpong/gemm_epilogue_ws_pingpong.cuh"

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <vector>

namespace straggler_fix {

using namespace gemm14_ws_pingpong::detail;

// Unrolled boundary stage_b (matching baseline's #pragma unroll instead of #pragma unroll 1!)
template<class S, int Width>
__device__ __forceinline__ void producer_stage_b_unrolled(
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

template<class S>
__global__ __launch_bounds__(S::cta_threads, S::ctas_per_sm) void wspp_nostraggler_kernel(
    Problem p, unsigned tiles_m, unsigned tiles_n, bool vector_a, bool vector_b,
    unsigned long long* cta_cycles) {
    extern __shared__ __align__(128) unsigned char smem_raw[];
    unsigned long long t_start = clock64();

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

    const size_t total_work = size_t(tiles_m) * tiles_n;
    const unsigned k_tiles = (unsigned(p.k) + S::K - 1) / S::K;
    const bool paired = total_work >= size_t(2) * gridDim.x;
    auto get_work_id = [&](unsigned local_idx) -> size_t {
        if (paired) return (size_t(local_idx >> 1) * gridDim.x + blockIdx.x) * 2 + (local_idx & 1u);
        return size_t(local_idx) * gridDim.x + blockIdx.x;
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
            const WorkDesc w0 = decode_work<S, false>(p, wid0, tiles_m, tiles_n, 1u, k_tiles);
            const size_t wid1 = get_work_id(2u * pair_iter + 1u);
            const bool has1 = (wid1 < total_work);
            const WorkDesc w1 = has1 ? decode_work<S, false>(p, wid1, tiles_m, tiles_n, 1u, k_tiles) : WorkDesc{};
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

                const bool k_in = (k0 + S::K <= w.end_u);
                const bool b_in = k_in && (w.col_u + S::N <= unsigned(p.n));
                const bool a_in = k_in && (w.row_u + S::M <= unsigned(p.m));

                if (b_in) {
                    if (vector_b) producer_stage_b_fast4<S>(p, bs_slot, w.col_u, k0, wg_tid);
                    else producer_stage_b_fast1<S>(p, bs_slot, w.col_u, k0, wg_tid);
                } else {
                    if (vector_b) producer_stage_b_unrolled<S, 4>(p, bs_slot, w.col_u, k0, w.end_u, false, wg_tid);
                    else producer_stage_b_unrolled<S, 1>(p, bs_slot, w.col_u, k0, w.end_u, false, wg_tid);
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
            const WorkDesc w = decode_work<S, false>(p, work_id, tiles_m, tiles_n, 1u, k_tiles);
            float accum[RM][RN] = {};
            consumer_mainloop<S>(my_pipe, my_full, my_empty, cons_state, k_tiles, r0, c0, accum);
            epi_order.wait();
            #pragma unroll
            for (int i = 0; i < RM; ++i) {
                const size_t r = size_t(w.row_u) + r0 + row_offset(i);
                #pragma unroll
                for (int j = 0; j < RN; ++j) {
                    const size_t c = size_t(w.col_u) + c0 + col_offset(j);
                    if (w.full_tile || (r < size_t(p.m) && c < size_t(p.n))) {
                        store(p.c + r * p.n + c, accum[i][j], p.alpha, p.beta);
                    }
                }
            }
            epi_order.arrive();
        }
    }
    __syncthreads();
    if (cta_cycles && threadIdx.x == 0) cta_cycles[blockIdx.x] = clock64() - t_start;
}

} // namespace straggler_fix

int main() {
    using S0 = gemm14_ws_pingpong::detail::Shape<64,128,32,64,16,3,1,72,168>;
    constexpr size_t bar_w = ((size_t(2) * S0::pipe_floats * sizeof(float) + 15) & ~size_t(15));
    constexpr int smem = static_cast<int>(bar_w + (4 * S0::stages + 2) * sizeof(uint64_t));
    cudaFuncSetAttribute(straggler_fix::wspp_nostraggler_kernel<S0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);

    float *da, *db, *dc;
    cudaMalloc(&da, size_t(2048) * 2816 * sizeof(float));
    cudaMalloc(&db, size_t(2816) * 6144 * sizeof(float));
    cudaMalloc(&dc, size_t(2048) * 6144 * sizeof(float));
    cudaMemset(da, 0, size_t(2048) * 2816 * sizeof(float));
    cudaMemset(db, 0, size_t(2816) * 6144 * sizeof(float));

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    auto bench4 = [&](int m, int n, int k, int reps) {
        std::array<std::function<void()>, 4> fns = {
            [&]() { gemm14_combined_optimizations::launch(m, n, k, 1.0f, da, db, 0.0f, dc, nullptr, 0, {0, 1}); },
            [&]() { gemm14_epilogue::launch(m, n, k, 1.0f, da, db, 0.0f, dc, nullptr, 0, {0, 1}); },
            [&]() { gemm14_ws_pingpong::launch(m, n, k, 1.0f, da, db, 0.0f, dc, nullptr, 0, {0, 1}); },
            [&]() {
                unsigned mt = (m + 63) / 64, nt = (n + 127) / 128;
                unsigned gx = std::min<unsigned>(mt * nt, 26);
                gemm14_ws_pingpong::detail::Problem p{m, n, k, da, db, dc, nullptr, 1.0f, 0.0f};
                straggler_fix::wspp_nostraggler_kernel<S0><<<gx, 384, smem>>>(p, mt, nt, (k&3)==0, (n&3)==0, nullptr);
            }
        };
        for (auto& f : fns) { f(); f(); }
        cudaDeviceSynchronize();
        std::array<std::vector<double>, 4> s;
        for (int r = 0; r < 7; ++r) {
            for (int off = 0; off < 4; ++off) {
                int id = (r + off) % 4;
                cudaEventRecord(e0);
                for (int i = 0; i < reps; ++i) fns[id]();
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                s[id].push_back(ms / reps);
            }
        }
        std::array<double, 4> med;
        for (int i = 0; i < 4; ++i) {
            std::sort(s[i].begin(), s[i].end());
            med[i] = s[i][3];
        }
        double flops = 2.0 * m * n * k;
        std::printf("  %4dx%4dx%4d (N%%128=%3d) | base=%7.1f | epi=%5.3fx | orig_wspp=%5.3fx | nostraggler_wspp=%5.3fx (+%4.1f%% over orig_wspp!)\n",
            m, n, k, n % 128, flops/(med[0]*1e6), med[0]/med[1], med[0]/med[2], med[0]/med[3], 100.0*(med[2]/med[3]-1.0));
    };

    std::printf("=== [Exp 6] Proving the N %% 128 != 0 Persistent Boundary Straggler in Q1 ('Only Epilogue Wins') ===\n");
    bench4(512, 1500, 1536, 30);
    bench4(512, 1536, 1536, 30);
    bench4(1024, 700, 512,  50);
    bench4(1024, 768, 512,  50);
    bench4(512, 3000, 2560, 15);
    bench4(1024, 3000, 2048, 12);
    bench4(512, 6000, 1536, 15);

    cudaFree(da); cudaFree(db); cudaFree(dc);
    return 0;
}
