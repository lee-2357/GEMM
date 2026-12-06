#pragma once

#include "gemm_m1_epi_occ_bypass.cuh"
#include "gemm_fused_wspp.cuh"
#include "gemm_fused_epi_wspp.cuh"

#include <cstddef>

// Final All-Fused Implementation (Methods 1 + 2 + 3 + 4 Combined):
// Combines ALL 3 microarchitectural kernel fixes with the zero-overhead regime-aware Meta-Selector:
//   - Backend A (`gemm14_m1_epi_occ_bypass`): Exact per-tile occupancy + narrow/unaligned bypass + STG.128 + reduce_vec4
//       -> Serves Tiles 4/5/8/9 (full 4~6 CTA/SM residency without Producer tax) and Tile 0 (2 CTA/SM = 16 math warps + STG.128)
//   - Backend B (`gemm14_fused_wspp`): Decoupled boundary + unrolled stage_b + GroupM=8 (512-row L2 Swizzle) + 73.6KB SMEM (higher L1)
//       -> Serves deep-K (K > 1536) and unaligned large compute-bound Tile 7 & deep-K Tile 1/2
//   - Backend C (`gemm14_fused_epi_wspp`): All 3 kernel fixes + dedicated epi_smem overlapped STG.128 + reduce_vec4
//       -> Serves short/medium-K aligned Tile 7 (K <= 1536), short-K deep-persistence Tile 0, and aligned Split-K synergy shapes (Tile 1/2/5/10)

namespace gemm14_fused_all {

struct Plan {
    int tile;
    int parts;
};

enum class Backend : int {
    EpiOpt = 0,
    FusedWsPingPong = 1,
    FusedEpiWsPingPong = 2,
};

inline Backend select_backend(int m, int n, int k, Plan plan) {
    const bool vec_c = (n & 3) == 0;
    const int parts = gemm14_m1_epi_occ_bypass::effective_parts({plan.tile, plan.parts}, k);

    // 1. Direct / flat M<=64 (Tile 4) / ultra-narrow N<=8 (Tile 8) / ultra-deep K (Tile 9):
    //    `EpiOpt` maintains full baseline residency (5~6 CTA/SM = 20~24 math warps) with zero
    //    Producer tax, while adding coalesced STG.128 on aligned Tile 4 and reduce_vec4 on Split-K.
    if (plan.tile == -1 || plan.tile == 4 || plan.tile == 8 || plan.tile == 9) {
        return Backend::EpiOpt;
    }

    // 2. Narrow aligned Split-K (Tile 5: N<=32):
    //    `EpiOpt` restores 4 CTA/SM (16 math warps) + STG.128 + reduce_vec4;
    //    short-K small-M Split-K enjoys overlapping persistent pipeline (`FusedEpiWsPingPong`).
    if (plan.tile == 5) {
        if (parts > 1 && vec_c && k <= 512 && m <= 1024) return Backend::FusedEpiWsPingPong;
        return Backend::EpiOpt;
    }

    // 3. Narrow aligned Split-K (Tile 10: N<=16, K<16384):
    //    Strong persistent + STG.128 + reduce_vec4 synergy for M >= 1024, K <= 2560.
    if (plan.tile == 10) {
        if (m >= 1024 && vec_c && k <= 2560) return Backend::FusedEpiWsPingPong;
        return Backend::EpiOpt;
    }

    // 4. Medium-width Split-K (Tile 1: N<=64, Tile 2: M<=256 || N<=256):
    if (plan.tile == 1 || plan.tile == 2) {
        if (m >= 2048 && vec_c && k <= 1536) return Backend::FusedEpiWsPingPong;
        if (m >= 2048 && k >= 2048) return Backend::FusedWsPingPong;
        return Backend::EpiOpt;
    }

    // 5. Large compute-bound matrices (Tile 7: M>=1536, N>=1536, K>=512):
    //    With GroupM=8 (512-row L2 Swizzle) + decoupled/unrolled straggler fix, persistent
    //    ping-pong eliminates the 32MB L2 cliff across all N up to 48000!
    //    Use `FusedEpiWsPingPong` for aligned K <= 1536 (epilogue overlap dominates), and
    //    `FusedWsPingPong` (73.6 KB SMEM, larger L1 carveout) for deep K > 1536 or unaligned N.
    if (plan.tile == 7) {
        if (vec_c && k <= 1536) return Backend::FusedEpiWsPingPong;
        return Backend::FusedWsPingPong;
    }

    // 6. Medium/wide matrices (Tile 0: 128x128):
    //    `EpiOpt` sustains 2 CTA/SM (16 math warps, 32.5 KB SMEM -> 67.5 KB L1) + STG.128;
    //    for short K <= 512 with deep persistence (w_work > 500) and aligned N, overlapped
    //    epilogue + async pipeline (`FusedEpiWsPingPong`) achieves 1+1>2 synergy.
    if (plan.tile == 0) {
        const size_t w_work = size_t((m + 63) / 64) * size_t((n + 127) / 128);
        if (vec_c && k <= 512 && w_work > 500) return Backend::FusedEpiWsPingPong;
        return Backend::EpiOpt;
    }

    return Backend::EpiOpt;
}

inline Plan select_plan(int m, int n, int k) {
    auto p = gemm14_m1_epi_occ_bypass::select_plan(m, n, k);
    return {p.tile, p.parts};
}

inline int effective_parts(Plan plan, int k) {
    return gemm14_m1_epi_occ_bypass::effective_parts({plan.tile, plan.parts}, k);
}

inline size_t workspace_bytes(int m, int n, int k, Plan plan) {
    return gemm14_m1_epi_occ_bypass::workspace_bytes(m, n, k, {plan.tile, plan.parts});
}

inline cudaError_t launch(
    int m, int n, int k, float alpha, const float* a, const float* b,
    float beta, float* c, float* workspace, size_t bytes, Plan plan,
    cudaStream_t stream = nullptr) {
    const Backend backend = select_backend(m, n, k, plan);
    switch (backend) {
        case Backend::FusedWsPingPong:
            return gemm14_fused_wspp::launch(
                m, n, k, alpha, a, b, beta, c, workspace, bytes, {plan.tile, plan.parts}, stream);
        case Backend::FusedEpiWsPingPong:
            return gemm14_fused_epi_wspp::launch(
                m, n, k, alpha, a, b, beta, c, workspace, bytes, {plan.tile, plan.parts}, stream);
        case Backend::EpiOpt:
        default:
            return gemm14_m1_epi_occ_bypass::launch(
                m, n, k, alpha, a, b, beta, c, workspace, bytes, {plan.tile, plan.parts}, stream);
    }
}

}  // namespace gemm14_fused_all
