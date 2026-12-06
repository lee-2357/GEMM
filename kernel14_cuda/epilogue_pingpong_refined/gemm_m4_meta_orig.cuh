#pragma once

#include "gemm.cuh"
#include "gemm_epilogue.cuh"
#include "gemm_ws_pingpong.cuh"
#include "gemm_epilogue_ws_pingpong.cuh"

#include <cstddef>

// Method 4 (Standalone): Lightweight Regime-Aware Meta-Selector over the 4 Original Kernels
// Based on EPILOGUE_AND_PINGPONG_REGIME_ANALYSIS.md Section 2 & 5.1-5.2:
// Zero runtime overhead dispatch among unmodified baseline / epilogue / ws_pingpong / epilogue_ws_pingpong
// using analytical hardware boundaries (SM 12.0 occupancy, 32MB L2 cache capacity, N%4 alignment,
// Split-K traffic amplification, and persistent wave count w_work).

namespace gemm14_m4_meta_orig {

struct Plan {
    int tile;
    int parts;
};

enum class KernelKind : int {
    Baseline = 0,
    Epilogue = 1,
    WsPingPong = 2,
    EpilogueWsPingPong = 3,
};

inline KernelKind select_kernel_kind(int m, int n, int k, Plan plan) {
    const bool vec_c = (n & 3) == 0;
    const int parts = gemm14_combined_optimizations::effective_parts({plan.tile, plan.parts}, k);

    // 1. Flat (M<=64, Tile 4), ultra-narrow (N<=8, Tile 8), ultra-deep K (Tile 9):
    //    Original baseline holds 5~6 CTA/SM (20~24 math warps) without occupancy drop or Producer tax.
    if (plan.tile == -1 || plan.tile == 4 || plan.tile == 8 || plan.tile == 9) {
        return KernelKind::Baseline;
    }

    // 2. Narrow aligned Split-K (Tile 5: N<=32):
    //    Original epilogue loses 25% occupancy (3 vs 4 CTA/SM), so keep baseline except short-K synergy.
    if (plan.tile == 5) {
        if (parts > 1 && vec_c && k <= 512 && m <= 1024) return KernelKind::EpilogueWsPingPong;
        return KernelKind::Baseline;
    }

    // 3. Narrow aligned Split-K (Tile 10: N<=16, K<16384):
    if (plan.tile == 10) {
        if (m >= 1024 && vec_c && k <= 2560) return KernelKind::EpilogueWsPingPong;
        return KernelKind::Baseline;
    }

    // 4. Medium-width Split-K (Tile 1: N<=64, Tile 2: M<=256 || N<=256):
    if (plan.tile == 1 || plan.tile == 2) {
        if (m >= 2048 && vec_c && k <= 1536) return KernelKind::EpilogueWsPingPong;
        if (m >= 2048 && k >= 2048) return KernelKind::WsPingPong;
        if (plan.tile == 2 && vec_c) return KernelKind::Epilogue;
        return KernelKind::Baseline;
    }

    // 5. Large compute-bound matrices (Tile 7: M>=1536, N>=1536, K>=512):
    if (plan.tile == 7) {
        // Original ws_pingpong has GroupM=4 (256-row swizzle), hitting the 32MB L2 cliff when
        // sizeof(A) > 32MB on ultra-wide N >= 24000.
        const size_t a_bytes = size_t(m) * size_t(k) * sizeof(float);
        if (n >= 24000 && a_bytes > 32ULL * 1024 * 1024) {
            return KernelKind::Baseline;
        }
        if (vec_c && k <= 1536) {
            return KernelKind::EpilogueWsPingPong;
        }
        return KernelKind::WsPingPong;
    }

    // 6. Medium/wide matrices (Tile 0: 128x128):
    if (plan.tile == 0) {
        const size_t w_work = size_t((m + 63) / 64) * size_t((n + 127) / 128);
        if (vec_c) {
            if (k <= 512 && w_work > 500) return KernelKind::EpilogueWsPingPong;
            return KernelKind::Epilogue;
        }
        return KernelKind::Baseline;
    }

    return vec_c ? KernelKind::Epilogue : KernelKind::Baseline;
}

inline Plan select_plan(int m, int n, int k) {
    auto p = gemm14_combined_optimizations::select_plan(m, n, k);
    return {p.tile, p.parts};
}

inline int effective_parts(Plan plan, int k) {
    return gemm14_combined_optimizations::effective_parts({plan.tile, plan.parts}, k);
}

inline size_t workspace_bytes(int m, int n, int k, Plan plan) {
    return gemm14_combined_optimizations::workspace_bytes(m, n, k, {plan.tile, plan.parts});
}

inline cudaError_t launch(
    int m, int n, int k, float alpha, const float* a, const float* b,
    float beta, float* c, float* workspace, size_t bytes, Plan plan,
    cudaStream_t stream = nullptr) {
    const KernelKind kind = select_kernel_kind(m, n, k, plan);
    switch (kind) {
        case KernelKind::Epilogue:
            return gemm14_epilogue::launch(
                m, n, k, alpha, a, b, beta, c, workspace, bytes, {plan.tile, plan.parts}, stream);
        case KernelKind::WsPingPong:
            return gemm14_ws_pingpong::launch(
                m, n, k, alpha, a, b, beta, c, workspace, bytes, {plan.tile, plan.parts}, stream);
        case KernelKind::EpilogueWsPingPong:
            return gemm14_epilogue_ws_pingpong::launch(
                m, n, k, alpha, a, b, beta, c, workspace, bytes, {plan.tile, plan.parts}, stream);
        case KernelKind::Baseline:
        default:
            return gemm14_combined_optimizations::launch(
                m, n, k, alpha, a, b, beta, c, workspace, bytes, {plan.tile, plan.parts}, stream);
    }
}

}  // namespace gemm14_m4_meta_orig
