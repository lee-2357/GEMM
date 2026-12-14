#include "base_runner.cuh"
#include "../epilogue_pingpong_refined/gemm_fused_epi_wspp.cuh"

namespace base_runner {

PlanInfo query_plan(int m, int n, int k) {
    auto p = gemm14_fused_epi_wspp::select_plan(m, n, k);
    size_t ws = gemm14_fused_epi_wspp::workspace_bytes(m, n, k, p);
    return {p.tile, p.parts, ws};
}

cudaError_t launch(int m, int n, int k, float alpha, const float* a, const float* b,
                   float beta, float* c, float* workspace, size_t ws_bytes,
                   int tile, int parts, cudaStream_t stream) {
    return gemm14_fused_epi_wspp::launch(m, n, k, alpha, a, b, beta, c,
                                         workspace, ws_bytes, {tile, parts}, stream);
}

}  // namespace base_runner
