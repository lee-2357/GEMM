#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace base_runner {

struct PlanInfo {
    int tile;
    int parts;
    size_t workspace_bytes;
};

PlanInfo query_plan(int m, int n, int k);

cudaError_t launch(int m, int n, int k, float alpha, const float* a, const float* b,
                   float beta, float* c, float* workspace, size_t ws_bytes,
                   int tile, int parts, cudaStream_t stream = nullptr);

}  // namespace base_runner
