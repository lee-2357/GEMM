#pragma once

#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace gemm14_combined_optimizations {

struct Plan {
    int tile;
    int parts;
};

namespace detail {

struct Problem {
    int m, n, k;
    const float* a;
    const float* b;
    float* c;
    float* workspace;
    float alpha, beta;
};

template<int BM, int BN, int WM, int WN, int BK, int LN>
struct Shape {
    static constexpr int M = BM, N = BN, K = BK;
    static constexpr int warp_m = WM, warp_n = WN;
    static constexpr int lanes_m = WM > WN ? 8 : 4, lanes_n = 32 / lanes_m;
    static constexpr int rows_per_lane = WM / lanes_m, cols_per_lane = WN / lanes_n;
    // Narrow warp tiles use a smaller subtile so all 32 lanes still own output.
    static constexpr int subtile_m = rows_per_lane < 4 ? rows_per_lane : 4;
    static constexpr int subtile_n = cols_per_lane < 4 ? cols_per_lane : 4;
    static_assert(rows_per_lane % subtile_m == 0 && cols_per_lane % subtile_n == 0);
    static constexpr int threads = BM / WM * (BN / WN) * 32;
    // Each K column of shared A starts at an aligned address.
    static constexpr int stride_a = BM + 4;
    static_assert(BM % WM == 0 && BN % WN == 0);
    static_assert(WM % lanes_m == 0 && WN % LN == 0 && lanes_m <= 8);
};

#define GEMM14_SHAPES(X) \
    X(0, 128, 128, 32, 64, 16, 8) \
    X(1, 128,  64, 32, 32, 16, 8) \
    X(2,  64, 128, 32, 32, 16, 8) \
    X(3,  64,  64, 32, 32, 16, 8) \
    X(4,  32,  64, 16, 32, 16, 8) \
    X(5,  64,  32, 32, 16, 16, 4) \
    X(6,  32,  32, 16, 16, 16, 8) \
    X(7, 128, 256, 32, 64, 16, 8) \
    X(8,  32,   8,  8,  8, 32, 8) \
    X(9,  32,  16,  8, 16, 32, 8) \
    X(10, 64,  16, 16, 16, 32, 8)

inline unsigned blocks(size_t count, unsigned width) {
    return static_cast<unsigned>((count + width - 1) / width);
}

template<int Bytes>
__device__ __forceinline__ void copy_async(float* dst, const float* src, bool valid) {
    __pipeline_memcpy_async(dst, src, Bytes, valid ? 0 : Bytes);
}

template<class S, int Width>
__device__ __forceinline__ void stage_a(
    const Problem& p, float* tile, size_t origin, size_t k0, size_t end, bool interior) {
    constexpr int elements = S::M * S::K;
    constexpr int batch = S::threads * Width;
    #pragma unroll
    for (int base = 0; base < elements; base += batch) {
        const int i = base + threadIdx.x * Width;
        if (elements % batch != 0 && i >= elements) continue;
        const int r = i / S::K, c = i % S::K;
        const bool valid = interior || (origin + r < size_t(p.m) && k0 + c < end);
        if constexpr (Width == 4) {
            float4 value{};
            if (valid) {
                const float* src = p.a + (origin + r) * p.k + k0 + c;
                value = *reinterpret_cast<const float4*>(src);
            }
            tile[(c + 0) * S::stride_a + r] = value.x;
            tile[(c + 1) * S::stride_a + r] = value.y;
            tile[(c + 2) * S::stride_a + r] = value.z;
            tile[(c + 3) * S::stride_a + r] = value.w;
        } else {
            tile[c * S::stride_a + r] = valid ? p.a[(origin + r) * p.k + k0 + c] : 0.0f;
        }
    }
}

template<class S, int Width>
__device__ __forceinline__ void stage_b(
    const Problem& p, float* tile, size_t origin, size_t k0, size_t end, bool interior) {
    constexpr int elements = S::K * S::N;
    constexpr int batch = S::threads * Width;
    #pragma unroll
    for (int base = 0; base < elements; base += batch) {
        const int i = base + threadIdx.x * Width;
        if (elements % batch != 0 && i >= elements) continue;
        const int r = i / S::N, c = i % S::N;
        const bool valid = interior || (k0 + r < end && origin + c < size_t(p.n));
        const float* src = valid ? p.b + (k0 + r) * p.n + origin + c : p.b;
        copy_async<Width * sizeof(float)>(tile + i, src, valid);
    }
}

template<int Width>
__device__ __forceinline__ void load_shared_a(const float* ptr, float* fragment) {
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

__device__ __forceinline__ void wait_stage() {
    __pipeline_wait_prior(0);
    __syncthreads();
}

__device__ __forceinline__ void store(float* c, float sum, float alpha, float beta) {
    *c = beta == 0.0f ? alpha * sum : fmaf(alpha, sum, beta * *c);
}

template<class S, bool Split>
__global__ __launch_bounds__(S::threads) void tiled(
    Problem p, unsigned tiles_m, unsigned tiles_n, bool vector_a, bool vector_b) {
    extern __shared__ __align__(16) float storage[];
    auto as = reinterpret_cast<float (*)[S::K * S::stride_a]>(storage);
    auto bs = reinterpret_cast<float (*)[S::K * S::N]>(storage + 2 * S::K * S::stride_a);

    // Group up to four M tiles so consecutive CTAs reuse B in L2.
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
    const int r0 = warp / (S::N / S::warp_n) * S::warp_m + lane_m * S::subtile_m;
    const int c0 = warp % (S::N / S::warp_n) * S::warp_n + lane_n * S::subtile_n;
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
            stage_b<S, 4>(p, bs[slot], col, k0, end, interior);
        else
            stage_b<S, 1>(p, bs[slot], col, k0, end, interior);
        if (vector_a)
            stage_a<S, 4>(p, as[slot], row, k0, end, interior);
        else
            stage_a<S, 1>(p, as[slot], row, k0, end, interior);
        __pipeline_commit();
    };

    int slot = 0;
    load(begin, slot);
    wait_stage();
    for (size_t k0 = begin; k0 < end; k0 += S::K) {
        const bool next = k0 + S::K < end;
        if (next) load(k0 + S::K, slot ^ 1);

        float a_fragments[2][RM], b_fragments[2][RN];
        auto load_fragment = [&](int k, float* av, float* bv) {
            constexpr int Width = S::subtile_m;
            #pragma unroll
            for (int i = 0; i < RM; i += Width) {
                const int r = r0 + row_offset(i);
                load_shared_a<Width>(as[slot] + k * S::stride_a + r, av + i);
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
        // All warps must finish reading this stage before it can be reused.
        if (next) wait_stage();
        slot ^= 1;
    }

    float* out = p.c;
    if constexpr (Split)
        out = p.workspace + size_t(blockIdx.y) * p.m * p.n;

    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        const size_t r = row + r0 + row_offset(i);
        #pragma unroll
        for (int j = 0; j < RN; ++j) {
            const size_t c = col + c0 + col_offset(j);
            if (full_tile || (r < size_t(p.m) && c < size_t(p.n))) {
                float* dst = out + r * p.n + c;
                if constexpr (Split) *dst = accum[i][j];
                else store(dst, accum[i][j], p.alpha, p.beta);
            }
        }
    }
}

// Independent output elements keep tiny problems free of CTA barriers.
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

template<class S>
cudaError_t launch_tiled(const Problem& p, int parts, cudaStream_t stream) {
    const unsigned mt = blocks(p.m, S::M), nt = blocks(p.n, S::N);
    const size_t count = size_t(p.m) * p.n;
    const bool vector_a = (p.k & 3) == 0 && (reinterpret_cast<std::uintptr_t>(p.a) & 15) == 0;
    const bool vector_b = (p.n & 3) == 0 && (reinterpret_cast<std::uintptr_t>(p.b) & 15) == 0;
    const dim3 grid(mt * nt, parts);
    constexpr int shared_bytes = 2 * sizeof(float) * (S::K * S::stride_a + S::K * S::N);
    if constexpr (shared_bytes > 48 * 1024) {
        cudaError_t status = parts == 1
            ? cudaFuncSetAttribute(tiled<S, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes)
            : cudaFuncSetAttribute(tiled<S, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
        if (status != cudaSuccess) return status;
    }
    if (parts == 1) {
        tiled<S, false><<<grid, S::threads, shared_bytes, stream>>>(p, mt, nt, vector_a, vector_b);
        return cudaGetLastError();
    }
    tiled<S, true><<<grid, S::threads, shared_bytes, stream>>>(p, mt, nt, vector_a, vector_b);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return status;

    if (parts >= 32)
        reduce<8><<<blocks(count, 32), dim3(32, 8), 0, stream>>>(p, count, parts);
    else
        reduce<1><<<blocks(count, 256), 256, 0, stream>>>(p, count, parts);
    return cudaGetLastError();
}

}  // namespace detail

// The first eight tile IDs use the same CTA/warp shapes as kernel13.
inline Plan select_plan(int m, int n, int k) {
    if (m <= 0 || n <= 0 || k <= 8 ||
        (size_t(m) * n <= 1024 && k <= 64) ||
        ((m == 1 || n == 1) && k <= 512)) return {-1, 1};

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

inline int effective_parts(Plan plan, int k) {
    if (plan.tile == -1 || k <= 0) return 1;
    int tile_k = plan.tile >= 8 ? 32 : 16;
    return std::min(plan.parts, (k - 1) / tile_k + 1);
}

// Returns zero for a non-split plan. SIZE_MAX signals an invalid/oversize request.
inline size_t workspace_bytes(int m, int n, int k, Plan plan) {
    constexpr size_t limit = std::numeric_limits<size_t>::max();
    if (m < 0 || n < 0 || k < 0 || plan.parts < 1 || plan.parts > 65535 ||
        plan.tile < -1 || plan.tile > 10) return limit;
    int parts = effective_parts(plan, k);
    if (parts == 1 || m == 0 || n == 0) return 0;
    const size_t count = size_t(m) * n;
    return count <= (limit / sizeof(float)) / parts ? count * parts * sizeof(float) : limit;
}

// A, B and C are contiguous row-major device buffers. Use disjoint buffers
// and keep them (including workspace) alive until work on stream completes.
inline cudaError_t launch(
    int m, int n, int k, float alpha, const float* a, const float* b,
    float beta, float* c, float* workspace, size_t bytes, Plan plan,
    cudaStream_t stream = nullptr) {
    const size_t needed = workspace_bytes(m, n, k, plan);
    if (needed == std::numeric_limits<size_t>::max()) return cudaErrorInvalidValue;
    if (m == 0 || n == 0) return cudaSuccess;
    const size_t count = size_t(m) * n;
    // Also bounds the one-dimensional CTA grid used by all paths.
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
#define GEMM14_DISPATCH(ID, BM, BN, WM, WN, BK, LN) \
        case ID: return detail::launch_tiled<detail::Shape<BM, BN, WM, WN, BK, LN>>(p, parts, stream);
        GEMM14_SHAPES(GEMM14_DISPATCH)
#undef GEMM14_DISPATCH
        default: return cudaErrorInvalidValue;
    }
}

#undef GEMM14_SHAPES
}  // namespace gemm14_combined_optimizations
