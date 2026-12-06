#pragma once

#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace gemm14_epilogue {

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
    static constexpr int warps_m = BM / WM, warps_n = BN / WN;
    static constexpr int lanes_m = WM > WN ? 8 : 4, lanes_n = 32 / lanes_m;
    static constexpr int rows_per_lane = WM / lanes_m, cols_per_lane = WN / lanes_n;
    // Narrow warp tiles use a smaller subtile so all 32 lanes still own output.
    static constexpr int subtile_m = rows_per_lane < 4 ? rows_per_lane : 4;
    static constexpr int subtile_n = cols_per_lane < 4 ? cols_per_lane : 4;
    static_assert(rows_per_lane % subtile_m == 0 && cols_per_lane % subtile_n == 0);
    static constexpr int threads = warps_m * warps_n * 32;
    // Each K column of shared A starts at an aligned address.
    static constexpr int stride_a = BM + 4;
    static constexpr int mainloop_smem_floats = 2 * (BK * stride_a + BK * BN);

    // CUTLASS-inspired SIMT epilogue shared-memory layout:
    // Pad row stride so stride % 32 == 16 and stride % 4 == 0, eliminating
    // shared-memory bank conflicts for 128-bit STS/LDS across RowMajorInterleaved<2>.
    static constexpr int epi_pad = (BN % 32 == 0) ? 16 : ((BN % 32 == 16) ? 0 : 8);
    static constexpr int epi_stride = BN + epi_pad;
    static constexpr int epi_base_rows = warps_m * lanes_m;
    static constexpr int epi_rows_per_iter_g =
        (rows_per_lane % 4 == 0 && 4 * epi_base_rows * epi_stride <= mainloop_smem_floats) ? 4 :
        ((rows_per_lane % 2 == 0 && 2 * epi_base_rows * epi_stride <= mainloop_smem_floats) ? 2 : 1);
    static constexpr int epi_slice_rows = epi_rows_per_iter_g * epi_base_rows;

    static_assert(BM % WM == 0 && BN % WN == 0);
    static_assert(WM % lanes_m == 0 && WN % LN == 0 && lanes_m <= 8);
    static_assert(epi_slice_rows * epi_stride <= mainloop_smem_floats);
};

#define GEMM14_EPI_SHAPES(X) \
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

__device__ __forceinline__ void wait_stage() {
    __pipeline_wait_prior(0);
    __syncthreads();
}

__device__ __forceinline__ void store(float* c, float sum, float alpha, float beta) {
    *c = beta == 0.0f ? alpha * sum : fmaf(alpha, sum, beta * *c);
}

// CUTLASS-style Shared-Memory Staged Coalesced Vectorized Epilogue:
//   1. Time-slice accumulators across G row groups to reuse mainloop SMEM.
//   2. Each warp writes its register fragments into padded SMEM (bank-conflict-free).
//   3. All CTA threads cooperatively read SMEM in striped row-major order and
//      apply SourceAspectNotNeeded (beta==0 / Split) or SourceAspectNeeded (beta!=0),
//      emitting coalesced 128-bit STG.128 (or coalesced STG.32 when N is unaligned).
// CUTLASS-style compile-time accumulator slice dispatcher (mirrors cutlass::epilogue::threadblock::Epilogue::acc2smem):
// Allows the outer epilogue loop to remain unrolled-by-1 (preventing code bloat and register spills)
// while keeping every accum[i][j] index a compile-time constant so accum stays 100% in registers.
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
__device__ __forceinline__ void run_epilogue(
    const Problem& p, float* epi_smem, float* out,
    unsigned tiles_m, unsigned tiles_n, bool vector_c,
    int c0,
    const float (&accum)[S::rows_per_lane][S::cols_per_lane]) {
    constexpr int RM = S::rows_per_lane;
    constexpr int G = S::epi_rows_per_iter_g;
    constexpr int kIterations = RM / G;
    constexpr int slice_rows = S::epi_slice_rows;
    constexpr int stride = S::epi_stride;
    constexpr int vecs_per_row = S::N / 4;

    // Recompute CTA coordinates after mainloop to keep mainloop register pressure minimal.
    const unsigned group = blockIdx.x / (4 * tiles_n);
    const unsigned first_m = group * 4;
    const unsigned remaining_m = tiles_m - first_m;
    const unsigned height = remaining_m < 4 ? remaining_m : 4;
    const unsigned in_group = blockIdx.x - group * (4 * tiles_n);
    const size_t row = size_t(first_m + in_group % height) * S::M;
    const size_t col = size_t(in_group / height) * S::N;
    const bool full_tile = row + S::M <= size_t(p.m) && col + S::N <= size_t(p.n);

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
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
        // Ensure prior mainloop reads (iter 0) or prior epilogue SMEM reads (iter > 0) finished.
        __syncthreads();

        // Phase 1: WarpTileIterator store (registers -> bank-conflict-free SMEM) via acc2smem switch.
        store_accum_slice_dispatch<S, 0, kIterations>(iter, epi_smem, warp_m, lane_m, c0, accum);

        __syncthreads();

        // Phase 2: SharedLoadIterator + LinearCombination + OutputTileIterator store (SMEM -> GMEM).
        if (vector_c) {
            constexpr int total_vecs = slice_rows * vecs_per_row;
            #pragma unroll 1
            for (int idx = threadIdx.x; idx < total_vecs; idx += S::threads) {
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
        } else {
            // Coalesced row-major scalar fallback for unaligned N (100% warp-coalesced).
            constexpr int total_elems = slice_rows * S::N;
            #pragma unroll 1
            for (int idx = threadIdx.x; idx < total_elems; idx += S::threads) {
                const int smem_row = idx / S::N;
                const int s_col = idx % S::N;
                const int g = smem_row / S::epi_base_rows;
                const int rem = smem_row % S::epi_base_rows;
                const int wm = rem / S::lanes_m;
                const int lm = rem % S::lanes_m;
                const int i = i_base + g;
                const size_t global_r = row + wm * S::warp_m + lm * S::subtile_m + row_offset(i);
                const size_t global_c = col + s_col;

                if (full_tile || (global_r < size_t(p.m) && global_c < size_t(p.n))) {
                    const float acc = epi_smem[smem_row * stride + s_col];
                    float* dst = out + global_r * p.n + global_c;
                    if constexpr (Split) {
                        *dst = acc;
                    } else if constexpr (!SourceNeeded) {
                        *dst = p.alpha * acc;
                    } else {
                        *dst = fmaf(p.alpha, acc, p.beta * *dst);
                    }
                }
            }
        }
    }
}

template<class S, bool Split, bool SourceNeeded>
__global__ __launch_bounds__(S::threads, S::threads == 256 ? 2 : 1) void tiled(
    Problem p, unsigned tiles_m, unsigned tiles_n, bool vector_a, bool vector_b, bool vector_c) {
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
    run_epilogue<S, Split, SourceNeeded>(p, storage, out, tiles_m, tiles_n, vector_c, c0, accum);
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

// Vectorized 128-bit Split-K reduction epilogue when count % 4 == 0 and aligned.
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

template<class S>
cudaError_t launch_tiled(const Problem& p, int parts, cudaStream_t stream) {
    const unsigned mt = blocks(p.m, S::M), nt = blocks(p.n, S::N);
    const size_t count = size_t(p.m) * p.n;
    const bool vector_a = (p.k & 3) == 0 && (reinterpret_cast<std::uintptr_t>(p.a) & 15) == 0;
    const bool vector_b = (p.n & 3) == 0 && (reinterpret_cast<std::uintptr_t>(p.b) & 15) == 0;
    const float* out_base = parts == 1 ? p.c : p.workspace;
    const bool vector_c = (p.n & 3) == 0 && (reinterpret_cast<std::uintptr_t>(out_base) & 15) == 0;
    const dim3 grid(mt * nt, parts);
    constexpr int shared_bytes = sizeof(float) * S::mainloop_smem_floats;
    if (parts == 1) {
        if (p.beta == 0.0f) {
            if constexpr (shared_bytes > 48 * 1024) {
                cudaError_t status = cudaFuncSetAttribute(
                    tiled<S, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
                if (status != cudaSuccess) return status;
            }
            tiled<S, false, false><<<grid, S::threads, shared_bytes, stream>>>(p, mt, nt, vector_a, vector_b, vector_c);
        } else {
            if constexpr (shared_bytes > 48 * 1024) {
                cudaError_t status = cudaFuncSetAttribute(
                    tiled<S, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
                if (status != cudaSuccess) return status;
            }
            tiled<S, false, true><<<grid, S::threads, shared_bytes, stream>>>(p, mt, nt, vector_a, vector_b, vector_c);
        }
        return cudaGetLastError();
    }
    if constexpr (shared_bytes > 48 * 1024) {
        cudaError_t status = cudaFuncSetAttribute(
            tiled<S, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
        if (status != cudaSuccess) return status;
    }
    tiled<S, true, false><<<grid, S::threads, shared_bytes, stream>>>(p, mt, nt, vector_a, vector_b, vector_c);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return status;

    const bool reduce_v4 = (count & 3) == 0 &&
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
#define GEMM14_EPI_DISPATCH(ID, BM, BN, WM, WN, BK, LN) \
        case ID: return detail::launch_tiled<detail::Shape<BM, BN, WM, WN, BK, LN>>(p, parts, stream);
        GEMM14_EPI_SHAPES(GEMM14_EPI_DISPATCH)
#undef GEMM14_EPI_DISPATCH
        default: return cudaErrorInvalidValue;
    }
}

#undef GEMM14_EPI_SHAPES
}  // namespace gemm14_epilogue
