// 本文件实现 FP32 SIMT GEMM：C = alpha * A * B + beta * C。
// 仅添加中文注释，保留原有实现。
#pragma once

// CUDA Runtime 提供 kernel 启动和设备属性接口；Pipeline API 用于异步复制。
#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace gemm14_combined_optimizations {

// 运行时执行计划：tile 为模板配置编号（-1 表示 direct），parts 为 K 方向切分数。
struct Plan {
    int tile;
    int parts;
};

namespace detail {

// 将矩阵尺寸、设备指针及 GEMM 系数打包传入 kernel。A、B、C 均为连续行优先布局。
struct Problem {
    int m, n, k;
    const float* a;
    const float* b;
    float* c;
    float* workspace;
    float alpha, beta;
};

// 【多级分块】BM/BN 为 CTA 输出尺寸，WM/WN 为 Warp 输出尺寸，BK 为 K 分块长度。
// LN 在此模板中用于静态整除检查，并不直接决定实际 lanes_n。
template<int BM, int BN, int WM, int WN, int BK, int LN>
struct Shape {
    static constexpr int M = BM, N = BN, K = BK;
    static constexpr int warp_m = WM, warp_n = WN;
    // 根据 Warp 形状选择二维 Lane 网格，32 个线程沿 M、N 两方向分布。
    static constexpr int lanes_m = WM > WN ? 8 : 4, lanes_n = 32 / lanes_m;
    // 每个 Lane 的逻辑输出尺寸。例如 ID 0：32/4=8 行，64/8=8 列。
    static constexpr int rows_per_lane = WM / lanes_m, cols_per_lane = WN / lanes_n;
    // Narrow warp tiles use a smaller subtile so all 32 lanes still own output.
    // 将每线程的逻辑 Tile 划分为最多 4×4 的连续子块，以支持连续地址读取。
    static constexpr int subtile_m = rows_per_lane < 4 ? rows_per_lane : 4;
    static constexpr int subtile_n = cols_per_lane < 4 ? cols_per_lane : 4;
    static_assert(rows_per_lane % subtile_m == 0 && cols_per_lane % subtile_n == 0);
    // CTA 的 Warp 数等于两个方向的 Warp Tile 数之积，每个 Warp 有 32 个线程。
    static constexpr int threads = BM / WM * (BN / WN) * 32;
    // Each K column of shared A starts at an aligned address.
    // 【Padding】转置后的 A 每个 K 行额外保留 4 个 float；改变 bank 起始分布，保持 16B 行对齐。
    // Padding 不保证所有访问模式都无 bank conflict。
    static constexpr int stride_a = BM + 4;
    static_assert(BM % WM == 0 && BN % WN == 0);
    static_assert(WM % lanes_m == 0 && WN % LN == 0 && lanes_m <= 8);
};

// 【多种 Tile Shape】X-macro 配置表：每项依次为 ID、BM、BN、WM、WN、BK、LN。
// 同一张表用于后续 switch 模板分发；反斜杠续行必须保持不变。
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

// 向上取整计算所需线程块数，覆盖不能整除的尾部。
inline unsigned blocks(size_t count, unsigned width) {
    return static_cast<unsigned>((count + width - 1) / width);
}

// 【异步复制】Bytes 是编译期复制宽度；valid 为假时将整个目标区域零填充。
template<int Bytes>
__device__ __forceinline__ void copy_async(float* dst, const float* src, bool valid) {
    __pipeline_memcpy_async(dst, src, Bytes, valid ? 0 : Bytes);
}

// 【A 搬运、向量化、转置】每个 CTA 协作搬运 M×K 个元素。
// Width=4 时每线程每轮读取四个连续 FP32；Width=1 时走标量路径。
template<class S, int Width>
__device__ __forceinline__ void stage_a(
    const Problem& p, float* tile, size_t origin, size_t k0, size_t end, bool interior) {
    constexpr int elements = S::M * S::K;
    // 一次协作搬运覆盖 threads×Width 个元素；base 用于处理超出一轮的剩余元素。
    constexpr int batch = S::threads * Width;
    #pragma unroll
    for (int base = 0; base < elements; base += batch) {
        // 每个线程从自己的连续 Width 元素组开始，避免线程间重复搬运。
        const int i = base + threadIdx.x * Width;
        if (elements % batch != 0 && i >= elements) continue;
        // 将线性索引拆成 A Tile 的 M 行 r 与 K 列 c。
        const int r = i / S::K, c = i % S::K;
        // 完整 Tile 可跳过边界判断；尾部越界元素用零填充。向量路径依赖调用端的对齐与维度约束。
        const bool valid = interior || (origin + r < size_t(p.m) && k0 + c < end);
        if constexpr (Width == 4) {
            // 值初始化为零，越界时不读取全局内存。
            float4 value{};
            if (valid) {
                // A 的全局地址为 (全局行)*K + 全局列，连续四个元素沿 K 方向。
                const float* src = p.a + (origin + r) * p.k + k0 + c;
                // 将指针解释为 float4，一次表达四个 float 的向量读取。实际机器指令需检查编译结果。
                value = *reinterpret_cast<const float4*>(src);
            }
            // 转置写入：原 A[r][c] 变为 Shared A[c][r]。
            // 四个沿 K 连续的元素被分散写到四个 Shared Memory 行；stride_a 包含 padding。
            tile[(c + 0) * S::stride_a + r] = value.x;
            tile[(c + 1) * S::stride_a + r] = value.y;
            tile[(c + 2) * S::stride_a + r] = value.z;
            tile[(c + 3) * S::stride_a + r] = value.w;
        } else {
            // 标量路径同样执行转置和越界零填充。
            tile[c * S::stride_a + r] = valid ? p.a[(origin + r) * p.k + k0 + c] : 0.0f;
        }
    }
}

// 【B 搬运】B 保持 K×N 行优先布局，不需要转置，因此可直接异步复制到 Shared Memory。
template<class S, int Width>
__device__ __forceinline__ void stage_b(
    const Problem& p, float* tile, size_t origin, size_t k0, size_t end, bool interior) {
    constexpr int elements = S::K * S::N;
    // 每轮由 CTA 全部线程协作处理 threads×Width 个元素。
    constexpr int batch = S::threads * Width;
    #pragma unroll
    for (int base = 0; base < elements; base += batch) {
        const int i = base + threadIdx.x * Width;
        if (elements % batch != 0 && i >= elements) continue;
        // r 是 K 方向坐标，c 是 N 方向坐标；目标 tile+i 与原布局一致。
        const int r = i / S::N, c = i % S::N;
        const bool valid = interior || (k0 + r < end && origin + c < size_t(p.n));
        // 无效元素使用基地址作为占位源，copy_async 负责零填充。
        const float* src = valid ? p.b + (k0 + r) * p.n + origin + c : p.b;
        // Width=4 对应 16B 异步复制，Width=1 对应 4B；在支持的架构上可使用 cp.async。
        copy_async<Width * sizeof(float)>(tile + i, src, valid);
    }
}

// 【Shared→Register 向量读取】A 转置后固定 k 时沿 M 连续，允许读取连续子块。
template<int Width>
__device__ __forceinline__ void load_shared_a(const float* ptr, float* fragment) {
    // 将通用 CUDA 指针转换为内联 PTX 所需的 Shared Memory 地址。
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    if constexpr (Width == 4) {
        // v4.b32 一次读取四个 32 位值，输出约束 =f 对应浮点寄存器，r 对应地址寄存器。
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
                     : "=f"(fragment[0]), "=f"(fragment[1]), "=f"(fragment[2]), "=f"(fragment[3])
                     : "r"(address));
    } else if constexpr (Width == 2) {
        // 较窄的子块使用两个 32 位值的向量读取。
        asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];"
                     : "=f"(fragment[0]), "=f"(fragment[1]) : "r"(address));
    } else {
        // 最窄子块退化为标量读取；静态断言排除其他宽度。
        static_assert(Width == 1);
        fragment[0] = *ptr;
    }
}

// 等待当前线程已提交的异步复制完成，再通过 CTA barrier 保证所有线程可安全访问共享数据。
__device__ __forceinline__ void wait_stage() {
    __pipeline_wait_prior(0);
    __syncthreads();
}

// 统一执行 GEMM epilogue；beta 为零时不读取旧 C，否则使用 FMA 合并结果。
__device__ __forceinline__ void store(float* c, float sum, float alpha, float beta) {
    *c = beta == 0.0f ? alpha * sum : fmaf(alpha, sum, beta * *c);
}

// 【主 GEMM Kernel】S 固定分块配置，Split 在编译期决定是否写入中间结果。
// launch_bounds 指定该实例的最大 CTA 线程数。
template<class S, bool Split>
__global__ __launch_bounds__(S::threads) void tiled(
    Problem p, unsigned tiles_m, unsigned tiles_n, bool vector_a, bool vector_b) {
    // 动态 Shared Memory 基地址按 16B 对齐。
    extern __shared__ __align__(16) float storage[];
    // 将一维存储解释为二维数组指针：as[0]、as[1] 各容纳一个转置后的 A Tile。
    auto as = reinterpret_cast<float (*)[S::K * S::stride_a]>(storage);
    // 跳过两个 A 缓冲区，剩余空间用于 bs[0]、bs[1]，形成 Shared Memory 双缓冲。
    auto bs = reinterpret_cast<float (*)[S::K * S::N]>(storage + 2 * S::K * S::stride_a);

    // Group up to four M tiles so consecutive CTAs reuse B in L2.
    // 【CTA Swizzle】每组最多四个 M Tile，组内优先变化 M，使相邻逻辑 CTA 复用 B。
    const unsigned group = blockIdx.x / (4 * tiles_n);
    const unsigned first_m = group * 4;
    // 最后一组可能不足四行，height 取实际剩余行数。
    const unsigned remaining_m = tiles_m - first_m;
    const unsigned height = remaining_m < 4 ? remaining_m : 4;
    // 计算组内线性编号，再通过取模和除法得到 M/N Tile 坐标。
    const unsigned in_group = blockIdx.x - group * (4 * tiles_n);
    // 乘以 Tile 尺寸得到输出矩阵全局起始行列。逻辑编号不保证物理调度顺序。
    const size_t row = size_t(first_m + in_group % height) * S::M;
    const size_t col = size_t(in_group / height) * S::N;

    // 【Split-K】先计算 K Tile 总数，再按 blockIdx.y 划分连续的 Tile 区间。
    const size_t k_tiles = (size_t(p.k) + S::K - 1) / S::K;
    const size_t begin = Split ? (k_tiles * blockIdx.y / gridDim.y) * S::K : 0;
    const size_t boundary = Split ? (k_tiles * (blockIdx.y + 1) / gridDim.y) * S::K : p.k;
    // 最后一个 K Tile 可能不完整，结束位置截断至实际 K。
    const size_t end = boundary < size_t(p.k) ? boundary : size_t(p.k);
    // 判断输出 Tile 是否完整，用于加载和写回时省略边界检查。
    const bool full_tile = row + S::M <= size_t(p.m) && col + S::N <= size_t(p.n);

    // 【Lane Mapping】线程编号拆成 Warp ID 和 Warp 内 Lane ID。
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    // 交错因子为 2：相邻两个 Lane 优先沿 M 排列，再沿 N 移动。
    constexpr int interleave = 2;
    constexpr int lane_stride = S::lanes_n * interleave;
    // 将 Lane ID 映射到二维网格；ID 0 的前两行分别为 0,2,...,14 与 1,3,...,15。
    const int lane_m = (lane / lane_stride) * interleave + lane % interleave;
    const int lane_n = (lane % lane_stride) / interleave;
    // RM/RN 是每线程逻辑输出行列数。
    constexpr int RM = S::rows_per_lane, RN = S::cols_per_lane;
    // 先计算 Warp 在 CTA 内的偏移，再叠加 Lane 的第一个连续子块起点。
    const int r0 = warp / (S::N / S::warp_n) * S::warp_m + lane_m * S::subtile_m;
    const int c0 = warp % (S::N / S::warp_n) * S::warp_n + lane_n * S::subtile_n;
    // 行偏移：子块内部连续，跨子块时跳过所有 M 方向 Lane 占据的范围。
    // ID 0 的 Lane 0 行偏移为 0,1,2,3,16,17,18,19。
    auto row_offset = [](int i) {
        return (i / S::subtile_m) * S::lanes_m * S::subtile_m + i % S::subtile_m;
    };
    // 列偏移采用同样规则；ID 0 的 Lane 0 列偏移为 0,1,2,3,32,33,34,35。
    auto col_offset = [](int j) {
        return (j / S::subtile_n) * S::lanes_n * S::subtile_n + j % S::subtile_n;
    };
    // 【寄存器分块】每线程维护 RM×RN 个累加值，初始化为零；实际寄存器分配由编译器决定。
    float accum[RM][RN] = {};

    // 封装一个 K Tile 的搬运：先发出 B 异步复制，再搬运并转置 A，最后提交复制批次。
    auto load = [&](size_t k0, int slot) {
        // 只有 M/N 输出块和当前 K 区间均完整时才启用无边界检查路径。
        const bool interior = full_tile && k0 + S::K <= end;
        // 根据 Host 端传入的对齐判断选择 B 的向量或标量复制模板。
        if (vector_b)
            stage_b<S, 4>(p, bs[slot], col, k0, end, interior);
        else
            stage_b<S, 1>(p, bs[slot], col, k0, end, interior);
        // A 同样选择 float4 或标量搬运模板。
        if (vector_a)
            stage_a<S, 4>(p, as[slot], row, k0, end, interior);
        else
            stage_a<S, 1>(p, as[slot], row, k0, end, interior);
        // 提交当前线程的异步复制批次；提交不等于复制已经完成。
        __pipeline_commit();
    };

    // 【Shared Memory 双缓冲】流水线预热：先加载第一个 Tile 到 slot 0，再等待就绪。
    int slot = 0;
    load(begin, slot);
    wait_stage();
    // 每轮处理 BK 个 K 元素，当前 slot 用于计算，另一个 slot 用于下一 Tile。
    for (size_t k0 = begin; k0 < end; k0 += S::K) {
        const bool next = k0 + S::K < end;
        // 异或 1 在 0/1 间切换；提前发出下一 Tile 的搬运。B 异步复制有机会与后续计算重叠。
        if (next) load(k0 + S::K, slot ^ 1);

        // 【Register 双缓冲】两套 A/B Fragment 分别保存当前和下一标量 k 的操作数。
        float a_fragments[2][RM], b_fragments[2][RN];
        // 封装固定 k 时本线程所需 A/B 元素的 Shared Memory 读取。
        auto load_fragment = [&](int k, float* av, float* bv) {
            // A 的连续子块宽度决定向量读取宽度。
            constexpr int Width = S::subtile_m;
            #pragma unroll
            for (int i = 0; i < RM; i += Width) {
                // 通过 Lane Mapping 找到当前连续子块起点，读取 Width 个连续 A 元素。
                const int r = r0 + row_offset(i);
                load_shared_a<Width>(as[slot] + k * S::stride_a + r, av + i);
            }
            #pragma unroll
            // B 按列偏移逐元素读取；此处源码没有显式向量化 B 的 Shared Memory Load。
            for (int j = 0; j < RN; ++j)
                bv[j] = bs[slot][k * S::N + c0 + col_offset(j)];
        };
        // 寄存器流水线预热：先读入 k=0 的 Fragment。
        load_fragment(0, a_fragments[0], b_fragments[0]);
        #pragma unroll
        for (int k = 0; k < S::K; ++k) {
            // 用 k 的最低位选择当前 Fragment，偶数为 0，奇数为 1。
            const int current = k & 1;
            // 在当前 FMA 前预读下一 k 的操作数到另一组 Fragment；属于软件流水线，不是 cp.async。
            if (k + 1 < S::K)
                load_fragment(k + 1, a_fragments[current ^ 1], b_fragments[current ^ 1]);
            // 获取当前 Fragment，供后续外积计算使用。
            const float* av = a_fragments[current];
            const float* bv = b_fragments[current];
            #pragma unroll
            // 固定 k，执行 RM×RN 次 FMA；每个 A 元素复用 RN 次，每个 B 元素复用 RM 次。
            // ID 0 每线程每个 k 执行 64 次 FMA。
            for (int i = 0; i < RM; ++i) {
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    accum[i][j] = fmaf(av[i], bv[j], accum[i][j]);
            }
        }
        // All warps must finish reading this stage before it can be reused.
        // 等待下一 Tile 的复制，并确保所有 Warp 已读完当前 Tile，避免下一轮覆盖仍在使用的缓冲区。
        if (next) wait_stage();
        // 切换 Shared Memory 当前读缓冲区。
        slot ^= 1;
    }

    // 普通 GEMM 写入 C；Split-K 则为每个 part 选择独立的 M×N Workspace 区域。
    float* out = p.c;
    if constexpr (Split)
        out = p.workspace + size_t(blockIdx.y) * p.m * p.n;

    // 根据与读取时一致的 Lane Mapping，将每线程累加值写回全局输出坐标。
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        const size_t r = row + r0 + row_offset(i);
        #pragma unroll
        for (int j = 0; j < RN; ++j) {
            const size_t c = col + c0 + col_offset(j);
            // 边界 Tile 仅写回合法输出元素。
            if (full_tile || (r < size_t(p.m) && c < size_t(p.n))) {
                float* dst = out + r * p.n + c;
                // Split-K 只写原始部分和，alpha/beta 留给最终归约，避免重复应用 beta。
                if constexpr (Split) *dst = accum[i][j];
                else store(dst, accum[i][j], p.alpha, p.beta);
            }
        }
    }
}

// Independent output elements keep tiny problems free of CTA barriers.
// 【小矩阵路径】每个线程独立计算一个 C 元素，无 Shared Memory 或 CTA barrier。
static __global__ void direct(Problem p, size_t count) {
    // 由全局线程编号定位输出元素。
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    // K=0 或 alpha=0 时无需读取 A/B，只处理 beta*C。
    if (p.k == 0 || p.alpha == 0.0f) {
        if (p.beta == 0.0f) p.c[i] = 0.0f;
        else if (p.beta != 1.0f) p.c[i] *= p.beta;
        return;
    }
    // 将输出线性编号转换为行列，直接遍历 K 完成点积。
    size_t r = i / p.n, c = i % p.n;
    float sum = 0.0f;
    for (int k = 0; k < p.k; ++k)
        sum = fmaf(p.a[r * p.k + k], p.b[size_t(k) * p.n + c], sum);
    store(p.c + i, sum, p.alpha, p.beta);
}

// 【Split-K 归约】Groups 控制每个输出元素由多少个线程组协作累加。
template<int Groups>
__global__ void reduce(Problem p, size_t count, int parts) {
    // Groups=1 时每 CTA 处理 256 个输出；否则处理 32 个输出，每列由多个 y 线程协作。
    constexpr int columns = Groups == 1 ? 256 : 32;
    __shared__ float sums[Groups][columns];
    size_t i = size_t(blockIdx.x) * columns + threadIdx.x;
    float sum = 0.0f;
    if (i < count) {
        // 每个 y 线程处理 part=y,y+Groups,... 的中间结果。
        for (int part = threadIdx.y; part < parts; part += Groups)
            sum += p.workspace[size_t(part) * count + i];
    }
    // 多组模式先把各线程的部分和写入 Shared Memory，再同步。
    if constexpr (Groups > 1) {
        sums[threadIdx.y][threadIdx.x] = sum;
        __syncthreads();
        // 只保留 y=0 的线程负责跨组求和与最终写回。
        if (threadIdx.y != 0) return;
        #pragma unroll
        for (int g = 1; g < Groups; ++g) sum += sums[g][threadIdx.x];
    }
    // 归约完成后统一应用 alpha/beta。
    if (i < count) store(p.c + i, sum, p.alpha, p.beta);
}

// 【Host 启动逻辑】根据 S 配置 Grid、线程数、向量化条件和动态 Shared Memory。
template<class S>
cudaError_t launch_tiled(const Problem& p, int parts, cudaStream_t stream) {
    // 向上取整得到 M/N Tile 数。
    const unsigned mt = blocks(p.m, S::M), nt = blocks(p.n, S::N);
    const size_t count = size_t(p.m) * p.n;
    // A 行跨度 K 为 4 的倍数且基地址 16B 对齐时启用 float4。
    const bool vector_a = (p.k & 3) == 0 && (reinterpret_cast<std::uintptr_t>(p.a) & 15) == 0;
    // B 行跨度 N 为 4 的倍数且基地址 16B 对齐时启用 16B 复制。
    const bool vector_b = (p.n & 3) == 0 && (reinterpret_cast<std::uintptr_t>(p.b) & 15) == 0;
    // Grid.x 覆盖所有输出 Tile，Grid.y 对应 Split-K 的 part。
    const dim3 grid(mt * nt, parts);
    // A/B 各两套缓冲区；A 的大小必须包含 padding。
    constexpr int shared_bytes = 2 * sizeof(float) * (S::K * S::stride_a + S::K * S::N);
    // 动态 Shared Memory 超过 48KiB 时显式申请更高上限，设备不支持则返回错误。
    if constexpr (shared_bytes > 48 * 1024) {
        cudaError_t status = parts == 1
            ? cudaFuncSetAttribute(tiled<S, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes)
            : cudaFuncSetAttribute(tiled<S, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
        if (status != cudaSuccess) return status;
    }
    // parts=1 直接启动非 Split 模板，无需归约。
    if (parts == 1) {
        tiled<S, false><<<grid, S::threads, shared_bytes, stream>>>(p, mt, nt, vector_a, vector_b);
        return cudaGetLastError();
    }
    // 多 part 路径先计算 Workspace，再在同一 stream 中启动归约。
    tiled<S, true><<<grid, S::threads, shared_bytes, stream>>>(p, mt, nt, vector_a, vector_b);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return status;

    // part 较多时使用 8 个 y 线程组协作归约，否则每个输出由一个线程串行累加。
    if (parts >= 32)
        reduce<8><<<blocks(count, 32), dim3(32, 8), 0, stream>>>(p, count, parts);
    else
        reduce<1><<<blocks(count, 256), 256, 0, stream>>>(p, count, parts);
    return cudaGetLastError();
}

}  // namespace detail

// The first eight tile IDs use the same CTA/warp shapes as kernel13.
// 【启发式选型】根据 M/N/K 选择 Tile ID 与 Split-K 数量；这些阈值是代码中的固定规则，并非运行时自动调优。
inline Plan select_plan(int m, int n, int k) {
    // 极小问题、短 K 或部分向量形状走 direct，避免分块和同步开销。
    if (m <= 0 || n <= 0 || k <= 8 ||
        (size_t(m) * n <= 1024 && k <= 64) ||
        ((m == 1 || n == 1) && k <= 512)) return {-1, 1};

    // 极窄 N 且 K 较大时选窄 Tile，并增加 K 并行度。
    if (n <= 8 && k >= 256) return {8, k >= 16384 ? 256 : 8};
    if (n <= 16 && k >= 256) {
        if (k >= 16384) return {9, 128};
        return {10, m < 4096 ? 8 : 4};
    }
    // 其他较窄矩阵使用相应较小 Tile；较长 K 时允许 Split-K。
    if (n <= 32) return {5, k >= 512 ? 4 : 1};
    if (m <= 64) return {4, k >= 1024 ? 4 : 1};
    if (n <= 64) return {1, k >= 512 ? 4 : 1};
    // 中小矩阵使用较小输出 Tile，以减少边界浪费并增加 CTA 数。
    if (m <= 256 && n <= 256) return {6, k >= 512 ? 4 : 1};
    if (m <= 256 || n <= 256) return {2, k >= 512 ? 4 : 1};
    // 大 M/N 且 K 足够长时使用更宽的 ID 7；默认使用 ID 0。
    if (m >= 1536 && n >= 1536 && k >= 512) return {7, 1};
    return {0, 1};
}

// 限制实际 part 数不超过 K Tile 数，避免出现空的 K 分区。
inline int effective_parts(Plan plan, int k) {
    if (plan.tile == -1 || k <= 0) return 1;
    int tile_k = plan.tile >= 8 ? 32 : 16;
    return std::min(plan.parts, (k - 1) / tile_k + 1);
}

// 【Workspace】非 Split-K 不需要空间；Split-K 需要 M×N×parts×sizeof(float) 字节。
// Returns zero for a non-split plan. SIZE_MAX signals an invalid/oversize request.
inline size_t workspace_bytes(int m, int n, int k, Plan plan) {
    constexpr size_t limit = std::numeric_limits<size_t>::max();
    // 检查尺寸、计划编号和 part 数是否合法。
    if (m < 0 || n < 0 || k < 0 || plan.parts < 1 || plan.parts > 65535 ||
        plan.tile < -1 || plan.tile > 10) return limit;
    int parts = effective_parts(plan, k);
    if (parts == 1 || m == 0 || n == 0) return 0;
    const size_t count = size_t(m) * n;
    // 先除后乘检查最终字节数是否超出 size_t 上限。
    return count <= (limit / sizeof(float)) / parts ? count * parts * sizeof(float) : limit;
}

// A, B and C are contiguous row-major device buffers. Use disjoint buffers
// and keep them (including workspace) alive until work on stream completes.
// 【公开启动接口】校验输入、处理特殊情况、选择 direct 或模板 GEMM。
// 调用是 stream 异步提交，返回值不代表 GPU 已完成计算。
inline cudaError_t launch(
    int m, int n, int k, float alpha, const float* a, const float* b,
    float beta, float* c, float* workspace, size_t bytes, Plan plan,
    cudaStream_t stream = nullptr) {
    // 先计算所需 Workspace，同时利用该函数校验参数。
    const size_t needed = workspace_bytes(m, n, k, plan);
    if (needed == std::numeric_limits<size_t>::max()) return cudaErrorInvalidValue;
    // 空输出矩阵无需启动 kernel。
    if (m == 0 || n == 0) return cudaSuccess;
    const size_t count = size_t(m) * n;
    // Also bounds the one-dimensional CTA grid used by all paths.
    // 检查 C 指针及线性 Grid 规模上限。
    if (!c || count > size_t(2147483647) * 32) return cudaErrorInvalidValue;
    const detail::Problem p{m, n, k, a, b, c, workspace, alpha, beta};
    // 退化 GEMM 仅执行 beta 缩放，beta=1 时完全无需操作。
    if (k == 0 || alpha == 0.0f) {
        if (beta == 1.0f) return cudaSuccess;
        detail::direct<<<detail::blocks(count, 256), 256, 0, stream>>>(p, count);
        return cudaGetLastError();
    }
    // 正常 GEMM 必须具有有效的 A/B 指针。
    if (!a || !b) return cudaErrorInvalidValue;
    // 计划指定 direct 时，每线程独立计算一个输出。
    if (plan.tile == -1) {
        detail::direct<<<detail::blocks(count, 256), 256, 0, stream>>>(p, count);
        return cudaGetLastError();
    }
    // Split-K 必须提供足够的 Workspace。
    if (needed && (!workspace || bytes < needed)) return cudaErrorInvalidValue;
    const int parts = effective_parts(plan, k);
    // 【模板分发】将运行时 tile ID 映射为编译期 Shape 实例。
    // 宏展开生成全部 case；每个实例拥有固定分块参数。
    switch (plan.tile) {
#define GEMM14_DISPATCH(ID, BM, BN, WM, WN, BK, LN) \
        case ID: return detail::launch_tiled<detail::Shape<BM, BN, WM, WN, BK, LN>>(p, parts, stream);
        GEMM14_SHAPES(GEMM14_DISPATCH)
#undef GEMM14_DISPATCH
        default: return cudaErrorInvalidValue;
    }
}

// 清理配置宏，避免污染包含此头文件的其他代码。
#undef GEMM14_SHAPES
}  // namespace gemm14_combined_optimizations
