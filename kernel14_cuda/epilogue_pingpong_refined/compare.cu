#include "gemm.cuh"
#include "gemm_epilogue.cuh"
#include "gemm_ws_pingpong.cuh"
#include "gemm_epilogue_ws_pingpong.cuh"
#include "gemm_m1_epi_occ_bypass.cuh"
#include "gemm_m2_wspp_nostraggler.cuh"
#include "gemm_m3_wspp_swizzle8.cuh"
#include "gemm_m4_meta_orig.cuh"
#include "gemm_fused_wspp.cuh"
#include "gemm_fused_epi_wspp.cuh"
#include "gemm_fused_all.cuh"

#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "benchmark_data/gemm_problems.h"

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS status " + std::to_string(status));
}

struct Buffer {
    float* ptr = nullptr;
    explicit Buffer(size_t bytes) {
        if (bytes) check(cudaMalloc(&ptr, bytes));
    }
    ~Buffer() { if (ptr) cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Blas {
    cublasHandle_t handle;
    Blas() { check(cublasCreate(&handle)); }
    ~Blas() { cublasDestroy(handle); }
};

struct Event {
    cudaEvent_t event;
    Event() { check(cudaEventCreate(&event)); }
    ~Event() { cudaEventDestroy(event); }
};

template<class KernelPtr>
int query_occ(KernelPtr fn, int threads, int smem_bytes) {
    if (smem_bytes > 48 * 1024) {
        check(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    }
    int blocks = 0;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, threads, smem_bytes));
    return blocks;
}

void print_occupancy_table() {
    std::cout << "=== SM Hardware Occupancy Verification (All 11 Tiles) ===\n";
    std::cout << "Tile | Base (thr, smem) -> CTA/SM (mw) | OrigEpi -> CTA/SM (mw) | M1_EpiOcc -> CTA/SM (mw) | FusedWSPP (smem) -> CTA/SM | FusedEpiWSPP (smem) -> CTA/SM\n";

    auto row = [&](int id, auto sb, auto se, auto sm1, auto sfw, auto sfew, bool split) {
        using SB = decltype(sb);
        using SE = decltype(se);
        using SM1 = decltype(sm1);
        using SFW = decltype(sfw);
        using SFEW = decltype(sfew);

        constexpr int smem_b = 2 * sizeof(float) * (SB::K * SB::stride_a + SB::K * SB::N);
        constexpr int smem_e = sizeof(float) * SE::mainloop_smem_floats;
        constexpr int smem_m1 = sizeof(float) * SM1::mainloop_smem_floats;
        constexpr size_t bar_fw = ((size_t(2) * SFW::pipe_floats * sizeof(float) + 15) & ~size_t(15));
        constexpr int smem_fw = static_cast<int>(bar_fw + (4 * SFW::stages + 2) * sizeof(uint64_t));
        constexpr size_t epi_off = ((size_t(2) * SFEW::pipe_floats * sizeof(float) + 127) & ~size_t(127));
        constexpr size_t bar_few = ((epi_off + size_t(SFEW::epi_smem_floats) * sizeof(float) + 15) & ~size_t(15));
        constexpr int smem_few = static_cast<int>(bar_few + (4 * SFEW::stages + 2) * sizeof(uint64_t));

        int ob = split ? query_occ(gemm14_combined_optimizations::detail::tiled<SB, true>, SB::threads, smem_b)
                       : query_occ(gemm14_combined_optimizations::detail::tiled<SB, false>, SB::threads, smem_b);
        int oe = split ? query_occ(gemm14_epilogue::detail::tiled<SE, true, false>, SE::threads, smem_e)
                       : query_occ(gemm14_epilogue::detail::tiled<SE, false, false>, SE::threads, smem_e);
        int om1 = split ? query_occ(gemm14_m1_epi_occ_bypass::detail::tiled<SM1, true, false, (SM1::N >= 32)>, SM1::threads, smem_m1)
                        : query_occ(gemm14_m1_epi_occ_bypass::detail::tiled<SM1, false, false, (SM1::N >= 32)>, SM1::threads, smem_m1);
        int ofw = split ? query_occ(gemm14_fused_wspp::detail::ws_pingpong_kernel<SFW, true>, SFW::cta_threads, smem_fw)
                        : query_occ(gemm14_fused_wspp::detail::ws_pingpong_kernel<SFW, false>, SFW::cta_threads, smem_fw);
        int ofew = split ? query_occ(gemm14_fused_epi_wspp::detail::epilogue_ws_pingpong_kernel<SFEW, true, false, SFEW::use_smem_epi>, SFEW::cta_threads, smem_few)
                         : query_occ(gemm14_fused_epi_wspp::detail::epilogue_ws_pingpong_kernel<SFEW, false, false, SFEW::use_smem_epi>, SFEW::cta_threads, smem_few);

        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "T%-2d  | %3dx%-3d (%3dt,%4.1fKB) -> %d (%2d mw) | %d (%2d mw)             | %d (%2d mw)               | %4.1fKB -> %d CTA            | %4.1fKB -> %d CTA\n",
            id, SB::M, SB::N, SB::threads, smem_b / 1024.0, ob, ob * (SB::threads / 32),
            oe, oe * (SE::threads / 32),
            om1, om1 * (SM1::threads / 32),
            smem_fw / 1024.0, ofw,
            smem_few / 1024.0, ofew);
        std::cout << buf;
    };

    row(0, gemm14_combined_optimizations::detail::Shape<128,128,32,64,16,8>{},
           gemm14_epilogue::detail::Shape<128,128,32,64,16,8>{},
           gemm14_m1_epi_occ_bypass::detail::Shape<128,128,32,64,16,8,2>{},
           gemm14_fused_wspp::detail::Shape<64,128,32,64,16,3,1,72,168,8>{},
           gemm14_fused_epi_wspp::detail::Shape<64,128,32,64,16,3,4,1,72,168,8>{}, false);
    row(1, gemm14_combined_optimizations::detail::Shape<128,64,32,32,16,8>{},
           gemm14_epilogue::detail::Shape<128,64,32,32,16,8>{},
           gemm14_m1_epi_occ_bypass::detail::Shape<128,64,32,32,16,8,2>{},
           gemm14_fused_wspp::detail::Shape<128,64,64,32,16,3,1,72,168,4>{},
           gemm14_fused_epi_wspp::detail::Shape<128,64,64,32,16,3,2,1,72,168,4>{}, true);
    row(2, gemm14_combined_optimizations::detail::Shape<64,128,32,32,16,8>{},
           gemm14_epilogue::detail::Shape<64,128,32,32,16,8>{},
           gemm14_m1_epi_occ_bypass::detail::Shape<64,128,32,32,16,8,2>{},
           gemm14_fused_wspp::detail::Shape<64,128,32,64,16,3,1,72,168,4>{},
           gemm14_fused_epi_wspp::detail::Shape<64,128,32,64,16,3,4,1,72,168,4>{}, true);
    row(3, gemm14_combined_optimizations::detail::Shape<64,64,32,32,16,8>{},
           gemm14_epilogue::detail::Shape<64,64,32,32,16,8>{},
           gemm14_m1_epi_occ_bypass::detail::Shape<64,64,32,32,16,8,4>{},
           gemm14_fused_wspp::detail::Shape<64,64,32,32,16,3,1,72,168,4>{},
           gemm14_fused_epi_wspp::detail::Shape<64,64,32,32,16,3,4,1,72,168,4>{}, false);
    row(4, gemm14_combined_optimizations::detail::Shape<32,64,16,32,16,8>{},
           gemm14_epilogue::detail::Shape<32,64,16,32,16,8>{},
           gemm14_m1_epi_occ_bypass::detail::Shape<32,64,16,32,16,8,5>{},
           gemm14_fused_wspp::detail::Shape<32,64,16,32,16,2,2,64,88,4>{},
           gemm14_fused_epi_wspp::detail::Shape<32,64,16,32,16,2,4,2,64,88,4>{}, true);
    row(5, gemm14_combined_optimizations::detail::Shape<64,32,32,16,16,4>{},
           gemm14_epilogue::detail::Shape<64,32,32,16,16,4>{},
           gemm14_m1_epi_occ_bypass::detail::Shape<64,32,32,16,16,4,4>{},
           gemm14_fused_wspp::detail::Shape<64,32,32,16,16,2,2,64,88,4>{},
           gemm14_fused_epi_wspp::detail::Shape<64,32,32,16,16,2,4,2,64,88,4>{}, true);
    row(6, gemm14_combined_optimizations::detail::Shape<32,32,16,16,16,8>{},
           gemm14_epilogue::detail::Shape<32,32,16,16,16,8>{},
           gemm14_m1_epi_occ_bypass::detail::Shape<32,32,16,16,16,8,5>{},
           gemm14_fused_wspp::detail::Shape<32,32,16,16,16,2,2,64,88,4>{},
           gemm14_fused_epi_wspp::detail::Shape<32,32,16,16,16,2,4,2,64,88,4>{}, true);
    row(7, gemm14_combined_optimizations::detail::Shape<128,256,32,64,16,8>{},
           gemm14_epilogue::detail::Shape<128,256,32,64,16,8>{},
           gemm14_m1_epi_occ_bypass::detail::Shape<128,256,32,64,16,8,1>{},
           gemm14_fused_wspp::detail::Shape<64,128,32,64,16,3,1,72,168,8>{},
           gemm14_fused_epi_wspp::detail::Shape<64,128,32,64,16,3,4,1,72,168,8>{}, false);
    row(8, gemm14_combined_optimizations::detail::Shape<32,8,8,8,32,8>{},
           gemm14_epilogue::detail::Shape<32,8,8,8,32,8>{},
           gemm14_m1_epi_occ_bypass::detail::Shape<32,8,8,8,32,8,5>{},
           gemm14_fused_wspp::detail::Shape<32,8,8,8,32,2,2,64,88,4>{},
           gemm14_fused_epi_wspp::detail::Shape<32,8,8,8,32,2,2,2,64,88,4>{}, true);
    row(9, gemm14_combined_optimizations::detail::Shape<32,16,8,16,32,8>{},
           gemm14_epilogue::detail::Shape<32,16,8,16,32,8>{},
           gemm14_m1_epi_occ_bypass::detail::Shape<32,16,8,16,32,8,6>{},
           gemm14_fused_wspp::detail::Shape<32,16,8,16,32,2,2,64,88,4>{},
           gemm14_fused_epi_wspp::detail::Shape<32,16,8,16,32,2,2,2,64,88,4>{}, true);
    row(10, gemm14_combined_optimizations::detail::Shape<64,16,16,16,32,8>{},
            gemm14_epilogue::detail::Shape<64,16,16,16,32,8>{},
            gemm14_m1_epi_occ_bypass::detail::Shape<64,16,16,16,32,8,3>{},
            gemm14_fused_wspp::detail::Shape<64,16,16,16,32,2,2,64,88,4>{},
            gemm14_fused_epi_wspp::detail::Shape<64,16,16,16,32,2,4,2,64,88,4>{}, true);
}

using Key = std::tuple<int, int, int>;
struct Case { int m, n, k; std::string group; };

std::vector<Case> cases(const std::string& mode) {
    if (mode == "smoke") {
        return {{129, 257, 35, "smoke"}, {132, 260, 36, "smoke"}};
    }
    if (mode == "quick") {
        return {
            // Q1: Tile 0 N%128!=0 straggler & Tile 5
            {1024, 700, 512, "quick"},
            {512, 1500, 1536, "quick"},
            {3072, 32, 1024, "quick"},
            // Q2: Large Tile 7 (aligned & odd N)
            {2048, 7000, 2048, "quick"},
            {2560, 7133, 2560, "quick"},
            {3072, 6000, 1024, "quick"},
            // Q3: Short K & Split-K synergy
            {3072, 1500, 128, "quick"},
            {4224, 1500, 176, "quick"},
            {3072, 128, 1024, "quick"},
            {2048, 16, 2048, "quick"},
            // Q4: M=35, N<=8, K=500k, and 32MB L2 cliff (M>=6144, N>=24000)
            {35, 8457, 2048, "quick"},
            {4608, 4, 1536, "quick"},
            {512, 16, 500000, "quick"},
            {6144, 24000, 2048, "quick"},
            {8448, 48000, 2816, "quick"},
        };
    }
    std::set<Key> seen;
    std::vector<Case> result;
    auto add = [&](int m, int n, int k, const char* group) {
        if (seen.emplace(m, n, k).second) result.push_back({m, n, k, group});
    };
    auto add_shapes = [&](const auto& dataset, const char* group) {
        seen.clear();
        for (const auto& problem : dataset)
            add(std::get<0>(problem), std::get<1>(problem), std::get<2>(problem), group);
    };
    add_shapes(training_set, "deepbench_training");
    add_shapes(inference_server_set, "deepbench_server");
    add_shapes(inference_device_set, "deepbench_device");
    return result;
}

using Launch = std::function<void(float, float)>;
constexpr size_t methods = 12;
constexpr size_t blas_index = methods - 1;
constexpr std::array<const char*, methods> names{
    "orig_base",
    "orig_epi",
    "orig_wspp",
    "orig_both",
    "m1_epi_occ",
    "m2_wspp_nostrag",
    "m3_wspp_swiz8",
    "m4_meta_orig",
    "fused_wspp",
    "fused_epi_wspp",
    "fused_all",
    "cublas"
};

std::array<double, methods> time_methods(const std::array<Launch, methods>& launch, size_t case_index) {
    Event begin, end;
    auto batch = [&](size_t method, int repeats) {
        check(cudaEventRecord(begin.event));
        for (int i = 0; i < repeats; ++i) launch[method](1.0f, 0.0f);
        check(cudaEventRecord(end.event));
        check(cudaEventSynchronize(end.event));
        float ms = 0;
        check(cudaEventElapsedTime(&ms, begin.event, end.event));
        return double(ms) / repeats;
    };
    std::array<int, methods> repeats;
    for (size_t offset = 0; offset < methods; ++offset) {
        const size_t method = (case_index + offset) % methods;
        for (int i = 0; i < 5; ++i) launch[method](1.0f, 0.0f);
        check(cudaDeviceSynchronize());
        const double pilot = batch(method, 3);
        repeats[method] = std::clamp(int(8.0 / std::max(pilot, 0.001)), 3, 1500);
    }
    constexpr size_t batches = 5;
    std::array<std::array<double, batches>, methods> samples;
    for (size_t round = 0; round < batches; ++round) {
        for (size_t offset = 0; offset < methods; ++offset) {
            const size_t method = (case_index + round + offset) % methods;
            samples[method][round] = batch(method, repeats[method]);
        }
    }
    std::array<double, methods> result;
    for (size_t method = 0; method < methods; ++method) {
        std::sort(samples[method].begin(), samples[method].end());
        result[method] = samples[method][batches / 2];
    }
    return result;
}

struct Validation {
    bool pass = true;
    double max_abs = 0.0, max_scaled = 0.0;
};

void compare_element(Validation& result, float actual, double expected) {
    const double error = std::abs(double(actual) - expected);
    const double scaled = error / (0.002 + 0.0002 * std::abs(expected));
    result.pass &= std::isfinite(actual) && std::isfinite(expected) && scaled <= 1.0;
    result.max_abs = std::max(result.max_abs, error);
    result.max_scaled = std::max(result.max_scaled, scaled);
}

bool run_case(const Case& shape, gemm14_combined_optimizations::Plan plan, const Blas& blas,
              std::mt19937& rng, std::ostream& csv, size_t index, bool smoke) {
    const auto [m, n, k, group] = shape;
    const size_t count = size_t(m) * n;
    std::vector<float> a(size_t(m) * k), b(size_t(k) * n), initial(count), got(count), ref(count);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    for (float& x : a) x = random(rng);
    for (float& x : b) x = random(rng);
    for (float& x : initial) x = random(rng);

    const size_t a_bytes = a.size() * sizeof(float), b_bytes = b.size() * sizeof(float);
    const size_t c_bytes = count * sizeof(float);
    Buffer da(std::max(sizeof(float), a_bytes)), db(std::max(sizeof(float), b_bytes));
    Buffer dc(c_bytes);
    if (a_bytes) check(cudaMemcpy(da.ptr, a.data(), a_bytes, cudaMemcpyHostToDevice));
    if (b_bytes) check(cudaMemcpy(db.ptr, b.data(), b_bytes, cudaMemcpyHostToDevice));
    const size_t work_bytes = gemm14_combined_optimizations::workspace_bytes(m, n, k, plan);
    if (work_bytes == std::numeric_limits<size_t>::max()) throw std::runtime_error("Invalid plan");
    Buffer workspace(work_bytes);

    auto custom = [&](auto entry, auto get_bytes, auto typed_plan) -> Launch {
        if (get_bytes(m, n, k, typed_plan) != work_bytes)
            throw std::runtime_error("Inconsistent workspace size");
        return [&, entry, typed_plan](float alpha, float beta) {
            check(entry(m, n, k, alpha, da.ptr, db.ptr, beta, dc.ptr,
                        workspace.ptr, work_bytes, typed_plan, nullptr));
        };
    };
#define CUSTOM(ns) custom(ns::launch, ns::workspace_bytes, ns::Plan{plan.tile, plan.parts})
    std::array<Launch, methods> launch{
        CUSTOM(gemm14_combined_optimizations),
        CUSTOM(gemm14_epilogue),
        CUSTOM(gemm14_ws_pingpong),
        CUSTOM(gemm14_epilogue_ws_pingpong),
        CUSTOM(gemm14_m1_epi_occ_bypass),
        CUSTOM(gemm14_m2_wspp_nostraggler),
        CUSTOM(gemm14_m3_wspp_swizzle8),
        CUSTOM(gemm14_m4_meta_orig),
        CUSTOM(gemm14_fused_wspp),
        CUSTOM(gemm14_fused_epi_wspp),
        CUSTOM(gemm14_fused_all),
        [&](float alpha, float beta) {
            if (count)
                check(cublasSgemm(blas.handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k,
                                  &alpha, db.ptr, n, da.ptr, std::max(k, 1), &beta, dc.ptr, n));
        },
    };
#undef CUSTOM

    std::array<Validation, methods> results{};
    if (count) {
        const size_t sample_count = count <= 4096 && k <= 512 ? count : std::min(count, size_t(32));
        std::vector<std::pair<size_t, double>> samples;
        for (size_t sample = 0; sample < sample_count; ++sample) {
            const size_t at = sample_count == count ? sample : (sample * 2654435761ULL + 17) % count;
            double sum = 0.0;
            for (int q = 0; q < k; ++q)
                sum += double(a[(at / n) * k + q]) * b[size_t(q) * n + at % n];
            samples.emplace_back(at, sum);
        }
        for (auto [alpha, beta] : std::initializer_list<std::pair<float, float>>{
                {1.0f, 0.0f}, {-0.75f, 0.5f}, {0.0f, 1.0f}}) {
            auto evaluate = [&](size_t method, std::vector<float>& output) {
                check(cudaMemcpy(dc.ptr, initial.data(), c_bytes, cudaMemcpyHostToDevice));
                launch[method](alpha, beta);
                check(cudaDeviceSynchronize());
                check(cudaMemcpy(output.data(), dc.ptr, c_bytes, cudaMemcpyDeviceToHost));
                for (auto [at, sum] : samples)
                    compare_element(results[method], output[at],
                                    double(alpha) * sum + double(beta) * initial[at]);
            };
            evaluate(blas_index, ref);
            for (size_t method = 0; method < blas_index; ++method) {
                evaluate(method, got);
                for (size_t i = 0; i < count; ++i)
                    compare_element(results[method], got[i], ref[i]);
            }
        }
    } else {
        for (const auto& run : launch) run(1.0f, 0.0f);
    }

    const double flops = 2.0 * m * n * k;
    std::array<double, methods> times{};
    if (flops > 0 && !smoke) times = time_methods(launch, index);
    const double blas_ms = times[blas_index];
    bool pass = true;
    for (size_t method = 0; method < methods; ++method) {
        const double ms = times[method];
        const auto& result = results[method];
        const double gflops = ms > 0 ? flops / (ms * 1e6) : 0.0;
        const double over_cublas = ms > 0 ? blas_ms / ms : 0.0;
        csv << group << ',' << m << ',' << n << ',' << k << ',' << names[method] << ','
            << ms << ',' << gflops << ',' << over_cublas << ','
            << (result.pass ? "PASS" : "FAIL") << ',' << result.max_abs << ',' << result.max_scaled << ','
            << plan.tile << ',' << gemm14_combined_optimizations::effective_parts(plan, k) << '\n';
        if (!result.pass) std::cerr << "  FAIL " << names[method] << " scaled_err=" << result.max_scaled << '\n';
        pass &= result.pass;
    }
    csv.flush();
    if (!smoke) {
        auto fmt = [&](size_t idx) {
            char b[64];
            std::snprintf(b, sizeof(b), "%6.1f(%5.1f%%)",
                          times[idx] > 0 ? flops / (times[idx] * 1e6) : 0.0,
                          times[idx] > 0 ? 100.0 * blas_ms / times[idx] : 0.0);
            return std::string(b);
        };
        std::cout << std::left << std::setw(18) << group << ' '
                  << std::right << std::setw(5) << m << 'x' << std::setw(5) << n << 'x' << std::setw(6) << k
                  << "  base=" << fmt(0)
                  << "  m1=" << fmt(4)
                  << "  m2=" << fmt(5)
                  << "  m3=" << fmt(6)
                  << "  m4=" << fmt(7)
                  << "  fBoth=" << fmt(9)
                  << "  fAll=" << fmt(10)
                  << "  cublas=" << std::fixed << std::setprecision(1) << (blas_ms > 0 ? flops / (blas_ms * 1e6) : 0.0)
                  << (pass ? " PASS" : " FAIL") << std::endl;
    } else {
        std::cout << group << ' ' << m << 'x' << n << 'x' << k << " tile " << plan.tile
                  << " parts " << plan.parts << (pass ? " PASS" : " FAIL") << std::endl;
    }
    return pass;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--occ") {
            print_occupancy_table();
            return 0;
        }
        if (argc < 2 || argc > 3)
            throw std::runtime_error("Usage: compare <output.csv> [--smoke|--quick] | compare --occ");
        std::string mode = "deepbench";
        if (argc == 3) {
            std::string arg = argv[2];
            if (arg == "--smoke") mode = "smoke";
            else if (arg == "--quick") mode = "quick";
            else throw std::runtime_error("Unknown option: " + arg);
        }
        const bool smoke = (mode == "smoke");
        int runtime, driver, blas_version;
        cudaDeviceProp gpu{};
        check(cudaGetDeviceProperties(&gpu, 0));
        check(cudaRuntimeGetVersion(&runtime));
        check(cudaDriverGetVersion(&driver));
        Blas blas;
        check(cublasSetMathMode(blas.handle, CUBLAS_PEDANTIC_MATH));
        check(cublasGetVersion(blas.handle, &blas_version));
        std::cout << gpu.name << " (SM " << gpu.major << '.' << gpu.minor << ", "
                  << gpu.multiProcessorCount << " SMs), CUDA Runtime " << runtime
                  << ", CUDA Driver API " << driver << ", cuBLAS " << blas_version << std::endl;
        std::ofstream csv(argv[1]);
        if (!csv) throw std::runtime_error("Cannot open results CSV");
        csv << "group,M,N,K,method,ms,GFLOPS,over_cublas,validation,max_abs_error,max_scaled_error,tile,parts\n"
            << std::setprecision(12);
        std::mt19937 rng(20261125);
        bool pass = true;
        size_t index = 0;
        for (const auto& shape : cases(mode)) {
            if (smoke) {
                for (int tile = 0; tile < 11; ++tile) {
                    pass &= run_case(shape, {tile, 1}, blas, rng, csv, index++, true);
                    pass &= run_case(shape, {tile, 2}, blas, rng, csv, index++, true);
                }
            } else {
                pass &= run_case(shape, gemm14_combined_optimizations::select_plan(shape.m, shape.n, shape.k),
                                 blas, rng, csv, index++, false);
            }
        }
        return pass ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
