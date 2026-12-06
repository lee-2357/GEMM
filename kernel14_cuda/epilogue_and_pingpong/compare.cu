#include "gemm.cuh"
#include "gemm_epilogue.cuh"
#include "gemm_ws_pingpong.cuh"
#include "gemm_epilogue_ws_pingpong.cuh"

#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <cmath>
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

using Key = std::tuple<int, int, int>;
struct Case { int m, n, k; std::string group; };

std::vector<Case> cases(const std::string& mode) {
    if (mode == "smoke") {
        return {{129, 257, 35, "smoke"}, {132, 260, 36, "smoke"}};
    }
    if (mode == "quick") {
        return {
            {1024, 1024, 1024, "quick"},
            {2048, 2048, 2048, "quick"},
            {4096, 4096, 4096, "quick"},
            {512, 24000, 2048, "quick"},
            {1024, 48000, 2048, "quick"},
            {2048, 7000, 2048, "quick"},
            {2048, 7133, 2048, "quick"},
            {35, 8457, 2048, "quick"},
            {1760, 128, 1760, "quick"},
            {1760, 32, 1760, "quick"},
            {512, 8, 500000, "quick"},
            {3072, 1500, 1024, "quick"},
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
constexpr size_t methods = 5;
constexpr size_t blas_index = methods - 1;
constexpr std::array<const char*, methods> names{
    "baseline", "epilogue", "ws_pingpong", "epilogue_ws_pingpong", "cublas"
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
        std::cout << std::left << std::setw(18) << group << ' '
                  << std::right << std::setw(5) << m << 'x' << std::setw(5) << n << 'x' << std::setw(6) << k
                  << "  base=" << std::fixed << std::setprecision(1) << (times[0] > 0 ? flops / (times[0] * 1e6) : 0.0)
                  << " (" << (times[0] > 0 ? 100.0 * blas_ms / times[0] : 0.0) << "%)"
                  << "  epi=" << (times[1] > 0 ? flops / (times[1] * 1e6) : 0.0)
                  << " (" << (times[1] > 0 ? 100.0 * blas_ms / times[1] : 0.0) << "%)"
                  << "  wspp=" << (times[2] > 0 ? flops / (times[2] * 1e6) : 0.0)
                  << " (" << (times[2] > 0 ? 100.0 * blas_ms / times[2] : 0.0) << "%)"
                  << "  both=" << (times[3] > 0 ? flops / (times[3] * 1e6) : 0.0)
                  << " (" << (times[3] > 0 ? 100.0 * blas_ms / times[3] : 0.0) << "%)"
                  << "  cublas=" << (blas_ms > 0 ? flops / (blas_ms * 1e6) : 0.0)
                  << (pass ? "  PASS" : "  FAIL") << std::endl;
    } else {
        std::cout << group << ' ' << m << 'x' << n << 'x' << k << " tile " << plan.tile
                  << " parts " << plan.parts << (pass ? " PASS" : " FAIL") << std::endl;
    }
    return pass;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || argc > 3)
            throw std::runtime_error("Usage: compare <output.csv> [--smoke|--quick]");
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
