#include "gemm.cuh"

#include <cublas_v2.h>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <sstream>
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

template<class F>
double timing(F launch) {
    Event begin, end;
    for (int i = 0; i < 5; ++i) launch();
    check(cudaDeviceSynchronize());
    auto batch = [&](int repeat) {
        check(cudaEventRecord(begin.event));
        for (int i = 0; i < repeat; ++i) launch();
        check(cudaEventRecord(end.event));
        check(cudaEventSynchronize(end.event));
        float ms;
        check(cudaEventElapsedTime(&ms, begin.event, end.event));
        return double(ms) / repeat;
    };
    double pilot = batch(3);
    int repeat = std::clamp(int(20.0 / std::max(pilot, 0.001)), 3, 2000);
    std::array<double, 5> times;
    for (double& time : times) time = batch(repeat);
    std::sort(times.begin(), times.end());
    return times[2];
}

using Key = std::tuple<int, int, int>;
struct Case { int m, n, k; std::string group; };

std::vector<Case> cases(bool all, bool all_shapes) {
    if (std::getenv("METHOD_SMOKE"))
        return {{1, 1, 0, "smoke"}, {65, 33, 31, "smoke"}, {129, 257, 35, "smoke"},
                {512, 8, 500000, "smoke"}, {256, 256, 4096, "smoke"}};
    std::set<Key> seen;
    std::vector<Case> result;
    auto add = [&](int m, int n, int k, const char* group) {
        if (seen.emplace(m, n, k).second) result.push_back({m, n, k, group});
    };
    if (all_shapes) {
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
    for (int x : {1, 2, 7, 16, 31, 32, 63, 64, 127, 128, 129, 255, 256, 257,
                  511, 512, 513, 1024, 1025, 2048, 2049, 4096})
        add(x, x, x, "square");
    for (auto [m, n, k] : std::initializer_list<Key>{
        {1, 1024, 257}, {1024, 1, 257}, {17, 4097, 33}, {4097, 17, 33},
        {63, 65, 7}, {127, 129, 9}, {129, 127, 15}, {128, 128, 17},
        {255, 257, 31}, {257, 255, 33}, {1000, 1000, 1000}, {1023, 1025, 1027},
        {2048, 128, 512}, {128, 2048, 512}, {256, 256, 4096}, {1024, 1024, 1},
        {1024, 1024, 0}, {0, 17, 31}, {17, 0, 31}})
        add(m, n, k, "edge_rect");
    int selected = 0;
    for (auto [m, n, k, trans_a, trans_b] : training_set) {
        if (trans_a || trans_b) continue;
        if (!all && selected == 12) break;
        add(m, n, k, "deepbench_nn");
        ++selected;
    }
    return result;
}

template<class Parse>
void read_csv(const std::string& path, Parse parse) {
    if (path.empty()) return;
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open " + path);
    for (std::string line; std::getline(file, line);) {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream fields(line);
        parse(fields);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        bool all = false, all_shapes = false;
        std::string output = "benchmark_results.csv", plan_file, baseline_file;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--deepbench-all") all = true;
            else if (arg == "--deepbench-shapes") all_shapes = true;
            else if (arg == "--csv" && i + 1 < argc) output = argv[++i];
            else if (arg == "--plan" && i + 1 < argc) plan_file = argv[++i];
            else if (arg == "--baseline" && i + 1 < argc) baseline_file = argv[++i];
            else throw std::runtime_error(
                "Usage: benchmark_gemm [--deepbench-all] [--deepbench-shapes] [--csv path] [--plan path] [--baseline path]");
        }
        std::map<Key, gemm14_combined_optimizations::Plan> overrides;
        read_csv(plan_file, [&](std::istream& row) {
            int m, n, k, tile, parts;
            if (row >> m >> n >> k >> tile >> parts)
                overrides.emplace(Key{m, n, k}, gemm14_combined_optimizations::Plan{tile, parts});
        });
        std::map<Key, double> baseline_ms;
        read_csv(baseline_file, [&](std::istream& row) {
            std::string group, validation;
            int m, n, k;
            double ms, ignored;
            if (!(row >> group >> m >> n >> k >> ms)) return;
            for (int col = 0; col < 6; ++col) row >> ignored;
            if (row >> validation && validation == "PASS" && ms > 0.0)
                baseline_ms.emplace(Key{m, n, k}, ms);
        });

        int device, runtime, driver, blas_version;
        cudaDeviceProp gpu{};
        check(cudaGetDevice(&device));
        check(cudaGetDeviceProperties(&gpu, device));
        check(cudaRuntimeGetVersion(&runtime));
        check(cudaDriverGetVersion(&driver));
        Blas blas;
        check(cublasSetMathMode(blas.handle, CUBLAS_PEDANTIC_MATH));
        check(cublasGetVersion(blas.handle, &blas_version));
        std::cout << gpu.name << ", CUDA Runtime " << runtime
                  << ", CUDA Driver API " << driver << ", cuBLAS " << blas_version << '\n';

        std::ofstream csv(output);
        if (!csv) throw std::runtime_error("Cannot open output " + output);
        csv << "group,M,N,K,custom_ms,cublas_ms,custom_GFLOPS,cublas_GFLOPS,"
               "custom_over_cublas,max_abs_error,max_scaled_error,validation,tile,parts,custom_over_kernel13\n";
        csv << std::setprecision(10);

        std::mt19937 rng(20261125);
        std::uniform_real_distribution<float> random(-1, 1);
        int failures = 0, index = 0, compared = 0, above_target = 0;
        double log_ratios = 0.0;
        for (auto [m, n, k, group] : cases(all, all_shapes)) {
            const Key key{m, n, k};
            const size_t count = size_t(m) * n;
            std::vector<float> a(size_t(m) * k), b(size_t(k) * n), initial(count);
            std::vector<float> got(count), ref(count);
            for (float& x : a) x = random(rng);
            for (float& x : b) x = random(rng);
            for (float& x : initial) x = random(rng);
            auto bytes = [](const auto& v) { return v.size() * sizeof(float); };
            Buffer da(std::max(sizeof(float), bytes(a))), db(std::max(sizeof(float), bytes(b)));
            Buffer dc(bytes(initial)), dr(bytes(initial));
            if (!a.empty()) check(cudaMemcpy(da.ptr, a.data(), bytes(a), cudaMemcpyHostToDevice));
            if (!b.empty()) check(cudaMemcpy(db.ptr, b.data(), bytes(b), cudaMemcpyHostToDevice));

            auto selected = overrides.find(key);
            auto plan = selected != overrides.end() ? selected->second : gemm14_combined_optimizations::select_plan(m, n, k);
            const size_t work_bytes = gemm14_combined_optimizations::workspace_bytes(m, n, k, plan);
            if (work_bytes == std::numeric_limits<size_t>::max()) throw std::runtime_error("Invalid plan");
            Buffer workspace(work_bytes);
            auto custom = [&](float alpha, float beta) {
                check(gemm14_combined_optimizations::launch(m, n, k, alpha, da.ptr, db.ptr, beta, dc.ptr,
                                     workspace.ptr, work_bytes, plan));
            };
            auto reference = [&](float alpha, float beta) {
                if (count)
                    check(cublasSgemm(blas.handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k,
                                      &alpha, db.ptr, n, da.ptr, std::max(k, 1), &beta, dr.ptr, n));
            };

            bool pass = true;
            double max_abs = 0.0, max_scaled = 0.0;
            if (count) {
                for (auto [alpha, beta] : std::initializer_list<std::pair<float, float>>{
                    {1.0f, 0.0f}, {-0.75f, 0.5f}, {0.0f, 1.0f}}) {
                    check(cudaMemcpy(dc.ptr, initial.data(), bytes(initial), cudaMemcpyHostToDevice));
                    check(cudaMemcpy(dr.ptr, initial.data(), bytes(initial), cudaMemcpyHostToDevice));
                    custom(alpha, beta);
                    reference(alpha, beta);
                    check(cudaDeviceSynchronize());
                    check(cudaMemcpy(got.data(), dc.ptr, bytes(got), cudaMemcpyDeviceToHost));
                    check(cudaMemcpy(ref.data(), dr.ptr, bytes(ref), cudaMemcpyDeviceToHost));
                    for (size_t i = 0; i < count; ++i) {
                        const double err = std::abs(double(got[i]) - ref[i]);
                        const double scaled = err / (0.002 + 0.0002 * std::abs(ref[i]));
                        max_abs = std::max(max_abs, err);
                        max_scaled = std::max(max_scaled, scaled);
                        pass &= std::isfinite(got[i]) && std::isfinite(ref[i]) && scaled <= 1.0;
                    }
                    const size_t samples = count <= 4096 && k <= 512 ? count : std::min(count, size_t(32));
                    for (size_t sample = 0; sample < samples; ++sample) {
                        const size_t at = samples == count ? sample : (sample * 2654435761ULL + 17) % count;
                        double sum = 0.0;
                        for (int q = 0; q < k; ++q)
                            sum += double(a[(at / n) * k + q]) * b[size_t(q) * n + at % n];
                        const double expected = double(alpha) * sum + double(beta) * initial[at];
                        const double tol = 0.002 + 0.0002 * std::abs(expected);
                        pass &= std::abs(got[at] - expected) <= tol &&
                                std::abs(ref[at] - expected) <= tol;
                    }
                }
            }

            double ms = 0.0, ref_ms = 0.0;
            if (count && !std::getenv("METHOD_SMOKE")) {
                auto native_time = [&] { return timing([&] { custom(1, 0); }); };
                auto blas_time = [&] { return timing([&] { reference(1, 0); }); };
                if ((index++) % 2) { ref_ms = blas_time(); ms = native_time(); }
                else { ms = native_time(); ref_ms = blas_time(); }
            }
            const double flops = 2.0 * m * n * k / 1e6;
            const double gflops = ms > 0 ? flops / ms : 0.0;
            const double ref_gflops = ref_ms > 0 ? flops / ref_ms : 0.0;
            auto baseline = baseline_ms.find(key);
            csv << group << ',' << m << ',' << n << ',' << k << ',' << ms << ',' << ref_ms
                << ',' << gflops << ',' << ref_gflops << ',' << (ref_gflops > 0 ? ref_ms / ms : 0.0)
                << ',' << max_abs << ',' << max_scaled << ',' << (pass ? "PASS" : "FAIL")
                << ',' << plan.tile << ',' << gemm14_combined_optimizations::effective_parts(plan, k) << ',';
            if (pass && flops > 0 && ms > 0 && baseline != baseline_ms.end()) {
                double ratio = baseline->second / ms;
                csv << ratio;
                log_ratios += std::log(ratio);
                ++compared;
                if (ratio >= 0.9) ++above_target;
            }
            csv << '\n';
            csv.flush();
            std::cout << m << 'x' << n << 'x' << k << "  " << gflops
                      << " GFLOPS  " << (pass ? "PASS" : "FAIL") << std::endl;
            if (!pass) ++failures;
        }
        if (compared)
            std::cout << "kernel14/kernel13 geometric mean: " << std::exp(log_ratios / compared)
                      << "; >=90%: " << above_target << '/' << compared << '\n';
        return failures ? 2 : 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
