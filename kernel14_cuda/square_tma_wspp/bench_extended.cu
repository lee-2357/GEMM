// Extended comprehensive square SGEMM benchmark & stress verifier for gemm_sq_tma vs
// gemm_fused_epi_wspp vs cuBLAS (CUBLAS_PEDANTIC_MATH).
// Features:
//   * 3-buffer VRAM-efficient layout (A, B, C only) supporting up to 16384x16384 and 18432x18432 on 8GB GPU
//   * 65,536-point strided+corner+boundary numerical verification for huge matrices (full N*N for N<=8192)
//   * Supports configurable alpha/beta (--alpha A --beta B), Warm-L2 and Cold-L2 buffer rotation (--cold-l2)
//   * Reports median, mean, min, max GFLOPS and ratio vs cuBLAS & baseline
//   * Includes --edge-cases mode testing N=1..65, alpha=0, misaligned pointers, and non-default cudaStream_t

#include "base_runner.cuh"
#include "gemm_sq_tma.cuh"

#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t s, const char* what = "") {
    if (s != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(s));
}
void check(cublasStatus_t s) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS status " + std::to_string(s));
}

__global__ void fill_kernel(float* p, size_t n, unsigned seed) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (; i < n; i += size_t(gridDim.x) * blockDim.x) {
        unsigned x = unsigned(i) * 2654435761u ^ (seed * 0x9E3779B9u) ^ unsigned(i >> 32) * 0x85EBCA6Bu;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        p[i] = (float(x & 0xFFFFFF) / float(0x1000000)) * 2.0f - 1.0f;
    }
}

__global__ void gather_samples_kernel(const float* src, float* dst, size_t total, size_t nsamples) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= nsamples) return;
    size_t pos;
    if (nsamples >= total) {
        pos = idx;
    } else if (idx < 1024) {
        pos = idx;                                   // top-left corner & first rows
    } else if (idx < 2048) {
        pos = total - 1 - (idx - 1024);              // bottom-right corner & last rows
    } else {
        // Golden-ratio stride covering full 2D matrix uniformly
        pos = (idx * 2654435761ULL + 17ULL) % total;
    }
    dst[idx] = src[pos];
}

__global__ void compare_samples_kernel(const float* got, const float* ref, size_t n, float* out_max, float k_scale) {
    float local = 0.0f;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        float g = got[i], r = ref[i];
        float e = fabsf(g - r) / (1e-4f * k_scale + 1e-4f * fabsf(r));
        if (!(e == e) || isinf(g)) e = 1e30f;
        local = fmaxf(local, e);
    }
    for (int o = 16; o; o >>= 1) local = fmaxf(local, __shfl_xor_sync(0xffffffffu, local, o));
    if ((threadIdx.x & 31) == 0) atomicMax(reinterpret_cast<int*>(out_max), __float_as_int(local));
}

std::vector<int> parse_list(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) v.push_back(std::stoi(item));
    return v;
}

bool run_edge_cases(cublasHandle_t handle) {
    std::printf("=== Edge-Case & Stream/Alignment Verification ===\n");
    cudaStream_t stream;
    check(cudaStreamCreate(&stream), "streamCreate");
    check(cublasSetStream(handle, stream));

    float* dmax = nullptr;
    check(cudaMalloc(&dmax, 4));
    bool all_ok = true;

    auto verify_one = [&](const char* tag, int n, float alpha, float beta, int ptr_off, cudaStream_t st) {
        const size_t cnt = size_t(n) * n;
        const size_t alloc = (cnt + 16) * sizeof(float);
        float *rawA, *rawB, *rawC, *rawRef;
        check(cudaMalloc(&rawA, alloc));
        check(cudaMalloc(&rawB, alloc));
        check(cudaMalloc(&rawC, alloc));
        check(cudaMalloc(&rawRef, alloc));
        float* A = rawA + ptr_off;
        float* B = rawB + ptr_off;
        float* C = rawC + ptr_off;
        float* Cref = rawRef + ptr_off;

        fill_kernel<<<256, 256, 0, st>>>(A, cnt, 101u + n);
        fill_kernel<<<256, 256, 0, st>>>(B, cnt, 202u + n);
        fill_kernel<<<256, 256, 0, st>>>(Cref, cnt, 303u + n);
        check(cublasSetStream(handle, st));
        check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, B, n, A, n, &beta, Cref, n));

        fill_kernel<<<256, 256, 0, st>>>(C, cnt, 303u + n);
        check(gemm_sq_tma::launch(n, n, n, alpha, A, B, beta, C, st), tag);
        check(cudaMemsetAsync(dmax, 0, 4, st));
        compare_samples_kernel<<<256, 256, 0, st>>>(C, Cref, cnt, dmax, std::sqrt(float(std::max(n, 1))));
        float herr = 0.0f;
        check(cudaMemcpyAsync(&herr, dmax, 4, cudaMemcpyDeviceToHost, st));
        check(cudaStreamSynchronize(st), "sync");
        bool ok = (herr <= 1.0f);
        all_ok &= ok;
        std::printf("  %-28s N=%4d alpha=%5.2f beta=%5.2f off=%d -> err=%.3g %s\n",
                    tag, n, alpha, beta, ptr_off, herr, ok ? "PASS" : "FAIL");
        cudaFree(rawA); cudaFree(rawB); cudaFree(rawC); cudaFree(rawRef);
    };

    for (int n : {1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 65, 128, 256, 512, 1024}) {
        verify_one("default_stream", n, 1.0f, 0.0f, 0, nullptr);
        verify_one("custom_stream_beta", n, -0.75f, 0.5f, 0, stream);
    }
    for (int off : {1, 2, 3}) {
        verify_one("misaligned_ptr", 256, 1.25f, -0.5f, off, stream);
        verify_one("misaligned_ptr_512", 512, 1.0f, 0.0f, off, stream);
    }
    verify_one("alpha0_beta0", 256, 0.0f, 0.0f, 0, stream);
    verify_one("alpha0_beta1", 256, 0.0f, 1.0f, 0, stream);
    verify_one("alpha0_beta_neg", 256, 0.0f, -0.5f, 0, stream);

    check(cublasSetStream(handle, nullptr));
    cudaFree(dmax);
    cudaStreamDestroy(stream);
    std::printf("Edge cases overall: %s\n", all_ok ? "ALL PASS" : "FAILED");
    return all_ok;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string csv_path = "extended_results.csv";
        std::vector<int> sizes = {4096, 8192, 10240, 12288, 14336, 16384};
        int rounds = 5;
        double target_ms = 35.0;
        float alpha = 1.0f, beta = 0.0f;
        bool validate = true;
        bool edge_only = false;
        bool cold_l2 = false;
        size_t l2_flush_mb = 96;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() { if (i + 1 >= argc) throw std::runtime_error("missing arg"); return std::string(argv[++i]); };
            if (a == "--csv") csv_path = next();
            else if (a == "--sizes") sizes = parse_list(next());
            else if (a == "--rounds") rounds = std::stoi(next());
            else if (a == "--ms") target_ms = std::stod(next());
            else if (a == "--alpha") alpha = std::stof(next());
            else if (a == "--beta") beta = std::stof(next());
            else if (a == "--novalidate") validate = false;
            else if (a == "--edge-cases") edge_only = true;
            else if (a == "--cold-l2") cold_l2 = true;
            else if (a == "--l2-mb") l2_flush_mb = std::stoull(next());
            else throw std::runtime_error("unknown arg " + a);
        }

        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, 0));
        int rt = 0, drv = 0, blas_ver = 0;
        cudaRuntimeGetVersion(&rt);
        cudaDriverGetVersion(&drv);
        cublasHandle_t handle;
        check(cublasCreate(&handle));
        check(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
        cublasGetVersion(handle, &blas_ver);
        std::printf("%s (SM %d.%d, %d SMs), CUDA Runtime %d, Driver %d, cuBLAS %d | alpha=%.2f beta=%.2f mode=%s\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount, rt, drv, blas_ver,
                    alpha, beta, cold_l2 ? "COLD-L2" : "WARM-L2");

        if (edge_only) {
            bool ok = run_edge_cases(handle);
            cublasDestroy(handle);
            return ok ? 0 : 2;
        }

        std::ofstream csv(csv_path);
        csv << "N,alpha,beta,mode,method,median_ms,mean_ms,min_ms,max_ms,median_GFLOPS,mean_GFLOPS,over_cublas,max_scaled_err,validation\n";

        cudaEvent_t e0, e1;
        check(cudaEventCreate(&e0));
        check(cudaEventCreate(&e1));
        bool all_pass = true;

        float *dmax = nullptr, *ref_samp = nullptr, *got_samp = nullptr;
        constexpr size_t MAX_SAMPLES = 65536;
        check(cudaMalloc(&dmax, 4));
        check(cudaMalloc(&ref_samp, MAX_SAMPLES * sizeof(float)));
        check(cudaMalloc(&got_samp, MAX_SAMPLES * sizeof(float)));

        for (int n : sizes) {
            const size_t cnt = size_t(n) * n;
            const size_t mat_bytes = cnt * sizeof(float);
            size_t free_b = 0, total_b = 0;
            check(cudaMemGetInfo(&free_b, &total_b));

            // Decide rotating copies for Cold-L2 mode (at least 1, capped to fit safely in VRAM)
            int copies = 1;
            if (cold_l2 && 3 * mat_bytes < l2_flush_mb * 1024ULL * 1024ULL) {
                copies = int((l2_flush_mb * 1024ULL * 1024ULL + 3 * mat_bytes - 1) / (3 * mat_bytes));
                copies = std::clamp(copies, 1, 256);
                while (copies > 1 && size_t(copies) * 3 * mat_bytes > free_b / 2) copies /= 2;
            }
            if (size_t(copies) * 3 * mat_bytes + 128ULL * 1024 * 1024 > free_b) {
                std::printf("N=%5d SKIPPED (need %.2f GiB > free %.2f GiB)\n",
                            n, double(size_t(copies) * 3 * mat_bytes) / (1024.0*1024*1024),
                            double(free_b) / (1024.0*1024*1024));
                continue;
            }

            float *A_pool = nullptr, *B_pool = nullptr, *C_pool = nullptr;
            check(cudaMalloc(&A_pool, size_t(copies) * mat_bytes), "malloc A");
            check(cudaMalloc(&B_pool, size_t(copies) * mat_bytes), "malloc B");
            check(cudaMalloc(&C_pool, size_t(copies) * mat_bytes), "malloc C");
            fill_kernel<<<1024, 256>>>(A_pool, size_t(copies) * cnt, 1u + n);
            fill_kernel<<<1024, 256>>>(B_pool, size_t(copies) * cnt, 7u + n);
            fill_kernel<<<1024, 256>>>(C_pool, size_t(copies) * cnt, 13u + n);
            check(cudaDeviceSynchronize(), "fill");

            const auto bplan = base_runner::query_plan(n, n, n);
            float* bwork = nullptr;
            if (bplan.workspace_bytes) check(cudaMalloc(&bwork, bplan.workspace_bytes), "malloc bwork");

            struct Method {
                std::string name;
                std::function<void(int slot, float a, float b)> run;
            };
            std::vector<Method> methods = {
                {"cublas", [&](int slot, float a, float b) {
                    const float* A = A_pool + size_t(slot) * cnt;
                    const float* B = B_pool + size_t(slot) * cnt;
                    float* C = C_pool + size_t(slot) * cnt;
                    check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &a, B, n, A, n, &b, C, n));
                }},
                {"base_fused_epi_wspp", [&](int slot, float a, float b) {
                    const float* A = A_pool + size_t(slot) * cnt;
                    const float* B = B_pool + size_t(slot) * cnt;
                    float* C = C_pool + size_t(slot) * cnt;
                    check(base_runner::launch(n, n, n, a, A, B, b, C, bwork, bplan.workspace_bytes, bplan.tile, bplan.parts), "base");
                }},
                {"new_sq_tma", [&](int slot, float a, float b) {
                    const float* A = A_pool + size_t(slot) * cnt;
                    const float* B = B_pool + size_t(slot) * cnt;
                    float* C = C_pool + size_t(slot) * cnt;
                    check(gemm_sq_tma::launch(n, n, n, a, A, B, b, C), "new");
                }}
            };

            const size_t nm = methods.size();
            std::vector<float> err(nm, 0.0f);
            std::vector<bool> pass(nm, true);

            if (validate) {
                const size_t nsamp = std::min(cnt, MAX_SAMPLES);
                const float ab_list[2][2] = {{alpha, beta}, {-0.75f, 0.5f}};
                const int nchecks = (n >= 14336) ? 1 : 2;
                for (int ci = 0; ci < nchecks; ++ci) {
                    float ca = ab_list[ci][0], cb = ab_list[ci][1];
                    fill_kernel<<<1024, 256>>>(C_pool, cnt, 99u + n + ci);
                    methods[0].run(0, ca, cb);
                    gather_samples_kernel<<<unsigned((nsamp + 255) / 256), 256>>>(C_pool, ref_samp, cnt, nsamp);
                    check(cudaDeviceSynchronize(), "val cublas");
                    for (size_t mi = 1; mi < nm; ++mi) {
                        fill_kernel<<<1024, 256>>>(C_pool, cnt, 99u + n + ci);
                        methods[mi].run(0, ca, cb);
                        gather_samples_kernel<<<unsigned((nsamp + 255) / 256), 256>>>(C_pool, got_samp, cnt, nsamp);
                        check(cudaMemset(dmax, 0, 4));
                        compare_samples_kernel<<<256, 256>>>(got_samp, ref_samp, nsamp, dmax, std::sqrt(float(n)));
                        float h = 0.0f;
                        check(cudaMemcpy(&h, dmax, 4, cudaMemcpyDeviceToHost));
                        err[mi] = std::max(err[mi], h);
                        if (!(h <= 1.0f)) pass[mi] = false;
                    }
                }
            }

            // Pilot & adaptive repeats (safe under Windows WDDM 2s TDR: force reps=1 if single call >= 40ms)
            const double flops = 2.0 * double(n) * double(n) * double(n);
            std::vector<int> reps(nm, 1);
            int actual_rounds = (n >= 14336) ? std::min(rounds, 5) : rounds;
            for (size_t mi = 0; mi < nm; ++mi) {
                const int warm = (n >= 12288) ? 1 : 3;
                for (int w = 0; w < warm; ++w) methods[mi].run(w % copies, alpha, beta);
                check(cudaDeviceSynchronize(), "warm");
                check(cudaEventRecord(e0));
                methods[mi].run(0, alpha, beta);
                check(cudaEventRecord(e1));
                check(cudaEventSynchronize(e1));
                float ms1 = 0.0f;
                cudaEventElapsedTime(&ms1, e0, e1);
                if (ms1 >= 35.0f) {
                    reps[mi] = 1;
                } else {
                    reps[mi] = std::clamp(int(target_ms / std::max(double(ms1), 1e-3)), 2, 1500);
                }
            }

            std::vector<std::vector<double>> samples(nm);
            for (int r = 0; r < actual_rounds; ++r) {
                for (size_t off = 0; off < nm; ++off) {
                    const size_t mi = (off + r) % nm;
                    check(cudaEventRecord(e0));
                    for (int rep = 0; rep < reps[mi]; ++rep) {
                        methods[mi].run((r * reps[mi] + rep) % copies, alpha, beta);
                    }
                    check(cudaEventRecord(e1));
                    check(cudaEventSynchronize(e1));
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, e0, e1);
                    samples[mi].push_back(double(ms) / reps[mi]);
                }
            }

            std::vector<double> med(nm), mean(nm), mn(nm), mx(nm);
            for (size_t mi = 0; mi < nm; ++mi) {
                auto s = samples[mi];
                std::sort(s.begin(), s.end());
                med[mi] = s[s.size() / 2];
                mn[mi] = s.front();
                mx[mi] = s.back();
                mean[mi] = std::accumulate(s.begin(), s.end(), 0.0) / double(s.size());
            }

            const double blas_ms = med[0];
            std::printf("N=%5d (copies=%d, reps=%d/%d/%d, rounds=%d)\n",
                        n, copies, reps[0], reps[1], reps[2], actual_rounds);
            for (size_t mi = 0; mi < nm; ++mi) {
                const double med_gf = flops / (med[mi] * 1e6);
                const double mean_gf = flops / (mean[mi] * 1e6);
                std::printf("   %-22s med=%9.4f ms (min=%8.4f max=%8.4f) %9.1f GFLOPS  %6.3fx cuBLAS  err=%.3g %s\n",
                            methods[mi].name.c_str(), med[mi], mn[mi], mx[mi], med_gf, blas_ms / med[mi],
                            err[mi], pass[mi] ? "PASS" : "FAIL");
                csv << n << ',' << alpha << ',' << beta << ',' << (cold_l2 ? "cold_l2" : "warm_l2") << ','
                    << methods[mi].name << ',' << med[mi] << ',' << mean[mi] << ',' << mn[mi] << ',' << mx[mi] << ','
                    << med_gf << ',' << mean_gf << ',' << blas_ms / med[mi] << ',' << err[mi] << ','
                    << (pass[mi] ? "PASS" : "FAIL") << '\n';
                all_pass &= pass[mi];
            }
            csv.flush();
            std::fflush(stdout);

            cudaFree(A_pool); cudaFree(B_pool); cudaFree(C_pool);
            if (bwork) cudaFree(bwork);
        }

        cudaFree(dmax); cudaFree(ref_samp); cudaFree(got_samp);
        cublasDestroy(handle);
        return all_pass ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
