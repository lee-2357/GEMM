// Square SGEMM benchmark: baseline gemm_fused_epi_wspp vs new gemm_sq_tma vs cuBLAS.
// Row-major C[M,N] = alpha * A[M,K] * B[K,N] + beta * C.
// Usage: bench_square.exe [--csv out.csv] [--sizes 512,1024,...] [--variants all|auto] [--rounds R]
//                          [--ms target_ms_per_batch] [--only cublas|base|new] [--novalidate]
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

// max |got-ref| / (atol + rtol*|ref|) and |ref| scale
__global__ void compare_kernel(const float* got, const float* ref, size_t n, float* out_max, float k_scale) {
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

struct Method {
    std::string name;
    std::function<void(float alpha, float beta)> run;
};

std::vector<int> parse_list(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) v.push_back(std::stoi(item));
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string csv_path = "square_results.csv";
        std::vector<int> sizes = {256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192};
        std::string variants = "auto";
        std::string only;
        int rounds = 7;
        double target_ms = 30.0;
        bool validate = true;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() { if (i + 1 >= argc) throw std::runtime_error("missing arg"); return std::string(argv[++i]); };
            if (a == "--csv") csv_path = next();
            else if (a == "--sizes") sizes = parse_list(next());
            else if (a == "--variants") variants = next();
            else if (a == "--rounds") rounds = std::stoi(next());
            else if (a == "--ms") target_ms = std::stod(next());
            else if (a == "--only") only = next();
            else if (a == "--novalidate") validate = false;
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
        std::printf("%s (SM %d.%d, %d SMs), CUDA Runtime %d, Driver %d, cuBLAS %d\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount, rt, drv, blas_ver);

        std::ofstream csv(csv_path);
        csv << "N,method,ms,GFLOPS,over_cublas,max_scaled_err,validation\n";

        cudaEvent_t e0, e1;
        check(cudaEventCreate(&e0));
        check(cudaEventCreate(&e1));
        bool all_pass = true;

        for (int n : sizes) {
            const int M = n, N = n, K = n;
            const size_t cnt_a = size_t(M) * K, cnt_b = size_t(K) * N, cnt_c = size_t(M) * N;
            float *A, *B, *C, *Cref, *Cinit, *dmax;
            check(cudaMalloc(&A, cnt_a * 4), "malloc");
            check(cudaMalloc(&B, cnt_b * 4), "malloc");
            check(cudaMalloc(&C, cnt_c * 4), "malloc");
            check(cudaMalloc(&Cref, cnt_c * 4), "malloc");
            check(cudaMalloc(&Cinit, cnt_c * 4), "malloc");
            check(cudaMalloc(&dmax, 4), "malloc");
            fill_kernel<<<1024, 256>>>(A, cnt_a, 1u + n);
            fill_kernel<<<1024, 256>>>(B, cnt_b, 7u + n);
            fill_kernel<<<1024, 256>>>(Cinit, cnt_c, 13u + n);
            check(cudaDeviceSynchronize(), "fill");

            // baseline workspace
            const auto bplan = base_runner::query_plan(M, N, K);
            const size_t bws = bplan.workspace_bytes;
            float* bwork = nullptr;
            if (bws) check(cudaMalloc(&bwork, bws), "malloc ws");

            std::vector<Method> methods;
            methods.push_back({"cublas", [&](float alpha, float beta) {
                check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N));
            }});
            methods.push_back({"base_fused_epi_wspp", [&](float alpha, float beta) {
                check(base_runner::launch(M, N, K, alpha, A, B, beta, C, bwork, bws, bplan.tile, bplan.parts), "base");
            }});
            methods.push_back({"new_sq_tma", [&](float alpha, float beta) {
                check(gemm_sq_tma::launch(M, N, K, alpha, A, B, beta, C), "new");
            }});
            if (variants == "all") {
                for (int v = 0; v < gemm_sq_tma::num_variants(); ++v) {
                    if (!gemm_sq_tma::variant_supported(v, M, N, K)) continue;
                    methods.push_back({std::string("v") + std::to_string(v) + "_" + gemm_sq_tma::variant_name(v),
                        [&, v](float alpha, float beta) {
                            check(gemm_sq_tma::launch_variant(v, M, N, K, alpha, A, B, beta, C), "variant");
                        }});
                }
            }
            if (!only.empty()) {
                std::vector<Method> keep;
                for (auto& m : methods)
                    if (m.name == "cublas" || m.name.find(only) != std::string::npos) keep.push_back(m);
                methods = keep;
            }

            const size_t nm = methods.size();
            std::vector<float> err(nm, 0.0f);
            std::vector<bool> pass(nm, true);
            if (validate) {
                const float ab[3][2] = {{1.0f, 0.0f}, {-0.75f, 0.5f}, {0.0f, 1.0f}};
                for (auto& coef : ab) {
                    check(cudaMemcpy(C, Cinit, cnt_c * 4, cudaMemcpyDeviceToDevice));
                    methods[0].run(coef[0], coef[1]);
                    check(cudaMemcpy(Cref, C, cnt_c * 4, cudaMemcpyDeviceToDevice));
                    for (size_t mi = 1; mi < nm; ++mi) {
                        check(cudaMemcpy(C, Cinit, cnt_c * 4, cudaMemcpyDeviceToDevice));
                        methods[mi].run(coef[0], coef[1]);
                        check(cudaMemset(dmax, 0, 4));
                        compare_kernel<<<512, 256>>>(C, Cref, cnt_c, dmax, std::sqrt(float(K)));
                        float h = 0;
                        check(cudaMemcpy(&h, dmax, 4, cudaMemcpyDeviceToHost));
                        err[mi] = std::max(err[mi], h);
                        if (!(h <= 1.0f)) pass[mi] = false;
                    }
                }
            }

            // timing: pilot -> repeats, then interleaved rounds, median
            const double flops = 2.0 * M * N * K;
            std::vector<int> reps(nm);
            for (size_t mi = 0; mi < nm; ++mi) {
                for (int w = 0; w < 3; ++w) methods[mi].run(1.0f, 0.0f);
                check(cudaEventRecord(e0));
                for (int w = 0; w < 3; ++w) methods[mi].run(1.0f, 0.0f);
                check(cudaEventRecord(e1));
                check(cudaEventSynchronize(e1));
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                reps[mi] = std::clamp(int(target_ms / std::max(ms / 3.0, 1e-3)), 2, 2000);
            }
            std::vector<std::vector<double>> samples(nm);
            for (int r = 0; r < rounds; ++r) {
                for (size_t off = 0; off < nm; ++off) {
                    const size_t mi = (off + r) % nm;
                    check(cudaEventRecord(e0));
                    for (int i = 0; i < reps[mi]; ++i) methods[mi].run(1.0f, 0.0f);
                    check(cudaEventRecord(e1));
                    check(cudaEventSynchronize(e1));
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    samples[mi].push_back(double(ms) / reps[mi]);
                }
            }
            std::vector<double> med(nm);
            for (size_t mi = 0; mi < nm; ++mi) {
                auto s = samples[mi];
                std::sort(s.begin(), s.end());
                med[mi] = s[s.size() / 2];
            }
            const double blas_ms = med[0];
            std::printf("N=%5d (base plan tile %d parts %d)\n", n, bplan.tile, bplan.parts);
            for (size_t mi = 0; mi < nm; ++mi) {
                const double gf = flops / (med[mi] * 1e6);
                std::printf("   %-34s %9.4f ms %9.1f GFLOPS  %6.3fx cuBLAS  err=%.3g %s\n",
                            methods[mi].name.c_str(), med[mi], gf, blas_ms / med[mi], err[mi],
                            pass[mi] ? "PASS" : "FAIL");
                csv << n << ',' << methods[mi].name << ',' << med[mi] << ',' << gf << ','
                    << blas_ms / med[mi] << ',' << err[mi] << ',' << (pass[mi] ? "PASS" : "FAIL") << '\n';
                all_pass &= pass[mi];
            }
            csv.flush();
            std::fflush(stdout);
            cudaFree(A); cudaFree(B); cudaFree(C); cudaFree(Cref); cudaFree(Cinit); cudaFree(dmax);
            if (bwork) cudaFree(bwork);
        }
        cublasDestroy(handle);
        return all_pass ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
