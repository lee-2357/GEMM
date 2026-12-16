// Single-factor ablation benchmark & Nsight Compute target for gemm_fused_epi_wspp.cuh:
//   0. baseline      : gemm_fused_epi_wspp.cuh (unmodified)
//   1. no_interleave : gemm_fused_epi_wspp_no_interleave.cuh (remove RowMajorInterleaved<2> only)
//   2. no_lane_map   : gemm_fused_epi_wspp_no_lane_map.cuh   (remove full Lane Mapping: interleave=1 + subtile=1)
//   3. no_a_pad      : gemm_fused_epi_wspp_no_a_pad.cuh      (remove A-matrix SMEM padding: stride_a = BM)
//   4. no_vec        : gemm_fused_epi_wspp_no_vec.cuh        (remove Vectorized Load/Store: scalar LDG/STG/LDS/STS/4B cp.async)

#include "gemm_fused_epi_wspp.cuh"
#include "gemm_fused_epi_wspp_no_interleave.cuh"
#include "gemm_fused_epi_wspp_no_lane_map.cuh"
#include "gemm_fused_epi_wspp_no_a_pad.cuh"
#include "gemm_fused_epi_wspp_no_vec.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
static void cb(cublasStatus_t e) {
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS error " + std::to_string(e));
}

struct Case {
    int m, n, k;
    const char* tag;
};

static cudaError_t run_variant(int vid, int m, int n, int k, const float* dA, const float* dB,
                               float* dC, float* dWs, size_t ws_bytes) {
    const float alpha = 1.0f, beta = 0.0f;
    switch (vid) {
        case 0: {
            auto plan = gemm14_fused_epi_wspp::select_plan(m, n, k);
            return gemm14_fused_epi_wspp::launch(m, n, k, alpha, dA, dB, beta, dC, dWs, ws_bytes, plan, nullptr);
        }
        case 1: {
            auto plan = gemm14_ablation_no_interleave::select_plan(m, n, k);
            return gemm14_ablation_no_interleave::launch(m, n, k, alpha, dA, dB, beta, dC, dWs, ws_bytes, plan, nullptr);
        }
        case 2: {
            auto plan = gemm14_ablation_no_lane_map::select_plan(m, n, k);
            return gemm14_ablation_no_lane_map::launch(m, n, k, alpha, dA, dB, beta, dC, dWs, ws_bytes, plan, nullptr);
        }
        case 3: {
            auto plan = gemm14_ablation_no_a_pad::select_plan(m, n, k);
            return gemm14_ablation_no_a_pad::launch(m, n, k, alpha, dA, dB, beta, dC, dWs, ws_bytes, plan, nullptr);
        }
        case 4: {
            auto plan = gemm14_ablation_no_vec::select_plan(m, n, k);
            return gemm14_ablation_no_vec::launch(m, n, k, alpha, dA, dB, beta, dC, dWs, ws_bytes, plan, nullptr);
        }
        default: return cudaErrorInvalidValue;
    }
}

static const char* kVariantNames[5] = {
    "baseline", "no_interleave", "no_lane_map", "no_a_pad", "no_vec"
};

static double bench_kernel(int vid, int m, int n, int k, const float* dA, const float* dB,
                           float* dC, float* dWs, size_t ws_bytes, int warmup, int iters, int rounds) {
    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0));
    ck(cudaEventCreate(&ev1));
    for (int i = 0; i < warmup; ++i) ck(run_variant(vid, m, n, k, dA, dB, dC, dWs, ws_bytes));
    ck(cudaDeviceSynchronize());

    std::vector<double> samples;
    for (int r = 0; r < rounds; ++r) {
        ck(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) ck(run_variant(vid, m, n, k, dA, dB, dC, dWs, ws_bytes));
        ck(cudaEventRecord(ev1));
        ck(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, ev0, ev1));
        samples.push_back(double(ms) / iters);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

int main(int argc, char** argv) {
    // Optional single-launch mode for Nsight Compute (ncu)
    int single_vid = -1, sm = 4096, sn = 4096, sk = 4096;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--single") == 0 && i + 1 < argc) {
            const char* name = argv[++i];
            for (int v = 0; v < 5; ++v)
                if (std::strcmp(name, kVariantNames[v]) == 0) single_vid = v;
        } else if (std::strcmp(argv[i], "--m") == 0 && i + 1 < argc) sm = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--n") == 0 && i + 1 < argc) sn = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--k") == 0 && i + 1 < argc) sk = std::atoi(argv[++i]);
    }

    if (single_vid >= 0) {
        size_t na = size_t(sm) * sk, nb = size_t(sk) * sn, nc = size_t(sm) * sn;
        auto plan = gemm14_fused_epi_wspp::select_plan(sm, sn, sk);
        size_t ws_bytes = gemm14_fused_epi_wspp::workspace_bytes(sm, sn, sk, plan);
        float *dA, *dB, *dC, *dWs = nullptr;
        ck(cudaMalloc(&dA, na * sizeof(float)));
        ck(cudaMalloc(&dB, nb * sizeof(float)));
        ck(cudaMalloc(&dC, nc * sizeof(float)));
        if (ws_bytes > 0) ck(cudaMalloc(&dWs, ws_bytes));
        ck(cudaMemset(dA, 0, na * sizeof(float)));
        ck(cudaMemset(dB, 0, nb * sizeof(float)));
        ck(cudaMemset(dC, 0, nc * sizeof(float)));
        ck(run_variant(single_vid, sm, sn, sk, dA, dB, dC, dWs, ws_bytes));
        ck(cudaDeviceSynchronize());
        if (dWs) cudaFree(dWs);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
        return 0;
    }

    cublasHandle_t cublas_h;
    cb(cublasCreate(&cublas_h));
    cb(cublasSetMathMode(cublas_h, CUBLAS_PEDANTIC_MATH));

    std::vector<Case> cases = {
        { 512,  512,  512, "sq_512_tile0"},
        {1024, 1024, 1024, "sq_1024_tile0"},
        {2048, 2048, 2048, "sq_2048_tile7"},
        {4096, 4096, 4096, "sq_4096_tile7"},
        {8192, 8192, 8192, "sq_8192_tile7"},
        {1024,  700,  512, "rect_shortk_tile0"},
        {4096,   64, 4096, "rect_tall_tile1"},
        {2048, 7000, 2048, "rect_deepbench_tile7"},
    };

    std::mt19937 rng(20261215);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::ofstream csv("ablation_results.csv");
    csv << "tag,M,N,K,tile,parts,variant,ms,GFLOPS,vs_baseline_pct,max_abs_err,pass\n";

    std::cout << std::left << std::setw(22) << "Shape"
              << std::right << std::setw(12) << "baseline"
              << std::setw(14) << "no_interleave"
              << std::setw(13) << "no_lane_map"
              << std::setw(12) << "no_a_pad"
              << std::setw(12) << "no_vec" << "\n";
    std::cout << std::string(85, '-') << "\n";

    for (const auto& tc : cases) {
        const int M = tc.m, N = tc.n, K = tc.k;
        auto plan = gemm14_fused_epi_wspp::select_plan(M, N, K);
        size_t ws_bytes = gemm14_fused_epi_wspp::workspace_bytes(M, N, K, plan);
        size_t na = size_t(M) * K, nb = size_t(K) * N, nc = size_t(M) * N;

        std::vector<float> hA(na), hB(nb), hRef(nc), hGot(nc);
        for (auto& x : hA) x = dist(rng);
        for (auto& x : hB) x = dist(rng);

        float *dA, *dB, *dC, *dRef, *dWs = nullptr;
        ck(cudaMalloc(&dA, na * sizeof(float)));
        ck(cudaMalloc(&dB, nb * sizeof(float)));
        ck(cudaMalloc(&dC, nc * sizeof(float)));
        ck(cudaMalloc(&dRef, nc * sizeof(float)));
        if (ws_bytes > 0) ck(cudaMalloc(&dWs, ws_bytes));
        ck(cudaMemcpy(dA, hA.data(), na * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dB, hB.data(), nb * sizeof(float), cudaMemcpyHostToDevice));

        float alpha = 1.0f, beta = 0.0f;
        cb(cublasSgemm(cublas_h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, dB, N, dA, K, &beta, dRef, N));
        ck(cudaDeviceSynchronize());
        ck(cudaMemcpy(hRef.data(), dRef, nc * sizeof(float), cudaMemcpyDeviceToHost));

        // Verify all 5 variants numerically first
        double max_errs[5] = {};
        bool passes[5] = {};
        for (int v = 0; v < 5; ++v) {
            ck(cudaMemset(dC, 0, nc * sizeof(float)));
            ck(run_variant(v, M, N, K, dA, dB, dC, dWs, ws_bytes));
            ck(cudaDeviceSynchronize());
            ck(cudaMemcpy(hGot.data(), dC, nc * sizeof(float), cudaMemcpyDeviceToHost));
            double me = 0.0;
            bool ok = true;
            for (size_t i = 0; i < nc; ++i) {
                double e = std::abs(double(hGot[i]) - double(hRef[i]));
                if (!std::isfinite(hGot[i]) || e > 0.005 + 0.0005 * std::abs(double(hRef[i]))) ok = false;
                if (e > me) me = e;
            }
            max_errs[v] = me;
            passes[v] = ok;
        }

        // Choose warmup/iters based on FLOPs
        double flops = 2.0 * double(M) * double(N) * double(K);
        int warmup = flops > 1e11 ? 3 : 8;
        int iters  = flops > 5e11 ? 4 : (flops > 5e10 ? 10 : 30);
        int rounds = 5;

        double ms[5] = {}, gflops[5] = {};
        for (int v = 0; v < 5; ++v) {
            ms[v] = bench_kernel(v, M, N, K, dA, dB, dC, dWs, ws_bytes, warmup, iters, rounds);
            gflops[v] = (flops / 1e6) / ms[v];
        }

        for (int v = 0; v < 5; ++v) {
            double pct = (gflops[v] / gflops[0] - 1.0) * 100.0;
            csv << tc.tag << "," << M << "," << N << "," << K << "," << plan.tile << "," << plan.parts
                << "," << kVariantNames[v] << "," << std::fixed << std::setprecision(4) << ms[v]
                << "," << std::setprecision(2) << gflops[v] << "," << std::setprecision(2) << pct
                << "," << std::scientific << std::setprecision(3) << max_errs[v]
                << "," << (passes[v] ? "PASS" : "FAIL") << "\n";
        }
        csv.flush();

        std::cout << std::left << std::setw(22) << tc.tag << std::right << std::fixed << std::setprecision(1)
                  << std::setw(12) << gflops[0]
                  << std::setw(14) << gflops[1]
                  << std::setw(13) << gflops[2]
                  << std::setw(12) << gflops[3]
                  << std::setw(12) << gflops[4]
                  << "  (" << (passes[0] && passes[1] && passes[2] && passes[3] && passes[4] ? "ALL PASS" : "CHECK FAIL") << ")\n";

        if (dWs) cudaFree(dWs);
        cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dRef);
    }

    cublasDestroy(cublas_h);
    return 0;
}
