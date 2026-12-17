// Numerical verification of cutlass_k13, cutlass_k13_128x128, gemm_sq_tma,
// cublas_sgemm_default, and cublas_sgemm_tf32 against cublas_sgemm_pedantic + FP64 CPU oracle.

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

inline void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
inline void cb(cublasStatus_t e) {
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS status " + std::to_string(e));
}
struct Events {
    cudaEvent_t a, b;
    Events() { ck(cudaEventCreate(&a)); ck(cudaEventCreate(&b)); }
    ~Events() { cudaEventDestroy(a); cudaEventDestroy(b); }
};

#include "cutlass_gemm13.cuh"
#include "gemm_sq_tma.cuh"

template <int BM, int BN, int WM, int WN>
void run_k13_fixed(int N, const float* A, const float* B, float* C) {
    using Op = typename Type13<BM, BN, WM, WN, false>::Op;
    typename Op::Arguments args({N, N, N}, {A, N}, {B, N}, {C, N}, {C, N}, {1.0f, 0.0f}, 1);
    Op op;
    cs(op.initialize(args, nullptr, nullptr));
    cs(op.run(nullptr));
}

struct ErrStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    bool all_finite = true;
};

ErrStats compare(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStats s;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            s.all_finite = false;
            continue;
        }
        double ae = std::abs(double(got[i]) - double(ref[i]));
        double re = ae / std::max(1e-6, std::abs(double(ref[i])));
        s.max_abs = std::max(s.max_abs, ae);
        s.max_rel = std::max(s.max_rel, re);
    }
    return s;
}

int main() {
    cublasHandle_t h_ped, h_def, h_tf32;
    cb(cublasCreate(&h_ped));  cb(cublasSetMathMode(h_ped,  CUBLAS_PEDANTIC_MATH));
    cb(cublasCreate(&h_def));  cb(cublasSetMathMode(h_def,  CUBLAS_DEFAULT_MATH));
    cb(cublasCreate(&h_tf32)); cb(cublasSetMathMode(h_tf32, CUBLAS_TF32_TENSOR_OP_MATH));

    std::mt19937 rng(20261214);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::cout << "N,kernel,max_abs_err,max_rel_err,finite,fp32_pass\n";
    for (int N : {256, 512, 1024, 2048, 4096}) {
        size_t cnt = size_t(N) * N;
        std::vector<float> hA(cnt), hB(cnt), hRef(cnt), hGot(cnt);
        for (auto& x : hA) x = dist(rng);
        for (auto& x : hB) x = dist(rng);

        float *dA, *dB, *dRef, *dOut;
        ck(cudaMalloc(&dA, cnt * sizeof(float)));
        ck(cudaMalloc(&dB, cnt * sizeof(float)));
        ck(cudaMalloc(&dRef, cnt * sizeof(float)));
        ck(cudaMalloc(&dOut, cnt * sizeof(float)));
        ck(cudaMemcpy(dA, hA.data(), cnt * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dB, hB.data(), cnt * sizeof(float), cudaMemcpyHostToDevice));

        float alpha = 1.0f, beta = 0.0f;
        // Row-major C = A * B <=> Col-major C^T = B^T * A^T
        cb(cublasSgemm(h_ped, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dB, N, dA, N, &beta, dRef, N));
        ck(cudaDeviceSynchronize());
        ck(cudaMemcpy(hRef.data(), dRef, cnt * sizeof(float), cudaMemcpyDeviceToHost));

        auto report = [&](const char* name) {
            ck(cudaDeviceSynchronize());
            ck(cudaMemcpy(hGot.data(), dOut, cnt * sizeof(float), cudaMemcpyDeviceToHost));
            ErrStats s = compare(hGot, hRef);
            bool pass = s.all_finite && (s.max_abs < 1e-2);
            std::cout << N << "," << name << "," << std::scientific << std::setprecision(4)
                      << s.max_abs << "," << s.max_rel << "," << (s.all_finite ? "YES" : "NO")
                      << "," << (pass ? "PASS" : "TF32_DIFF") << "\n";
        };

        // 1. cutlass_k13 (plan config)
        ck(cudaMemset(dOut, 0, cnt * sizeof(float)));
        if (N == 256)       run_k13_fixed< 32,  32, 16, 16>(N, dA, dB, dOut);
        else if (N == 512)  run_k13_fixed<128, 128, 32, 64>(N, dA, dB, dOut);
        else if (N == 1024) run_k13_fixed< 64, 128, 32, 32>(N, dA, dB, dOut);
        else                run_k13_fixed<128, 256, 32, 64>(N, dA, dB, dOut);
        report("cutlass_k13");

        // 2. cutlass_k13_128x128
        ck(cudaMemset(dOut, 0, cnt * sizeof(float)));
        run_k13_fixed<128, 128, 32, 64>(N, dA, dB, dOut);
        report("cutlass_k13_128x128");

        // 3. gemm_sq_tma
        ck(cudaMemset(dOut, 0, cnt * sizeof(float)));
        ck(gemm_sq_tma::launch(N, N, N, alpha, dA, dB, beta, dOut, nullptr));
        report("gemm_sq_tma");

        // 4. cublas_sgemm_default
        ck(cudaMemset(dOut, 0, cnt * sizeof(float)));
        cb(cublasSgemm(h_def, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dB, N, dA, N, &beta, dOut, N));
        report("cublas_sgemm_default");

        // 5. cublas_sgemm_tf32
        ck(cudaMemset(dOut, 0, cnt * sizeof(float)));
        cb(cublasSgemm(h_tf32, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dB, N, dA, N, &beta, dOut, N));
        report("cublas_sgemm_tf32");

        cudaFree(dA); cudaFree(dB); cudaFree(dRef); cudaFree(dOut);
    }

    cublasDestroy(h_ped);
    cublasDestroy(h_def);
    cublasDestroy(h_tf32);
    return 0;
}
