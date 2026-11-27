#pragma once

#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/device/gemm_splitk_parallel.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>


inline void cs(cutlass::Status status) {
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error(
            std::string("CUTLASS: ") + cutlassGetStatusString(status));
    }
}

using Row13 = cutlass::layout::RowMajor;
using Epi13 =
    cutlass::epilogue::thread::LinearCombination<float, 1, float, float>;

template<
    int BM,
    int BN,
    int WM,
    int WN,
    bool Split>
struct Type13;

template<int BM, int BN, int WM, int WN>
struct Type13<BM, BN, WM, WN, false> {
    using Op = cutlass::gemm::device::Gemm<
        float, Row13,
        float, Row13,
        float, Row13,
        float,
        cutlass::arch::OpClassSimt,
        cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<BM, BN, 8>,
        cutlass::gemm::GemmShape<WM, WN, 8>,
        cutlass::gemm::GemmShape<1, 1, 1>,
        Epi13,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        2,
        1,
        1>;
};

template<int BM, int BN, int WM, int WN>
struct Type13<BM, BN, WM, WN, true> {
    using Op = cutlass::gemm::device::GemmSplitKParallel<
        float, Row13,
        float, Row13,
        float, Row13,
        float,
        cutlass::arch::OpClassSimt,
        cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<BM, BN, 8>,
        cutlass::gemm::GemmShape<WM, WN, 8>,
        cutlass::gemm::GemmShape<1, 1, 1>,
        Epi13>;
};


struct Base13 {
    virtual ~Base13() {}
    virtual void run(float alpha, float beta) = 0;
};

template<int BM, int BN, int WM, int WN, bool Split>
struct Runner13 : Base13 {
    using Op = typename Type13<BM, BN, WM, WN, Split>::Op;

    Op op;
    typename Op::Arguments args;
    void* workspace = nullptr;
    float last_alpha = 1.0f;
    float last_beta = 0.0f;

    Runner13(
        int M,
        int N,
        int K,
        const float* A,
        const float* B,
        float* C,
        int parts)
        : args(
              {M, N, K},
              {A, std::max(1, K)},
              {B, std::max(1, N)},
              {C, std::max(1, N)},
              {C, std::max(1, N)},
              {1.0f, 0.0f},
              parts) {
        cs(op.can_implement(args));

        size_t bytes = op.get_workspace_size(args);
        if (bytes) {
            ck(cudaMalloc(&workspace, bytes));
        }

        cs(op.initialize(args, workspace));
    }

    ~Runner13() {
        cudaFree(workspace);
    }

    void run(float alpha, float beta) override {
        if (alpha != last_alpha || beta != last_beta) {
            args.epilogue = {alpha, beta};
            cs(op.initialize(args, workspace));
            last_alpha = alpha;
            last_beta = beta;
        }
        cs(op());
    }
};


inline std::unique_ptr<Base13> create13(
    int id,
    int parts,
    int M,
    int N,
    int K,
    const float* A,
    const float* B,
    float* C) {
#define MAKE13(ID, BM, BN, WM, WN)                                             \
    case ID:                                                                   \
        if (parts > 1) {                                                       \
            return std::make_unique<Runner13<BM, BN, WM, WN, true>>(           \
                M, N, K, A, B, C, parts);                                     \
        }                                                                      \
        return std::make_unique<Runner13<BM, BN, WM, WN, false>>(              \
            M, N, K, A, B, C, 1);

    switch (id) {
        MAKE13(0, 128, 128, 32, 64)
        MAKE13(1, 128, 64, 32, 32)
        MAKE13(2, 64, 128, 32, 32)
        MAKE13(3, 64, 64, 32, 32)
        MAKE13(4, 32, 64, 16, 32)
        MAKE13(5, 64, 32, 32, 16)
        MAKE13(6, 32, 32, 16, 16)
        MAKE13(7, 128, 256, 32, 64)
    }

#undef MAKE13

    throw std::runtime_error("Unknown CUTLASS config");
}


__global__ void validate13(
    const float* a,
    const float* b,
    size_t n,
    int* bad) {
    size_t i =
        size_t(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i < n &&
        (!isfinite(a[i]) ||
         fabsf(a[i] - b[i]) > 0.002f + 0.0002f * fabsf(b[i]))) {
        atomicExch(bad, 1);
    }
}


inline double trial13(Base13& op, int repeat) {
    Events e;

    op.run(1, 0);
    ck(cudaEventRecord(e.a));

    for (int j = 0; j < repeat; ++j) {
        op.run(1, 0);
    }

    ck(cudaEventRecord(e.b));
    ck(cudaEventSynchronize(e.b));

    float ms;
    ck(cudaEventElapsedTime(&ms, e.a, e.b));
    return ms / repeat;
}


inline std::unique_ptr<Base13> choose13(
    int M,
    int N,
    int K,
    const float* A,
    const float* B,
    float* C,
    float* R,
    cublasHandle_t h) {
    if (!M || !N) {
        return {};
    }

    if (!std::getenv("CUTLASS13_TUNE")) {
        std::ifstream in("cutlass_plan.csv");
        std::string line;

        while (std::getline(in, line)) {
            std::replace(line.begin(), line.end(), ',', ' ');
            std::istringstream stream(line);
            int m, n, k, id, parts;

            if (stream >> m >> n >> k >> id >> parts &&
                m == M &&
                n == N &&
                k == K) {
                return create13(id, parts, M, N, K, A, B, C);
            }
        }

        throw std::runtime_error(
            "Missing shape in cutlass_plan.csv; run tuning first");
    }

    float one = 1.0f;
    float zero = 0.0f;
    cb(cublasSgemm(
        h,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        N,
        M,
        K,
        &one,
        B,
        N,
        A,
        std::max(K, 1),
        &zero,
        R,
        N));

    struct Candidate {
        int id;
        int parts;
        double ms;
    };

    std::vector<Candidate> candidates;
    int* flag;
    ck(cudaMalloc(&flag, 4));

    std::vector<int> parts = {1};
    if (K >= 512 && (N <= 128 || M <= 256)) {
        parts = {1, 4, 16};
    }
    if (K >= 16384) {
        parts = {64, 128, 256};
    }

    for (int id = 0; id < 8; ++id) {
        for (int p : parts) {
            if (N <= 16 &&
                id != 5 &&
                id != 6 &&
                id != 3) {
                continue;
            }

            auto op = create13(id, p, M, N, K, A, B, C);
            double ms = trial13(*op, 1);

            ck(cudaMemset(flag, 0, 4));
            size_t count = size_t(M) * N;
            validate13<<<(count + 255) / 256, 256>>>(
                C, R, count, flag);

            int bad;
            ck(cudaMemcpy(
                &bad,
                flag,
                4,
                cudaMemcpyDeviceToHost));

            std::ofstream all(
                "tuning_candidates.csv",
                std::ios::app);
            all << M << ","
                << N << ","
                << K << ","
                << id << ","
                << p << ","
                << ms << ","
                << bad << "\n";

            if (!bad) {
                candidates.push_back({id, p, ms});
            }
        }
    }

    ck(cudaFree(flag));

    if (candidates.empty()) {
        throw std::runtime_error(
            "No numerically valid CUTLASS candidate");
    }

    std::sort(
        candidates.begin(),
        candidates.end(),
        [](auto a, auto b) {
            return a.ms < b.ms;
        });

    Candidate best = candidates[0];
    best.ms = 1e30;

    for (size_t j = 0;
         j < std::min(size_t(3), candidates.size());
         ++j) {
        auto candidate = candidates[j];
        auto op = create13(
            candidate.id,
            candidate.parts,
            M,
            N,
            K,
            A,
            B,
            C);

        std::vector<double> timings;
        int repeat = std::min(
            100,
            std::max(
                2,
                int(5 / std::max(candidate.ms, 0.001))));

        for (int q = 0; q < 3; ++q) {
            timings.push_back(trial13(*op, repeat));
        }

        std::sort(timings.begin(), timings.end());
        if (timings[1] < best.ms) {
            best = {
                candidate.id,
                candidate.parts,
                timings[1]};
        }
    }

    std::ofstream out("cutlass_plan.csv", std::ios::app);
    out << M << ","
        << N << ","
        << K << ","
        << best.id << ","
        << best.parts << "\n";

    std::cout
        << "CUTLASS selected "
        << M << "x" << N << "x" << K
        << " id=" << best.id
        << " parts=" << best.parts
        << std::endl;

    return create13(
        best.id,
        best.parts,
        M,
        N,
        K,
        A,
        B,
        C);
}

