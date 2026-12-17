// CUTLASS Profiler benchmark harness comparing:
//   1. cutlass_k13           : User's kernel13 CUTLASS OpClassSimt FP32 implementation (cutlass_gemm13.cuh, unmodified)
//   2. cutlass_k13_128x128   : User's kernel13 config id=0 (128x128x8, warp 32x64x8) for direct tile comparison
//   3. gemm_sq_tma           : User's handwritten SM120a TMA + WS-PP + Stream-K FP32 kernel (gemm_sq_tma.cuh, unmodified)
//   4. cublas_sgemm_pedantic : cuBLAS CUBLAS_PEDANTIC_MATH (strict IEEE FP32 CUDA Core baseline)
//   5. cublas_sgemm_default  : cuBLAS CUBLAS_DEFAULT_MATH (default FP32 cuBLAS)
//   6. cublas_sgemm_tf32     : cuBLAS CUBLAS_TF32_TENSOR_OP_MATH (Tensor Core TF32 throughput reference)
//
// All operations use Row-Major layout (A: MxK, B: KxN, C/D: MxN) via genuine NVIDIA CUTLASS Profiler
// (GemmOperationProfiler, DeviceContext, GpuTimer, multi-workspace L2 flush, official CSV output).

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>

// Minimal helpers required by unmodified cutlass_gemm13.cuh (same as kernel13/benchmark_gemm.cu)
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

#include "cutlass/library/library.h"
#include "cutlass/library/manifest.h"
#include "cutlass/library/singleton.h"
#include "cutlass/profiler/device_context.h"
#include "cutlass/profiler/gemm_operation_profiler.h"
#include "cutlass/profiler/options.h"

namespace {

using namespace cutlass;
using namespace cutlass::library;

GemmDescription make_f32_rowmajor_desc(char const* name,
                                       OpcodeClassID opcode_class = OpcodeClassID::kSimt,
                                       gemm::GemmCoord cta_shape = gemm::GemmCoord(128, 128, 8),
                                       int stages = 2,
                                       int min_cc = 80) {
    MathInstructionDescription math_desc(
        opcode_class == OpcodeClassID::kTensorOp ? gemm::GemmCoord(16, 8, 8) : gemm::GemmCoord(1, 1, 1),
        NumericTypeID::kF32,
        opcode_class,
        MathOperationID::kMultiplyAdd
    );
    TileDescription tile_desc(
        cta_shape,
        stages,
        gemm::GemmCoord(4, 2, 1),
        math_desc,
        min_cc,
        129,
        gemm::GemmCoord(1, 1, 1)
    );
    OperationDescription op_desc(name, Provider::kCUTLASS, OperationKind::kGemm, tile_desc);
    TensorDescription tensor_desc(NumericTypeID::kF32, LayoutTypeID::kColumnMajor, 1);
    return GemmDescription(
        op_desc,
        GemmKind::kUniversal,
        tensor_desc, tensor_desc, tensor_desc, tensor_desc,
        NumericTypeID::kF32,
        SplitKMode::kNone,
        cutlass::library::ComplexTransform::kNone,
        cutlass::library::ComplexTransform::kNone
    );
}

// Plan lookup table matching kernel13/cutlass_plan.csv, with fallback matching its square scaling rule:
//   N <= 256 -> id=6 (32x32)
//   N <  512 -> id=4 (32x64)
//   N < 1024 -> id=0 (128x128)
//   N < 2048 -> id=2 (64x128)
//   N >=2048 -> id=7 (128x256)
int select_k13_config_id(int m, int n, int k) {
    static std::map<std::tuple<int, int, int>, int> plan_map = []() {
        std::map<std::tuple<int, int, int>, int> mp;
        std::ifstream in("cutlass_plan.csv");
        std::string line;
        while (std::getline(in, line)) {
            std::replace(line.begin(), line.end(), ',', ' ');
            std::istringstream ss(line);
            int pm, pn, pk, id, parts;
            if (ss >> pm >> pn >> pk >> id >> parts && parts == 1) {
                mp.emplace(std::make_tuple(pm, pn, pk), id);
            }
        }
        return mp;
    }();

    auto it = plan_map.find(std::make_tuple(m, n, k));
    if (it != plan_map.end()) return it->second;

    const long long mn = 1LL * m * n;
    if (mn <= 256LL * 256) return 6;    // 32x32
    if (mn <  512LL * 512) return 4;    // 32x64
    if (mn < 1024LL * 1024) return 0;   // 128x128
    if (mn < 2048LL * 2048) return 2;   // 64x128
    return 7;                           // 128x256 (selected by kernel13 tuning for 2048/4096+)
}

template <int BM, int BN, int WM, int WN>
Status run_k13_type(int m, int n, int k, int lda, int ldb, int ldc, int ldd,
                    float alpha, float beta,
                    float const* A, float const* B, float const* C, float* D,
                    cudaStream_t stream) {
    using Op = typename Type13<BM, BN, WM, WN, false>::Op;
    typename Op::Arguments args(
        {m, n, k},
        {A, std::max(1, lda)},
        {B, std::max(1, ldb)},
        {C, std::max(1, ldc)},
        {D, std::max(1, ldd)},
        {alpha, beta},
        1
    );
    Op op;
    Status st = op.initialize(args, nullptr, stream);
    if (st != Status::kSuccess) return st;
    return op.run(stream);
}

// -----------------------------------------------------------------------------
// 1. CUTLASS Kernel 13 Operation (auto-selected from kernel13's 8 Type13 configs or fixed id)
// -----------------------------------------------------------------------------
class CutlassK13Operation : public Operation {
public:
    struct HostWorkspace {
        int m, n, k;
        int lda, ldb, ldc, ldd;
        int config_id;
    };

    CutlassK13Operation(char const* name, int fixed_id, gemm::GemmCoord cta_shape)
        : description_(make_f32_rowmajor_desc(name, OpcodeClassID::kSimt, cta_shape, 2, 80)),
          fixed_id_(fixed_id) {}

    OperationDescription const& description() const override { return description_; }

    Status can_implement(void const* configuration_ptr, void const* arguments_ptr) const override {
        auto const* config = static_cast<GemmUniversalConfiguration const*>(configuration_ptr);
        if (!config) return Status::kErrorInvalidProblem;
        if (config->mode != GemmUniversalMode::kGemm || config->batch_count != 1)
            return Status::kErrorNotSupported;
        int m = config->problem_size.m();
        int n = config->problem_size.n();
        int k = config->problem_size.k();
        if (m <= 0 || n <= 0 || k <= 0) return Status::kErrorInvalidProblem;
        if (config->lda != m || config->ldb != k || config->ldc != m || config->ldd != m)
            return Status::kErrorNotSupported;
        if (arguments_ptr) {
            auto const* args = static_cast<GemmUniversalArguments const*>(arguments_ptr);
            if (args->pointer_mode != ScalarPointerMode::kHost) return Status::kErrorNotSupported;
        }
        return Status::kSuccess;
    }

    uint64_t get_host_workspace_size(void const*) const override { return sizeof(HostWorkspace); }
    uint64_t get_device_workspace_size(void const*, void const*) const override { return 0; }

    Status initialize(void const* configuration_ptr, void* host_workspace, void*, cudaStream_t) const override {
        auto const* config = static_cast<GemmUniversalConfiguration const*>(configuration_ptr);
        auto* hw = static_cast<HostWorkspace*>(host_workspace);
        hw->m = config->problem_size.m();
        hw->n = config->problem_size.n();
        hw->k = config->problem_size.k();
        hw->lda = static_cast<int>(config->lda);
        hw->ldb = static_cast<int>(config->ldb);
        hw->ldc = static_cast<int>(config->ldc);
        hw->ldd = static_cast<int>(config->ldd);
        hw->config_id = (fixed_id_ >= 0) ? fixed_id_ : select_k13_config_id(hw->m, hw->n, hw->k);
        return Status::kSuccess;
    }

    Status run(void const* arguments_ptr, void* host_workspace, void*, cudaStream_t stream) const override {
        auto const* args = static_cast<GemmUniversalArguments const*>(arguments_ptr);
        auto const* hw = static_cast<HostWorkspace const*>(host_workspace);
        float alpha = *static_cast<float const*>(args->alpha);
        float beta  = *static_cast<float const*>(args->beta);
        float const* A = static_cast<float const*>(args->A);
        float const* B = static_cast<float const*>(args->B);
        float const* C = static_cast<float const*>(args->C);
        float* D       = static_cast<float*>(args->D);

        // Column-major D(m x n) = alpha * A(m x k) * B(k x n) + beta * C(m x n)
        // <=> Row-major D^T(n x m) = alpha * B^T(n x k) * A^T(k x m) + beta * C^T(n x m)
        const int rm = hw->n, rn = hw->m, rk = hw->k;
        const int rlda = hw->ldb, rldb = hw->lda, rldc = hw->ldc, rldd = hw->ldd;

        switch (hw->config_id) {
            case 0: return run_k13_type<128, 128, 32, 64>(rm, rn, rk, rlda, rldb, rldc, rldd, alpha, beta, B, A, C, D, stream);
            case 1: return run_k13_type<128,  64, 32, 32>(rm, rn, rk, rlda, rldb, rldc, rldd, alpha, beta, B, A, C, D, stream);
            case 2: return run_k13_type< 64, 128, 32, 32>(rm, rn, rk, rlda, rldb, rldc, rldd, alpha, beta, B, A, C, D, stream);
            case 3: return run_k13_type< 64,  64, 32, 32>(rm, rn, rk, rlda, rldb, rldc, rldd, alpha, beta, B, A, C, D, stream);
            case 4: return run_k13_type< 32,  64, 16, 32>(rm, rn, rk, rlda, rldb, rldc, rldd, alpha, beta, B, A, C, D, stream);
            case 5: return run_k13_type< 64,  32, 32, 16>(rm, rn, rk, rlda, rldb, rldc, rldd, alpha, beta, B, A, C, D, stream);
            case 6: return run_k13_type< 32,  32, 16, 16>(rm, rn, rk, rlda, rldb, rldc, rldd, alpha, beta, B, A, C, D, stream);
            case 7: return run_k13_type<128, 256, 32, 64>(rm, rn, rk, rlda, rldb, rldc, rldd, alpha, beta, B, A, C, D, stream);
            default: return Status::kErrorInvalidProblem;
        }
    }

private:
    GemmDescription description_;
    int fixed_id_;
};

// -----------------------------------------------------------------------------
// 2. Handwritten Kernel 14 Square TMA WS-PP Operation (gemm_sq_tma.cuh)
// -----------------------------------------------------------------------------
class SqTmaOperation : public Operation {
public:
    struct HostWorkspace { int m, n, k; };

    SqTmaOperation()
        : description_(make_f32_rowmajor_desc("gemm_sq_tma", OpcodeClassID::kSimt, gemm::GemmCoord(256, 128, 32), 2, 120)) {}

    OperationDescription const& description() const override { return description_; }

    Status can_implement(void const* configuration_ptr, void const* arguments_ptr) const override {
        auto const* config = static_cast<GemmUniversalConfiguration const*>(configuration_ptr);
        if (!config) return Status::kErrorInvalidProblem;
        if (config->mode != GemmUniversalMode::kGemm || config->batch_count != 1)
            return Status::kErrorNotSupported;
        int m = config->problem_size.m();
        int n = config->problem_size.n();
        int k = config->problem_size.k();
        if (m <= 0 || n <= 0 || k <= 0) return Status::kErrorInvalidProblem;
        if (config->lda != m || config->ldb != k || config->ldc != m || config->ldd != m)
            return Status::kErrorNotSupported;
        if (arguments_ptr) {
            auto const* args = static_cast<GemmUniversalArguments const*>(arguments_ptr);
            if (args->pointer_mode != ScalarPointerMode::kHost) return Status::kErrorNotSupported;
        }
        return Status::kSuccess;
    }

    uint64_t get_host_workspace_size(void const*) const override { return sizeof(HostWorkspace); }
    uint64_t get_device_workspace_size(void const*, void const*) const override { return 0; }

    Status initialize(void const* configuration_ptr, void* host_workspace, void*, cudaStream_t) const override {
        auto const* config = static_cast<GemmUniversalConfiguration const*>(configuration_ptr);
        auto* hw = static_cast<HostWorkspace*>(host_workspace);
        hw->m = config->problem_size.m();
        hw->n = config->problem_size.n();
        hw->k = config->problem_size.k();
        return Status::kSuccess;
    }

    Status run(void const* arguments_ptr, void* host_workspace, void*, cudaStream_t stream) const override {
        auto const* args = static_cast<GemmUniversalArguments const*>(arguments_ptr);
        auto const* hw = static_cast<HostWorkspace const*>(host_workspace);
        float alpha = *static_cast<float const*>(args->alpha);
        float beta  = *static_cast<float const*>(args->beta);
        float const* A = static_cast<float const*>(args->A);
        float const* B = static_cast<float const*>(args->B);
        float const* C = static_cast<float const*>(args->C);
        float* D       = static_cast<float*>(args->D);

        if (beta != 0.0f && C != nullptr && D != C) {
            if (cudaMemcpyAsync(D, C, size_t(hw->m) * size_t(hw->n) * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                return Status::kErrorInternal;
        }
        // Column-major D(m x n) = A(m x k) * B(k x n) <=> Row-major D^T(n x m) = B^T(n x k) * A^T(k x m)
        cudaError_t err = gemm_sq_tma::launch(hw->n, hw->m, hw->k, alpha, B, A, beta, D, stream);
        return err == cudaSuccess ? Status::kSuccess : Status::kErrorInternal;
    }

private:
    GemmDescription description_;
};

// -----------------------------------------------------------------------------
// 3. cuBLAS Operations (Pedantic FP32, Default FP32, TF32 TensorOp Reference)
// -----------------------------------------------------------------------------
class CublasRowMajorOperation : public Operation {
public:
    struct HostWorkspace { int m, n, k, lda, ldb, ldc, ldd; };

    CublasRowMajorOperation(char const* name, cublasMath_t math_mode, OpcodeClassID opcode_class)
        : description_(make_f32_rowmajor_desc(name, opcode_class, gemm::GemmCoord(128, 128, 16), 2, 80)),
          math_mode_(math_mode) {
        if (cublasCreate(&handle_) == CUBLAS_STATUS_SUCCESS) {
            cublasSetMathMode(handle_, math_mode_);
        } else {
            handle_ = nullptr;
        }
    }

    ~CublasRowMajorOperation() override {
        if (handle_) cublasDestroy(handle_);
    }

    OperationDescription const& description() const override { return description_; }

    Status can_implement(void const* configuration_ptr, void const* arguments_ptr) const override {
        if (!handle_) return Status::kErrorInternal;
        auto const* config = static_cast<GemmUniversalConfiguration const*>(configuration_ptr);
        if (!config) return Status::kErrorInvalidProblem;
        if (config->mode != GemmUniversalMode::kGemm || config->batch_count != 1)
            return Status::kErrorNotSupported;
        int m = config->problem_size.m();
        int n = config->problem_size.n();
        int k = config->problem_size.k();
        if (m <= 0 || n <= 0 || k <= 0) return Status::kErrorInvalidProblem;
        if (config->lda != m || config->ldb != k || config->ldc != m || config->ldd != m)
            return Status::kErrorNotSupported;
        if (arguments_ptr) {
            auto const* args = static_cast<GemmUniversalArguments const*>(arguments_ptr);
            if (args->pointer_mode != ScalarPointerMode::kHost) return Status::kErrorNotSupported;
        }
        return Status::kSuccess;
    }

    uint64_t get_host_workspace_size(void const*) const override { return sizeof(HostWorkspace); }
    uint64_t get_device_workspace_size(void const*, void const*) const override { return 0; }

    Status initialize(void const* configuration_ptr, void* host_workspace, void*, cudaStream_t) const override {
        auto const* config = static_cast<GemmUniversalConfiguration const*>(configuration_ptr);
        auto* hw = static_cast<HostWorkspace*>(host_workspace);
        hw->m = config->problem_size.m();
        hw->n = config->problem_size.n();
        hw->k = config->problem_size.k();
        hw->lda = static_cast<int>(config->lda);
        hw->ldb = static_cast<int>(config->ldb);
        hw->ldc = static_cast<int>(config->ldc);
        hw->ldd = static_cast<int>(config->ldd);
        return Status::kSuccess;
    }

    Status run(void const* arguments_ptr, void* host_workspace, void*, cudaStream_t stream) const override {
        auto const* args = static_cast<GemmUniversalArguments const*>(arguments_ptr);
        auto const* hw = static_cast<HostWorkspace const*>(host_workspace);
        float alpha = *static_cast<float const*>(args->alpha);
        float beta  = *static_cast<float const*>(args->beta);
        float const* A = static_cast<float const*>(args->A);
        float const* B = static_cast<float const*>(args->B);
        float const* C = static_cast<float const*>(args->C);
        float* D       = static_cast<float*>(args->D);

        if (beta != 0.0f && C != nullptr && D != C) {
            if (cudaMemcpyAsync(D, C, size_t(hw->m) * size_t(hw->n) * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                return Status::kErrorInternal;
        }
        cublasSetStream(handle_, stream);
        // Native Column-major D(m x n) = alpha * A(m x k) * B(k x n) + beta * D(m x n)
        cublasStatus_t st = cublasSgemm(
            handle_, CUBLAS_OP_N, CUBLAS_OP_N,
            hw->m, hw->n, hw->k,
            &alpha, A, hw->lda, B, hw->ldb,
            &beta, D, hw->ldd);
        return st == CUBLAS_STATUS_SUCCESS ? Status::kSuccess : Status::kErrorInternal;
    }

private:
    GemmDescription description_;
    cublasMath_t math_mode_;
    cublasHandle_t handle_{nullptr};
};

}  // namespace

namespace cutlass {
namespace library {

void initialize_all(Manifest& manifest) {
    manifest.append(new CutlassK13Operation("cutlass_k13", -1, gemm::GemmCoord(128, 256, 8)));
    manifest.append(new CutlassK13Operation("cutlass_k13_128x128", 0, gemm::GemmCoord(128, 128, 8)));
    manifest.append(new SqTmaOperation());
    manifest.append(new CublasRowMajorOperation("cublas_sgemm_pedantic", CUBLAS_PEDANTIC_MATH, OpcodeClassID::kSimt));
    manifest.append(new CublasRowMajorOperation("cublas_sgemm_default",  CUBLAS_DEFAULT_MATH,  OpcodeClassID::kSimt));
    manifest.append(new CublasRowMajorOperation("cublas_sgemm_tf32",     CUBLAS_TF32_TENSOR_OP_MATH, OpcodeClassID::kTensorOp));
}

void initialize_reference_operations(Manifest&) {}
void initialize_all_reduction_op(Manifest&) {}

}  // namespace library
}  // namespace cutlass

int main(int argc, char const* arg[]) {
    cutlass::CommandLine cmdline(argc, arg);
    cutlass::profiler::Options options(cmdline);

    if (options.about.help) {
        cutlass::profiler::GemmOperationProfiler profiler(options);
        profiler.print_usage(std::cout);
        return 0;
    }
    if (options.about.device_info) {
        options.device.print_device_info(std::cout);
        return 0;
    }

    cutlass::profiler::DeviceContext device_context;
    cutlass::profiler::GemmOperationProfiler gemm_profiler(options);
    return gemm_profiler.profile_all(
        options,
        cutlass::library::Singleton::get().manifest,
        device_context);
}
