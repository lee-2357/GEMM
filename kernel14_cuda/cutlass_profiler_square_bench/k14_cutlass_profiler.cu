// CUTLASS Profiler custom integration for all Kernel 14 user GEMM implementations:
//   - combined_optimizations:    original_gemm.cuh (gemm14), gemm.cuh (gemm14_combined_optimizations)
//   - epilogue_and_pingpong:     gemm_epilogue.cuh, gemm_ws_pingpong.cuh, gemm_epilogue_ws_pingpong.cuh
//   - epilogue_pingpong_refined: gemm_m1_epi_occ_bypass.cuh, gemm_m2_wspp_nostraggler.cuh,
//                                gemm_m3_wspp_swizzle8.cuh, gemm_m4_meta_orig.cuh,
//                                gemm_fused_wspp.cuh, gemm_fused_epi_wspp.cuh, gemm_fused_all.cuh
//   - Reference baseline:        cublas_sgemm_pedantic (CUBLAS_PEDANTIC_MATH, pure FP32)
//
// Uses genuine NVIDIA CUTLASS Profiler (`cutlass::profiler::GemmOperationProfiler`,
// `Options`, `DeviceContext`, `PerformanceReport`, `GpuTimer`, and `cublasLt` verification).

#include "../combined_optimizations/original_gemm.cuh"
#include "../epilogue_pingpong_refined/gemm.cuh"
#include "../epilogue_pingpong_refined/gemm_epilogue.cuh"
#include "../epilogue_pingpong_refined/gemm_ws_pingpong.cuh"
#include "../epilogue_pingpong_refined/gemm_epilogue_ws_pingpong.cuh"
#include "../epilogue_pingpong_refined/gemm_m1_epi_occ_bypass.cuh"
#include "../epilogue_pingpong_refined/gemm_m2_wspp_nostraggler.cuh"
#include "../epilogue_pingpong_refined/gemm_m3_wspp_swizzle8.cuh"
#include "../epilogue_pingpong_refined/gemm_m4_meta_orig.cuh"
#include "../epilogue_pingpong_refined/gemm_fused_wspp.cuh"
#include "../epilogue_pingpong_refined/gemm_fused_epi_wspp.cuh"
#include "../epilogue_pingpong_refined/gemm_fused_all.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <iostream>
#include <memory>
#include <string>

#include "cutlass/library/library.h"
#include "cutlass/library/manifest.h"
#include "cutlass/library/singleton.h"
#include "cutlass/profiler/device_context.h"
#include "cutlass/profiler/gemm_operation_profiler.h"
#include "cutlass/profiler/options.h"

namespace {

using namespace cutlass;
using namespace cutlass::library;

GemmDescription make_rowmajor_f32_desc(char const* name) {
    MathInstructionDescription math_desc(
        gemm::GemmCoord(1, 1, 1),
        NumericTypeID::kF32,
        OpcodeClassID::kSimt,
        MathOperationID::kMultiplyAdd
    );
    TileDescription tile_desc(
        gemm::GemmCoord(128, 128, 16),
        2,
        gemm::GemmCoord(4, 2, 1),
        math_desc,
        80,
        129,
        gemm::GemmCoord(1, 1, 1)
    );
    OperationDescription op_desc(
        name,
        Provider::kCUTLASS,
        OperationKind::kGemm,
        tile_desc
    );
    TensorDescription tensor_desc(
        NumericTypeID::kF32,
        LayoutTypeID::kColumnMajor,
        1
    );
    return GemmDescription(
        op_desc,
        GemmKind::kUniversal,
        tensor_desc,
        tensor_desc,
        tensor_desc,
        tensor_desc,
        NumericTypeID::kF32,
        SplitKMode::kNone,
        cutlass::library::ComplexTransform::kNone,
        cutlass::library::ComplexTransform::kNone
    );
}

template <typename Traits>
class CustomGemmOperation : public Operation {
public:
    using PlanType = typename Traits::PlanType;

    struct HostWorkspace {
        int m;
        int n;
        int k;
        PlanType plan;
        size_t device_bytes;
    };

    explicit CustomGemmOperation(char const* name)
        : description_(make_rowmajor_f32_desc(name)) {}

    OperationDescription const& description() const override {
        return description_;
    }

    Status can_implement(void const* configuration_ptr, void const* arguments_ptr) const override {
        auto const* config = static_cast<GemmUniversalConfiguration const*>(configuration_ptr);
        if (!config) return Status::kErrorInvalidProblem;
        if (config->mode != GemmUniversalMode::kGemm || config->batch_count != 1) {
            return Status::kErrorNotSupported;
        }
        int m = config->problem_size.m();
        int n = config->problem_size.n();
        int k = config->problem_size.k();
        if (m <= 0 || n <= 0 || k <= 0) return Status::kErrorInvalidProblem;
        if (config->lda != m || config->ldb != k || config->ldc != m || config->ldd != m) {
            return Status::kErrorNotSupported;
        }
        if (arguments_ptr) {
            auto const* args = static_cast<GemmUniversalArguments const*>(arguments_ptr);
            if (args->pointer_mode != ScalarPointerMode::kHost) {
                return Status::kErrorNotSupported;
            }
        }
        return Status::kSuccess;
    }

    uint64_t get_host_workspace_size(void const*) const override {
        return sizeof(HostWorkspace);
    }

    uint64_t get_device_workspace_size(void const* configuration_ptr, void const*) const override {
        auto const* config = static_cast<GemmUniversalConfiguration const*>(configuration_ptr);
        int m = config->problem_size.m();
        int n = config->problem_size.n();
        int k = config->problem_size.k();
        // Column-major D(m x n) = A(m x k) * B(k x n) is memory-identical to
        // row-major D^T(n x m) = B^T(n x k) * A^T(k x m).
        PlanType plan = Traits::select_plan(n, m, k);
        size_t bytes = Traits::workspace_bytes(n, m, k, plan);
        return bytes == std::numeric_limits<size_t>::max() ? 0 : static_cast<uint64_t>(bytes);
    }

    Status initialize(
        void const* configuration_ptr,
        void* host_workspace,
        void* /*device_workspace*/,
        cudaStream_t /*stream*/) const override {
        auto const* config = static_cast<GemmUniversalConfiguration const*>(configuration_ptr);
        auto* hw = static_cast<HostWorkspace*>(host_workspace);
        hw->m = config->problem_size.m();
        hw->n = config->problem_size.n();
        hw->k = config->problem_size.k();
        hw->plan = Traits::select_plan(hw->n, hw->m, hw->k);
        hw->device_bytes = Traits::workspace_bytes(hw->n, hw->m, hw->k, hw->plan);
        return hw->device_bytes == std::numeric_limits<size_t>::max()
            ? Status::kErrorInvalidProblem
            : Status::kSuccess;
    }

    Status run(
        void const* arguments_ptr,
        void* host_workspace,
        void* device_workspace,
        cudaStream_t stream) const override {
        auto const* args = static_cast<GemmUniversalArguments const*>(arguments_ptr);
        auto const* hw = static_cast<HostWorkspace const*>(host_workspace);
        float alpha = *static_cast<float const*>(args->alpha);
        float beta = *static_cast<float const*>(args->beta);
        float const* A = static_cast<float const*>(args->A);
        float const* B = static_cast<float const*>(args->B);
        float const* C = static_cast<float const*>(args->C);
        float* D = static_cast<float*>(args->D);
        float* ws = static_cast<float*>(device_workspace);

        if (beta != 0.0f && C != nullptr && D != C) {
            cudaError_t cpy = cudaMemcpyAsync(
                D, C, size_t(hw->m) * size_t(hw->n) * sizeof(float),
                cudaMemcpyDeviceToDevice, stream);
            if (cpy != cudaSuccess) return Status::kErrorInternal;
        }

        cudaError_t err = Traits::launch(
            hw->n, hw->m, hw->k,
            alpha, B, A, beta, D,
            ws, hw->device_bytes, hw->plan, stream);
        return err == cudaSuccess ? Status::kSuccess : Status::kErrorInternal;
    }

private:
    GemmDescription description_;
};

class CublasPedanticOperation : public Operation {
public:
    struct HostWorkspace {
        int m;
        int n;
        int k;
    };

    CublasPedanticOperation()
        : description_(make_rowmajor_f32_desc("cublas_sgemm_pedantic")) {
        if (cublasCreate(&handle_) == CUBLAS_STATUS_SUCCESS) {
            cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH);
        } else {
            handle_ = nullptr;
        }
    }

    ~CublasPedanticOperation() override {
        if (handle_) cublasDestroy(handle_);
    }

    OperationDescription const& description() const override {
        return description_;
    }

    Status can_implement(void const* configuration_ptr, void const* arguments_ptr) const override {
        if (!handle_) return Status::kErrorInternal;
        auto const* config = static_cast<GemmUniversalConfiguration const*>(configuration_ptr);
        if (!config) return Status::kErrorInvalidProblem;
        if (config->mode != GemmUniversalMode::kGemm || config->batch_count != 1) {
            return Status::kErrorNotSupported;
        }
        int m = config->problem_size.m();
        int n = config->problem_size.n();
        int k = config->problem_size.k();
        if (m <= 0 || n <= 0 || k <= 0) return Status::kErrorInvalidProblem;
        if (config->lda != m || config->ldb != k || config->ldc != m || config->ldd != m) {
            return Status::kErrorNotSupported;
        }
        if (arguments_ptr) {
            auto const* args = static_cast<GemmUniversalArguments const*>(arguments_ptr);
            if (args->pointer_mode != ScalarPointerMode::kHost) {
                return Status::kErrorNotSupported;
            }
        }
        return Status::kSuccess;
    }

    uint64_t get_host_workspace_size(void const*) const override {
        return sizeof(HostWorkspace);
    }

    uint64_t get_device_workspace_size(void const*, void const*) const override {
        return 0;
    }

    Status initialize(
        void const* configuration_ptr,
        void* host_workspace,
        void*,
        cudaStream_t) const override {
        auto const* config = static_cast<GemmUniversalConfiguration const*>(configuration_ptr);
        auto* hw = static_cast<HostWorkspace*>(host_workspace);
        hw->m = config->problem_size.m();
        hw->n = config->problem_size.n();
        hw->k = config->problem_size.k();
        return Status::kSuccess;
    }

    Status run(
        void const* arguments_ptr,
        void* host_workspace,
        void*,
        cudaStream_t stream) const override {
        auto const* args = static_cast<GemmUniversalArguments const*>(arguments_ptr);
        auto const* hw = static_cast<HostWorkspace const*>(host_workspace);
        float alpha = *static_cast<float const*>(args->alpha);
        float beta = *static_cast<float const*>(args->beta);
        float const* A = static_cast<float const*>(args->A);
        float const* B = static_cast<float const*>(args->B);
        float const* C = static_cast<float const*>(args->C);
        float* D = static_cast<float*>(args->D);

        if (beta != 0.0f && C != nullptr && D != C) {
            cudaError_t cpy = cudaMemcpyAsync(
                D, C, size_t(hw->m) * size_t(hw->n) * sizeof(float),
                cudaMemcpyDeviceToDevice, stream);
            if (cpy != cudaSuccess) return Status::kErrorInternal;
        }

        cublasSetStream(handle_, stream);
        cublasStatus_t st = cublasSgemm(
            handle_, CUBLAS_OP_N, CUBLAS_OP_N,
            hw->m, hw->n, hw->k,
            &alpha, A, hw->m, B, hw->k,
            &beta, D, hw->m);
        return st == CUBLAS_STATUS_SUCCESS ? Status::kSuccess : Status::kErrorInternal;
    }

private:
    GemmDescription description_;
    cublasHandle_t handle_{nullptr};
};

#define DEFINE_K14_TRAITS(StructName, Namespace)                                        \
struct StructName {                                                                     \
    using PlanType = Namespace::Plan;                                                   \
    static PlanType select_plan(int m, int n, int k) {                                  \
        return Namespace::select_plan(m, n, k);                                         \
    }                                                                                   \
    static size_t workspace_bytes(int m, int n, int k, PlanType p) {                    \
        return Namespace::workspace_bytes(m, n, k, p);                                  \
    }                                                                                   \
    static cudaError_t launch(int m, int n, int k, float alpha, float const* a,         \
                              float const* b, float beta, float* c, float* ws,          \
                              size_t bytes, PlanType p, cudaStream_t stream) {          \
        return Namespace::launch(m, n, k, alpha, a, b, beta, c, ws, bytes, p, stream);  \
    }                                                                                   \
};

DEFINE_K14_TRAITS(TraitsOriginal,       gemm14)
DEFINE_K14_TRAITS(TraitsCombined,       gemm14_combined_optimizations)
DEFINE_K14_TRAITS(TraitsEpilogue,       gemm14_epilogue)
DEFINE_K14_TRAITS(TraitsWsPingPong,     gemm14_ws_pingpong)
DEFINE_K14_TRAITS(TraitsEpiWsPingPong,  gemm14_epilogue_ws_pingpong)
DEFINE_K14_TRAITS(TraitsM1EpiOcc,       gemm14_m1_epi_occ_bypass)
DEFINE_K14_TRAITS(TraitsM2NoStrag,      gemm14_m2_wspp_nostraggler)
DEFINE_K14_TRAITS(TraitsM3Swiz8,        gemm14_m3_wspp_swizzle8)
DEFINE_K14_TRAITS(TraitsM4MetaOrig,     gemm14_m4_meta_orig)
DEFINE_K14_TRAITS(TraitsFusedWspp,      gemm14_fused_wspp)
DEFINE_K14_TRAITS(TraitsFusedEpiWspp,   gemm14_fused_epi_wspp)
DEFINE_K14_TRAITS(TraitsFusedAll,       gemm14_fused_all)

#undef DEFINE_K14_TRAITS

}  // namespace

namespace cutlass {
namespace library {

void initialize_all(Manifest& manifest) {
    manifest.append(new CustomGemmOperation<TraitsOriginal>("k14_original"));
    manifest.append(new CustomGemmOperation<TraitsCombined>("k14_combined"));
    manifest.append(new CustomGemmOperation<TraitsEpilogue>("k14_epilogue"));
    manifest.append(new CustomGemmOperation<TraitsWsPingPong>("k14_ws_pingpong"));
    manifest.append(new CustomGemmOperation<TraitsEpiWsPingPong>("k14_epilogue_ws_pingpong"));
    manifest.append(new CustomGemmOperation<TraitsM1EpiOcc>("k14_m1_epi_occ"));
    manifest.append(new CustomGemmOperation<TraitsM2NoStrag>("k14_m2_wspp_nostrag"));
    manifest.append(new CustomGemmOperation<TraitsM3Swiz8>("k14_m3_wspp_swiz8"));
    manifest.append(new CustomGemmOperation<TraitsM4MetaOrig>("k14_m4_meta_orig"));
    manifest.append(new CustomGemmOperation<TraitsFusedWspp>("k14_fused_wspp"));
    manifest.append(new CustomGemmOperation<TraitsFusedEpiWspp>("k14_fused_epi_wspp"));
    manifest.append(new CustomGemmOperation<TraitsFusedAll>("k14_fused_all"));
    manifest.append(new CublasPedanticOperation());
}

void initialize_reference_operations(Manifest& /*manifest*/) {}
void initialize_all_reduction_op(Manifest& /*manifest*/) {}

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
