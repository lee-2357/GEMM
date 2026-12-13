// Genuine NVIDIA CUTLASS 4.9.0 Profiler integration for:
//   1. gemm_sq_tma           (square_tma_wspp/gemm_sq_tma.cuh, unmodified)
//   2. k14_fused_epi_wspp    (epilogue_pingpong_refined/gemm_fused_epi_wspp.cuh via base_runner, unmodified)
//   3. cublas_sgemm_pedantic (cuBLAS CUBLAS_PEDANTIC_MATH pure FP32 reference)
//
// Uses CUTLASS Profiler's native GemmOperationProfiler, DeviceContext, GpuTimer,
// automatic L2 cache eviction multi-workspace rotation, and official CSV reporting.

#include "base_runner.cuh"
#include "gemm_sq_tma.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <iostream>
#include <limits>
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

GemmDescription make_f32_desc(char const* name) {
    MathInstructionDescription math_desc(
        gemm::GemmCoord(1, 1, 1),
        NumericTypeID::kF32,
        OpcodeClassID::kSimt,
        MathOperationID::kMultiplyAdd
    );
    TileDescription tile_desc(
        gemm::GemmCoord(256, 128, 32),
        2,
        gemm::GemmCoord(4, 2, 1),
        math_desc,
        120,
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

class SqTmaOperation : public Operation {
public:
    struct HostWorkspace { int m, n, k; };

    SqTmaOperation() : description_(make_f32_desc("gemm_sq_tma")) {}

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

class BaseFusedEpiWsppOperation : public Operation {
public:
    struct HostWorkspace {
        int m, n, k;
        base_runner::PlanInfo plan;
    };

    BaseFusedEpiWsppOperation() : description_(make_f32_desc("k14_fused_epi_wspp")) {}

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

    uint64_t get_device_workspace_size(void const* configuration_ptr, void const*) const override {
        auto const* config = static_cast<GemmUniversalConfiguration const*>(configuration_ptr);
        auto pi = base_runner::query_plan(config->problem_size.n(), config->problem_size.m(), config->problem_size.k());
        return pi.workspace_bytes == std::numeric_limits<size_t>::max() ? 0 : static_cast<uint64_t>(pi.workspace_bytes);
    }

    Status initialize(void const* configuration_ptr, void* host_workspace, void*, cudaStream_t) const override {
        auto const* config = static_cast<GemmUniversalConfiguration const*>(configuration_ptr);
        auto* hw = static_cast<HostWorkspace*>(host_workspace);
        hw->m = config->problem_size.m();
        hw->n = config->problem_size.n();
        hw->k = config->problem_size.k();
        hw->plan = base_runner::query_plan(hw->n, hw->m, hw->k);
        return hw->plan.workspace_bytes == std::numeric_limits<size_t>::max()
            ? Status::kErrorInvalidProblem : Status::kSuccess;
    }

    Status run(void const* arguments_ptr, void* host_workspace, void* device_workspace, cudaStream_t stream) const override {
        auto const* args = static_cast<GemmUniversalArguments const*>(arguments_ptr);
        auto const* hw = static_cast<HostWorkspace const*>(host_workspace);
        float alpha = *static_cast<float const*>(args->alpha);
        float beta  = *static_cast<float const*>(args->beta);
        float const* A = static_cast<float const*>(args->A);
        float const* B = static_cast<float const*>(args->B);
        float const* C = static_cast<float const*>(args->C);
        float* D       = static_cast<float*>(args->D);
        float* ws      = static_cast<float*>(device_workspace);

        if (beta != 0.0f && C != nullptr && D != C) {
            if (cudaMemcpyAsync(D, C, size_t(hw->m) * size_t(hw->n) * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                return Status::kErrorInternal;
        }
        cudaError_t err = base_runner::launch(
            hw->n, hw->m, hw->k, alpha, B, A, beta, D,
            ws, hw->plan.workspace_bytes, hw->plan.tile, hw->plan.parts, stream);
        return err == cudaSuccess ? Status::kSuccess : Status::kErrorInternal;
    }

private:
    GemmDescription description_;
};

class CublasPedanticOperation : public Operation {
public:
    struct HostWorkspace { int m, n, k; };

    CublasPedanticOperation() : description_(make_f32_desc("cublas_sgemm_pedantic")) {
        if (cublasCreate(&handle_) == CUBLAS_STATUS_SUCCESS) {
            cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH);
        } else {
            handle_ = nullptr;
        }
    }
    ~CublasPedanticOperation() override { if (handle_) cublasDestroy(handle_); }

    OperationDescription const& description() const override { return description_; }

    Status can_implement(void const* configuration_ptr, void const* arguments_ptr) const override {
        if (!handle_) return Status::kErrorInternal;
        auto const* config = static_cast<GemmUniversalConfiguration const*>(configuration_ptr);
        if (!config) return Status::kErrorInvalidProblem;
        if (config->mode != GemmUniversalMode::kGemm || config->batch_count != 1)
            return Status::kErrorNotSupported;
        int m = config->problem_size.m(), n = config->problem_size.n(), k = config->problem_size.k();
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
        cublasSetStream(handle_, stream);
        cublasStatus_t st = cublasSgemm(handle_, CUBLAS_OP_N, CUBLAS_OP_N,
                                        hw->m, hw->n, hw->k,
                                        &alpha, A, hw->m, B, hw->k, &beta, D, hw->m);
        return st == CUBLAS_STATUS_SUCCESS ? Status::kSuccess : Status::kErrorInternal;
    }

private:
    GemmDescription description_;
    cublasHandle_t handle_{nullptr};
};

}  // namespace

namespace cutlass {
namespace library {

void initialize_all(Manifest& manifest) {
    manifest.append(new SqTmaOperation());
    manifest.append(new BaseFusedEpiWsppOperation());
    manifest.append(new CublasPedanticOperation());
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
