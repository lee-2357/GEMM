# Kernel7 warp specialization for RTX 5060 (SM120)

Four independent public headers, sharing ws_core.h:

| Header / plan | Persistent output lanes | Consumer groups | Work |
|---|---:|---:|---|
| kernel7_cooperative.cuh / Kernel7Cooperative | 1 | 2 x 128 threads | same 128x128 tile split along M |
| kernel7_pingpong.cuh / Kernel7PingPong | 2 | 1 x 128 per lane | different tiles, two 8x8 microtiles per consumer |
| kernel7_cooperative_pingpong.cuh / Kernel7CooperativePingPong | 2 | 2 x 128 per lane | custom hybrid: cooperative halves on each independent tile |
| kernel7_cooperative_pingpong_raster.cuh / Kernel7CooperativePingPongRaster | 2 | 2 x 128 per lane | hybrid plus CUTLASS IdentitySwizzle<4> tile task order |

Each CTA has one dedicated 32-thread producer warp. Producer is intentionally one warp rather than a Hopper four-warp producer group: it performs scalar coalesced global loads directly into shared memory on SM120. Consumers exclusively perform FP32 FMA and epilogue. No consumer performs global A/B loads. Producer visits lane 0 then lane 1 for each K stage. Independent two-slot rings use CUDA block-scope phase barriers (filled/empty). A slot cannot be overwritten until every consumer has released it. The producer drains the final release phases before the block exits.

The two-lane versions have independent barriers and no CTA-wide synchronization at tile boundaries. This permits one lane's epilogue to overlap the other lane's math. It does not guarantee temporal alternation on hardware; no tensor-core ordered-sequence scheduling or profiler overlap proof is claimed. The hybrid has four consumer groups; it is a custom composition, not a named CUTLASS schedule.

Persistent CTAs: grid=min(SM count, task batches); a CTA processes batch indices blockIdx.x + iteration*gridDim.x for its lifetime. Invalid raster padding tasks execute the barrier protocol but suppress global accesses and writes. Rows/columns outside the matrix are zero filled. K=0 runs the unchanged epilogue without producer transfers. M=0/N=0 are no-op calls.

Original kernel7 is preserved as original_snapshot.h and the parent kernel_7_changed.cuh is untouched. BM=BN=128, BK=8, TM=TN=8. K accumulation order, row-major NN layout, alpha/beta semantics, FP32 precision and output microtiles are retained. Scheduling necessarily changes consumer counts and per-thread ownership in Ping-Pong. No Tensor Cores, TF32, split-K or mixed precision are used.

## CUTLASS provenance and scope

The user's note and the efficient_gemm.html Hopper Warp Specialization section supply the design goals. Actual CUTLASS code reused: the GEMM-only IdentitySwizzle<4> implementation (cutlass_threadblock_swizzle.h), with its BSD-3-Clause license. Source commit and local adaptations are recorded in SOURCE_MANIFEST.json. CUDA's installed CCCL cuda::barrier implements synchronization. Warp specialization and persistent scheduling here are custom SIMT SM120 implementations, not a direct call to Hopper TMA/WGMMA kernels or a claim that these are CUTLASS Tensor Core GEMMs. Native SM120 CUTLASS Tensor Core paths would change kernel7's arithmetic; this controlled experiment preserves strict FP32 FMA.

Your note's expression `x & ((1<<log_tile)-1)` means `x % (1<<log_tile)` for nonnegative x, i.e. modulo the width W, not modulo log_tile.

## Use

```cpp
#include "kernel7_cooperative_pingpong_raster.cuh"
Kernel7CooperativePingPongRaster plan;
auto status = plan.initialize(); // once per selected GPU, before timing
// Check status and plan.blocks_per_sm > 0.
status = plan.run(M,N,K,alpha,A,B,beta,C); // optional final cudaStream_t
```

Plans cache SM count and resource checks; they do not allocate device buffers. Device selection must remain the same between initialize and run. Run is asynchronous, returns launch error status; callers check completion using normal CUDA synchronization. All four headers may be included together. ws_core.h and cutlass_threadblock_swizzle.h are required alongside the four .cuh entry headers.

## Build and run

CUDA 13.5 and x64 MSVC must be in PATH. Target is sm_120. Installed MSVC 14.52 needs -allow-unsupported-compiler; CCCL needs /Zc:preprocessor. Run build.ps1 then run.ps1. run.ps1 -Smoke runs correctness only under a separate prefix. The full run preserves every numerical failure in CSV; return code 2 means tolerance failures, 3 means modified-vs-kernel7 bit mismatches, 1 means runtime/setup failure.

## Test protocol

Full suite: all unique non-transposed DeepBench training dimensions from ../benchmark_data/gemm_problems.h plus the existing square/boundary cases, 118 total (77 unique DeepBench shapes). Transpose cases are excluded because kernel7 has only NN support. These are generated matrix values, not measured model workloads. Test data are deterministic hashes of indices (seed 11/29/47 for A/B/C), different from earlier experiments; all six paths receive identical data in this experiment.

For each shape and (alpha,beta)=(1,0),(-0.75,0.5),(0,1), compare every output with strict FP32 cuBLAS (0.002+0.0002*abs(reference)), check 32 deterministic samples with CPU double dot products, and compare every custom output bitwise with current kernel7. NaN/Inf fail. In CSV, bad_elements and bit_mismatches are the maximum count over the three modes; max_abs_error likewise. Kernel7's known K=500000 error may exceed the tolerance and is not fixed or hidden.

Timing: same process/input/allocation, 5 randomized interleaved rounds across original, four adaptations, and cuBLAS; 3 warmups per method per round, one pilot, 1..256 repeats targeting 5ms. CUDA events, median round time and min/max. Allocation, test-data generation, validation, host reference computation, plan initialization, and copies excluded. Output and inputs are reused (warm-buffer benchmark). GFLOP/s=2*M*N*K/(ms*1e6). Full rounds retained in full_rounds.csv. No locked clocks, isolated GPU, CUDA graphs or thermal controls; small differences are not statistical significance claims. All resource spills are reported, not hidden by fallback.

Compute Sanitizer memcheck and synccheck run the 9-shape smoke suite, including persistent multi-output loops and nonmultiples. Those checks do not cover the whole full suite. The full suite separately verifies all outputs and barrier progress. No timing is collected under sanitizer.
