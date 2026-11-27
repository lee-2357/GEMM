# GEMM benchmark usage

Files in this folder:
- benchmark_gemm.cu: benchmark driver, includes your unchanged kernel_7_changed.cuh.
- benchmark_data/gemm_problems.h and LICENSE.DeepBench: downloaded upstream DeepBench dimensions and license.
- benchmark_results.csv: per-case results.
- benchmark_run.log: device details and console output.

Build on this machine (CUDA and MSVC available in PATH):

    nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler /utf-8 benchmark_gemm.cu -lcublas -o benchmark_gemm.exe

Run default suite:

    .\benchmark_gemm.exe --csv benchmark_results.csv

Run all unique non-transposed DeepBench training shapes plus custom cases (the recorded run uses this):

    .\benchmark_gemm.exe --deepbench-all --csv benchmark_results.csv

For another GPU, replace sm_120 with the appropriate architecture. Defaults are BM=128, BN=128, BK=8, TM=8, TN=8. Override all five with -DBENCH_BM=... etc. No tile tuning was performed. This compares one concrete instantiation of your template, not all possible instantiations.

Method: row-major FP32 A[M,K], B[K,N], C[M,N]; cuBLAS uses reversed operands for column-major equivalence. CUBLAS_PEDANTIC_MATH prevents reduced-precision TF32/Tensor Core comparison. Performance uses alpha=1, beta=0; 2*M*N*K operations, divided by event time. Five warm-up calls, adaptive 3..2000 repeats targeting 20 ms per batch, five batches, median time. Both paths use the default stream; measurement order alternates by case. Allocation, copies, random generation and correctness checking are excluded. This is a repeated-buffer/warm-cache benchmark; CUDA graph replay is not used. Very small matrices include launch/submission overhead. Zero-output shapes are correctness-only; K=0 has zero counted FLOPs. No clocks were locked; laptop power/temperature and other GPU applications can affect the result.

Validation: seeded uniform random inputs in [-1,1]. Three (alpha,beta) combinations: (1,0), (-0.75,0.5), (0,1), with original C restored before each call. All output elements are compared to strict FP32 cuBLAS with tolerance 0.002+0.0002*abs(reference); NaN/Inf fail. Independent double CPU oracle checks every output for small cases (M*N<=4096 and K<=512), otherwise 32 deterministic samples. This checks numerical results, not out-of-bounds memory access; Compute Sanitizer was not run. CSV max_abs_error and max_scaled_error describe custom-vs-cuBLAS across all three modes. PASS also requires the CPU samples to pass. Program returns 2 for correctness failure and 1 for runtime/setup failure.

The full DeepBench header is retained; only unique NN training dimensions are used because your kernel has no transpose interface. These are shape benchmarks with generated data, not downloaded matrix values. Other cases cover squares, thin/wide matrices, tile boundaries, nonmultiples of BM/BN/BK and zero dimensions.

Source: https://github.com/baidu-research/DeepBench/blob/master/code/kernels/gemm_problems.h
Download date: 2026-11-25. The upstream master URL is mutable; the downloaded local copy preserves the dimensions used here.

