# RTX 5060 kernel7 warp-specialization experiment

Run date: 2026-12-01. All four requested .cuh variants were implemented and tested locally on the RTX 5060 Laptop (SM120). Original kernel7 remains unchanged.

## Outcome

**These adaptations are experiments, not performance improvements over kernel7 on this GPU.** The measurements below are obtained from the actual four implementations, without fallback to kernel7 or another algorithm. Producer/consumer barriers and the larger CTA/register footprint cost more than they save for this scalar FP32 kernel. Tensor Core Hopper performance claims do not transfer to this experiment.

## Four requested variants

|Header|Implementation|
|---|---|
|kernel7_cooperative.cuh|Persistent CTA: one 32-thread producer, two 128-thread consumers cooperate on M halves of one 128x128 tile|
|kernel7_pingpong.cuh|Persistent CTA: one producer, two independent 128-thread consumers compute different output tiles; each owns two kernel7 microtiles|
|kernel7_cooperative_pingpong.cuh|Custom hybrid: two output lanes, each with two cooperative 128-thread consumer groups|
|kernel7_cooperative_pingpong_raster.cuh|Same custom hybrid, task order follows CUTLASS IdentitySwizzle<4>|

All four depend on ws_core.h and cutlass_threadblock_swizzle.h. They preserve row-major NN FP32 FMA, BM/BN/BK=128/128/8, 8x8 microtiles, increasing K accumulation, and alpha/beta semantics. The grid is persistent, limited to one CTA per SM. CUDA block-scope phase barriers manage filled/empty double buffers independently per output lane. Consumers have no global A/B loads; producer has no GEMM arithmetic.

The hybrid is explicitly a custom composition; CUTLASS describes Cooperative and Ping-Pong as different schedules. Here the hybrid cooperates within each tile and permits different tiles to overlap epilogue/math across independent lanes. Hardware overlap was not profiled or guaranteed. Producer scheduling is ordered lane 0 then lane 1 for each K stage.

## Aggregate performance

Geometric means use only common PASS cases with M,N,K > 0. A speed ratio below 1 means slower. DeepBench includes only unique NN training shapes supported by kernel7. All six methods execute on the same input in five randomized interleaved rounds.

|Set|Method|Valid cases|Speed vs kernel7|Speed vs cuBLAS|
|---|---|---:|---:|---:|
|all|kernel7|111|1.0000x|0.5284x|
|all|cooperative|111|0.3158x|0.1669x|
|all|pingpong|111|0.2395x|0.1265x|
|all|cooperative_pingpong|111|0.2297x|0.1214x|
|all|cooperative_pingpong_raster|111|0.2399x|0.1268x|
|all|cublas|111|1.8924x|1.0000x|
|deepbench_nn|kernel7|73|1.0000x|0.4554x|
|deepbench_nn|cooperative|73|0.2521x|0.1148x|
|deepbench_nn|pingpong|73|0.2032x|0.0925x|
|deepbench_nn|cooperative_pingpong|73|0.1958x|0.0892x|
|deepbench_nn|cooperative_pingpong_raster|73|0.2101x|0.0957x|
|deepbench_nn|cublas|73|2.1958x|1.0000x|

## Representative per-shape throughput

GFLOP/s, same-round median protocol.

|M x N x K|kernel7|Cooperative|Ping-Pong|Hybrid|Hybrid + raster|cuBLAS|
|---|---:|---:|---:|---:|---:|---:|
|1024 x 1024 x 1024|5138.3|1692.7|1076.1|1167.7|1184.8|9549.6|
|4096 x 4096 x 4096|5954.5|1049.1|1066.4|1042.2|1065.9|9636.7|
|1760 x 7000 x 1760|5791.9|1220.6|1142.9|1103.8|1188.1|10887.4|
|5124 x 9124 x 1760|5561.7|1216.6|1130.9|1094.7|1283.8|10259.7|
|2048 x 128 x 512|3090.7|1189.6|604.9|567.4|573.7|7069.3|

## Correctness

|Method|PASS / 118|Maximum modified-vs-original bit mismatches|
|---|---:|---:|
|kernel7|114/118|0|
|cooperative|114/118|0|
|pingpong|114/118|0|
|cooperative_pingpong|114/118|0|
|cooperative_pingpong_raster|114/118|0|
|cublas|118/118|N/A: independent cuBLAS accumulation|

Original and modified kernels are checked against strict FP32 cuBLAS at every output for (alpha,beta)=(1,0),(-0.75,0.5),(0,1), using the original 0.002+0.0002*abs(reference) tolerance. Thirty-two output samples per shape are independently checked using CPU double dot products. All four modified kernels are also compared bit-for-bit against current kernel7 across all three modes; this separates scheduling regressions from original long-K FP32 accumulation error.

Known K=500000 tolerance failures are retained, not hidden by relaxed thresholds. The generated deterministic data differ from earlier experiments, so failure counts must be read from this run rather than copied from earlier reports. Input A/B/C use index-hash seeds 11/29/47.

Smoke coverage: 9 shapes, including K=0, K=1, odd dimensions, padding, multiple persistent output iterations, and M/N=0. Memcheck and synccheck both report 0 errors. These sanitizer checks cover the smoke suite, not every full DeepBench shape.

## Resource cost and limitations

|Variant|Threads/CTA|Registers/thread (compiler)|Shared memory|Spill stores / loads (compiler bytes)|
|---|---:|---:|---:|---:|
|Cooperative|288|127|16416 B|0 / 0|
|Ping-Pong|288|168|32832 B|360 / 436|
|Hybrid|544|96|32832 B|140 / 204|
|Hybrid + raster|544|96|32832 B|132 / 192|

See build.log for actual compiler output. launch_bounds is required to fit the two-lane variants into the register budget; resulting spills are material and are included in the timings. All four support one resident CTA per SM for this build. Timings do not include occupancy/device queries because plan.initialize() runs before the benchmark. Resource costs suggest why the variants are slower; no profiler attribution of precise stall costs is claimed.

This uses the CUTLASS design ideas through a custom SM120 SIMT implementation and CUDA CCCL phase barriers, rather than trying to run Hopper-only WGMMA. Actual reused CUTLASS code is the locally vendored GEMM-only IdentitySwizzle<4>, with BSD-3-Clause notice and fixed upstream commit recorded in SOURCE_MANIFEST.json. No Tensor Cores, mixed precision, TF32, TMA or native CUTLASS Tensor Core GEMM were used; those would change the controlled FP32 kernel7 comparison.

## Files and reproduction

Project: F:\workplaces\cuda_workplace\gemm\kernel_7_changed\warp_specialization_sm120

- Four .cuh entry headers plus ws_core.h and cutlass_threadblock_swizzle.h: implementations.
- benchmark.cu / benchmark.exe: all-six-method same-process runner.
- full_results.csv: all 708 shape/method rows, error counts, CPU sample status, throughput, speed ratios.
- full_rounds.csv: all five interleaved round times.
- summary.csv: aggregate results; make_report.py regenerates summary/report.
- full.log, full_environment.txt, build.log, memcheck.log, synccheck.log: recorded evidence.
- original_snapshot.h, user_notes.md, SOURCE_MANIFEST.json: baseline and provenance.

Run build.ps1, then run.ps1 in an x64 MSVC/CUDA PowerShell. CUDA 13.5, sm_120, /Zc:preprocessor; local newer MSVC uses allow-unsupported-compiler. Smoke-only: run.ps1 -Smoke. Exact use example and scheduler/barrier details are in README.md.

Timing: CUDA events, three warmups, one pilot, 1..256 repeats targeting 5 ms per method/round, five randomized interleaved rounds; report median and min/max across rounds. For slow kernels one launch exceeds the target and is still fully timed. GFLOP/s=2*M*N*K/(ms*1e6). Includes kernel scheduling/barriers/epilogue, excludes allocation, initialization, validation and transfers. Windows WDDM laptop clocks/power not locked; no statistical significance claims for small differences.

[CUTLASS Efficient GEMM — Hopper Warp Specialization](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html#hopper-warp-specialization)
