# kernel13 入口

主要实现：cutlass_gemm13.cuh；测试驱动：benchmark_gemm.cu；说明及官方来源：REPORT.md。
本机cutlass/已包含完整官方源码。可分享源码包不重复打包整个库；在其他机器需要按cutlass_commit.txt恢复官方源码到cutlass/，再运行build_and_run.ps1。
编译仅依赖CUTLASS头文件、CUDA Toolkit和MSVC，不需要CMake。
