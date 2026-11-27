# 04_async_and_register

方法说明与完整对比见上一级 EXPERIMENT_REPORT.md；官方调查见 ../../GEMM_OFFICIAL_OPTIMIZATION_SURVEY.md。

原始结果：benchmark_results.csv；日志：benchmark_run.log。
重编译使用上一级 build_and_run.ps1（默认只编译；-Run 重新运行并覆盖结果）。必须在本目录运行生成的程序，以读取冻结计划。

本目录源码包含共享候选框架，是否启用异步/寄存器流水线取决于编译参数，不能仅凭文件名推断。参数已记录在上级脚本。
