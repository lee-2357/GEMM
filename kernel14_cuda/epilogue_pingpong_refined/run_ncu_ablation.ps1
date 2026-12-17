# Run this script in an Administrator PowerShell (or after enabling NVIDIA Developer GPU Performance Counters)
# to collect hardware Nsight Compute (ncu) metrics for all 5 ablation variants on 4096x4096x4096.
$ErrorActionPreference = "Stop"
$dir = $PSScriptRoot
$exe = Join-Path $dir "ablation_bench.exe"

$metrics = @(
    "gpu__time_duration.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
    "smsp__sass_inst_executed_op_global_ld.sum",
    "smsp__sass_inst_executed_op_global_st.sum",
    "smsp__sass_inst_executed_op_shared_ld.sum",
    "smsp__sass_inst_executed_op_shared_st.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum"
) -join ","

foreach ($v in @("baseline", "no_interleave", "no_lane_map", "no_a_pad", "no_vec")) {
    Write-Host "=== Nsight Compute: $v (4096x4096x4096) ==="
    & ncu --metrics $metrics --csv --log-file (Join-Path $dir "ncu_$v.csv") $exe --single $v --m 4096 --n 4096 --k 4096
}
