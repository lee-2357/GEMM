# Question
- Epilogue has mentioned 

    The mapping of logical elements in the output tile to each thread is chosen to maximize performance of the matrix multiply computation but does not result in efficient, coalesced loads and stores to global memory.

    (this means: when compute in threadblock, warp, thread, level, the entries are not in stripe)

- shared-memory tile 双缓冲 + warp/register fragment 双缓冲 最直接对应的实现。这个是怎么通过代码来实现的

# Notes
## Threadblock Rasterization
is a GPU scheduling and mapping() technique
- Mapping（映射关系）： 指物理执行单元（硬件按顺序发射的 blockIdx）与逻辑任务单元（输出矩阵 $C$ 上的坐标 (tile_m, tile_n)）之间的对应规则。
- Partition（逻辑切分 / 划分块）： 指把输出矩阵 $C$ 按照 CtaTileM × CtaTileN 的大小切分成网格后，得到的每一个输出子块（Output Tile）一个output tile由一个thread block计算。