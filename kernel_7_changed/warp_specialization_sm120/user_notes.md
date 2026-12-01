## Hierarchical Structure
![[Screenshot 2026-11-30 at 22.03.23.png]]
which means to make the block GEMM into more level blocks, which include: thread Block; warp tile(if we use the Tensor core, we just need to consider there); thread tile and epilogue tile

## Pipelining
there are 2-level strategy to overlap data transmit:
- **Threadblock-scoped shared memory tiles:** 
	two tiles are allocated in shared memory. One is used to load data for the current matrix operation, while the other tile is used to buffer data loaded from global memory for the next mainloop iteration.
- **Warp-scoped matrix fragments:**
	two fragments are allocated within registers. One fragment is passed to CUDA and TensorCores during the current matrix computation, while the other is used to receive shared memory fetch returns for the next warp-level matrix operation.
## Threadblock Rasterization
To maximize reuse of data held in the last level cache(L2 cache); 
is a method of re-mapping the grid mapping, which can increase the data use in L2 cache;
for a specific block(the grid is *2D*) , tile_m, and tile_n is calculated what idx of x and y, the specific block should calculate.
```
tile_m = blockIdx.x >> log_tile // blockIdx.x/W, W = 2 ^ log_tile
tile_n = blockIdx.y*W+(blockIdx.x &(1<<log_tile) -1) // x&(1<<log_tile)-1 means x % log_tile
```
![[Pasted image 20261201094354.png]]

## Hopper Warp Specialization
for the Hopper and Blackwell the warp group has been divided into *producer warp group* and *consumer warp group*, which is called: ***Warp-Specialized*** 
- **Warp-Specialized Persistent Cooperative kernel design**
- **Warp-Specialized Persistent Ping-Pong kernel design**


**Resources**: https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html#optimizations