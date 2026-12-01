#include "kernel7_cooperative.cuh"
#include "kernel7_pingpong.cuh"
#include "kernel7_cooperative_pingpong.cuh"
#include "kernel7_cooperative_pingpong_raster.cuh"
#include <iostream>
int main(){Kernel7Cooperative a;Kernel7PingPong b;Kernel7CooperativePingPong c;Kernel7CooperativePingPongRaster d;std::cout<<a.initialize()<<' '<<b.initialize()<<' '<<c.initialize()<<' '<<d.initialize()<<'\n';std::cout<<a.blocks_per_sm<<' '<<b.blocks_per_sm<<' '<<c.blocks_per_sm<<' '<<d.blocks_per_sm<<'\n';}
