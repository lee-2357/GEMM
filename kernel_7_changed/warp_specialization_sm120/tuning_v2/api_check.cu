#include "../kernel7_cooperative.cuh"
#include "../kernel7_pingpong.cuh"
#include "../kernel7_cooperative_pingpong.cuh"
#include "../kernel7_cooperative_pingpong_raster.cuh"
#include <iostream>
int main(){Kernel7Cooperative a;Kernel7PingPong b;Kernel7CooperativePingPong c;Kernel7CooperativePingPongRaster d;auto x=a.initialize();auto y=b.initialize();auto z=c.initialize();auto w=d.initialize();std::cout<<"Public header initialization: "<<x<<' '<<y<<' '<<z<<' '<<w<<'\n';return x||y||z||w;}
