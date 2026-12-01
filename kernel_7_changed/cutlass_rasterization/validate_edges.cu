#include <cuda_runtime.h>
#include <vector>
#include <iostream>
#include <cmath>
#include "../kernel_7_original_snapshot.cuh"
#include "../kernel_7_rasterized.cuh"
void ck(cudaError_t e){if(e!=cudaSuccess){std::cerr<<cudaGetErrorString(e);std::exit(1);}}
template<int W>void run(int M,int N,int K){size_t na=std::max(1,M*K),nb=std::max(1,N*K),nc=std::max(1,M*N);std::vector<float>a(na,.25f),b(nb,-.5f),c(nc,.75f),got(nc);float *da,*db,*dc;ck(cudaMalloc(&da,na*4));ck(cudaMalloc(&db,nb*4));ck(cudaMalloc(&dc,nc*4));ck(cudaMemcpy(da,a.data(),na*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(db,b.data(),nb*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(dc,c.data(),nc*4,cudaMemcpyHostToDevice));ck(launch_mysgemm_v7_rasterized<128,128,8,8,8,W>(M,N,K,-.75f,da,db,.5f,dc));ck(cudaDeviceSynchronize());ck(cudaMemcpy(got.data(),dc,nc*4,cudaMemcpyDeviceToHost));for(int i=0;i<M*N;i++)if(std::abs(got[i]-(.09375f*K+.375f))>1e-5f)std::exit(2);cudaFree(da);cudaFree(db);cudaFree(dc);}
int main(){for(auto s:std::vector<std::vector<int>>{{1,1,0},{129,257,17},{257,769,33},{1025,1025,7},{0,17,31},{17,0,31}}){run<1>(s[0],s[1],s[2]);run<2>(s[0],s[1],s[2]);run<4>(s[0],s[1],s[2]);run<8>(s[0],s[1],s[2]);}std::cout<<"24 edge/width cases PASS\n";}
