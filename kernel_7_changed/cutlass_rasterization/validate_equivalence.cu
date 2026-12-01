#include <cuda_runtime.h>
#include <vector>
#include <iostream>
#include <cmath>
#include <random>
#include <cstring>
#include "../kernel_7_original_snapshot.cuh"
#include "../kernel_7_rasterized.cuh"
void ck(cudaError_t e){if(e!=cudaSuccess){std::cerr<<cudaGetErrorString(e);std::exit(1);}}
template<int W>void run(int M,int N,int K){size_t na=std::max(1,M*K),nb=std::max(1,N*K),nc=std::max(1,M*N);std::vector<float>a(na),b(nb),c(nc),got(nc),ref(nc); std::mt19937 rng(42);std::uniform_real_distribution<float> dist(-1,1);for(auto&x:a)x=dist(rng);for(auto&x:b)x=dist(rng);for(auto&x:c)x=dist(rng);float *da,*db,*dc;ck(cudaMalloc(&da,na*4));ck(cudaMalloc(&db,nb*4));ck(cudaMalloc(&dc,nc*4));ck(cudaMemcpy(da,a.data(),na*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(db,b.data(),nb*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(dc,c.data(),nc*4,cudaMemcpyHostToDevice));ck(launch_mysgemm_v7<128,128,8,8,8>(M,N,K,-.75f,da,db,.5f,dc));ck(cudaMemcpy(ref.data(),dc,nc*4,cudaMemcpyDeviceToHost));ck(cudaMemcpy(dc,c.data(),nc*4,cudaMemcpyHostToDevice));ck(launch_mysgemm_v7_rasterized<128,128,8,8,8,W>(M,N,K,-.75f,da,db,.5f,dc));ck(cudaDeviceSynchronize());ck(cudaMemcpy(got.data(),dc,nc*4,cudaMemcpyDeviceToHost));if(std::memcmp(ref.data(),got.data(),size_t(M)*N*4)!=0){std::cerr<<"Bit mismatch "<<M<<","<<N<<","<<K;std::exit(2);}cudaFree(da);cudaFree(db);cudaFree(dc);}
int main(){for(auto s:std::vector<std::vector<int>>{{1,1,0},{129,257,17},{257,769,33},{1025,1025,7},{0,17,31},{17,0,31},{512,8,500000},{1024,8,500000},{512,16,500000},{1024,16,500000},{2048,2048,2048}}){run<1>(s[0],s[1],s[2]);run<2>(s[0],s[1],s[2]);run<4>(s[0],s[1],s[2]);run<8>(s[0],s[1],s[2]);}std::cout<<"44 cases bitwise-identical to original PASS\n";}
