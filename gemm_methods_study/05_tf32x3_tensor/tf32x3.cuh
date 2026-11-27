#pragma once
#include <mma.h>
// Approximate FP32 product as Ah*Bh + Ah*Bl + Al*Bh; omit Al*Bl.
__global__ void tf32x3(int M,int N,int K,float alpha,const float* A,const float* B,float beta,float* C){
 using namespace nvcuda;
 __shared__ __align__(32) float ah[64*8],al[64*8],bh[8*64],bl[8*64],out[64*64];
 int tid=threadIdx.x,w=tid/32,r0=blockIdx.y*64,c0=blockIdx.x*64;
 wmma::fragment<wmma::matrix_a,16,16,8,wmma::precision::tf32,wmma::row_major> a0,a1;
 wmma::fragment<wmma::matrix_b,16,16,8,wmma::precision::tf32,wmma::row_major> b0[2],b1[2];
 wmma::fragment<wmma::accumulator,16,16,8,float> acc[2];
 for(int j=0;j<2;++j)wmma::fill_fragment(acc[j],0);
 for(int k0=0;k0<K;k0+=8){
  for(int p=tid;p<512;p+=256){int r=p/8,k=p%8;float v=r0+r<M&&k0+k<K?A[size_t(r0+r)*K+k0+k]:0;float h=wmma::__float_to_tf32(v);ah[p]=h;al[p]=wmma::__float_to_tf32(v-h);}
  for(int p=tid;p<512;p+=256){int k=p/64,c=p%64;float v=k0+k<K&&c0+c<N?B[size_t(k0+k)*N+c0+c]:0;float h=wmma::__float_to_tf32(v);bh[p]=h;bl[p]=wmma::__float_to_tf32(v-h);}
  __syncthreads();
  wmma::load_matrix_sync(a0,ah+(w/2)*16*8,8);wmma::load_matrix_sync(a1,al+(w/2)*16*8,8);
  #pragma unroll
  for(int j=0;j<2;++j){int col=(w%2)*32+j*16;wmma::load_matrix_sync(b0[j],bh+col,64);wmma::load_matrix_sync(b1[j],bl+col,64);wmma::mma_sync(acc[j],a0,b1[j],acc[j]);wmma::mma_sync(acc[j],a1,b0[j],acc[j]);wmma::mma_sync(acc[j],a0,b0[j],acc[j]);}
  __syncthreads();
 }
 for(int j=0;j<2;++j)wmma::store_matrix_sync(out+(w/2)*16*64+(w%2)*32+j*16,acc[j],64,wmma::mem_row_major);
 __syncthreads();for(int p=tid;p<4096;p+=256){int r=r0+p/64,c=c0+p%64;if(r<M&&c<N){size_t i=size_t(r)*N+c;C[i]=alpha*out[p]+(beta==0?0.f:beta*C[i]);}}
}
inline cudaError_t launch_tensor(int M,int N,int K,float alpha,const float* A,const float* B,float beta,float* C){if(!M||!N)return cudaSuccess;tf32x3<<<dim3((N+63)/64,(M+63)/64),256>>>(M,N,K,alpha,A,B,beta,C);return cudaGetLastError();}

