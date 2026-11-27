#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
// Four warps compute a 32x32 output tile; FP16 operands, FP32 accumulator.
__global__ void gemm11(int M,int N,int K,float alpha,const float* A,const float* B,float beta,float* C){
    using namespace nvcuda;
    __shared__ __align__(32) half sa[32*16],sb[16*32];
    __shared__ __align__(32) float out[32*32];
    int tid=threadIdx.x,warp=tid/32,r0=blockIdx.y*32,c0=blockIdx.x*32;
    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> af;
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
    wmma::fragment<wmma::accumulator,16,16,16,float> cf;
    wmma::fill_fragment(cf,0.f);
    for(int k0=0;k0<K;k0+=16){
        for(int p=tid;p<512;p+=128){int r=p/16,k=p%16;sa[p]=__float2half_rn(r0+r<M&&k0+k<K?A[size_t(r0+r)*K+k0+k]:0.f);}
        for(int p=tid;p<512;p+=128){int k=p/32,c=p%32;sb[p]=__float2half_rn(k0+k<K&&c0+c<N?B[size_t(k0+k)*N+c0+c]:0.f);}
        __syncthreads();
        wmma::load_matrix_sync(af,sa+(warp/2)*16*16,16);
        wmma::load_matrix_sync(bf,sb+(warp%2)*16,32);
        wmma::mma_sync(cf,af,bf,cf);
        __syncthreads();
    }
    wmma::store_matrix_sync(out+(warp/2)*16*32+(warp%2)*16,cf,32,wmma::mem_row_major);
    __syncthreads();
    for(int p=tid;p<1024;p+=128){int r=r0+p/32,c=c0+p%32;if(r<M&&c<N){size_t i=size_t(r)*N+c;C[i]=alpha*out[p]+(beta==0?0.f:beta*C[i]);}}
}
inline cudaError_t launch11(int M,int N,int K,float alpha,const float* A,const float* B,float beta,float* C){
    if(M<0||N<0||K<0)return cudaErrorInvalidValue;if(!M||!N)return cudaSuccess;
    gemm11<<<dim3((N+31)/32,(M+31)/32),128>>>(M,N,K,alpha,A,B,beta,C);return cudaGetLastError();
}
