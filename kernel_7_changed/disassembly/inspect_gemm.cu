#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include "../kernel_7_changed.cuh"
void ck(cudaError_t e){if(e!=cudaSuccess){fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(e));exit(1);}}
void cb(cublasStatus_t e){if(e!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"cuBLAS: %d\n",int(e));exit(1);}}
__global__ void init(float* p,size_t n){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)p[i]=float(int(i%31)-15)/31.f;}
int main(int argc,char**argv){int M=argc>1?atoi(argv[1]):1024,N=argc>2?atoi(argv[2]):1024,K=argc>3?atoi(argv[3]):1024;if(M<=0||N<=0||K<=0)return 1;float *A,*B,*C,*R;ck(cudaMalloc(&A,size_t(M)*K*4));ck(cudaMalloc(&B,size_t(K)*N*4));ck(cudaMalloc(&C,size_t(M)*N*4));ck(cudaMalloc(&R,size_t(M)*N*4));init<<<(size_t(M)*K+255)/256,256>>>(A,size_t(M)*K);init<<<(size_t(K)*N+255)/256,256>>>(B,size_t(K)*N);ck(cudaDeviceSynchronize());cublasHandle_t h;cb(cublasCreate(&h));cb(cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH));float one=1,zero=0;
ck(launch_mysgemm_v7<128,128,8,8,8>(M,N,K,one,A,B,zero,C));ck(cudaDeviceSynchronize());
cb(cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&one,B,N,A,K,&zero,R,N));ck(cudaDeviceSynchronize());
printf("Completed kernel7 and strict FP32 cuBLAS: %dx%dx%d\n",M,N,K);cb(cublasDestroy(h));cudaFree(A);cudaFree(B);cudaFree(C);cudaFree(R);}
