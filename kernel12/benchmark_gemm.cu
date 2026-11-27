#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#ifdef REFERENCE9
#include "kernel9_reference.cuh"
#else
#include "kernel12.cuh"
#define workspace9 workspace12
#define launch9 launch12
#endif

#include "benchmark_data/gemm_problems.h"
#ifndef BENCH_BM
#define BENCH_BM 128
#define BENCH_BN 128
#define BENCH_BK 8
#define BENCH_TM 8
#define BENCH_TN 8
#endif
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void cb(cublasStatus_t e){if(e!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cuBLAS status "+std::to_string(e));}
struct Buffer{float* p=nullptr; Buffer(size_t n){ck(cudaMalloc(&p,std::max(size_t(1),n)*sizeof(float)));} ~Buffer(){cudaFree(p);} };
struct Events{cudaEvent_t a,b; Events(){ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));} ~Events(){cudaEventDestroy(a);cudaEventDestroy(b);} };
template<class F> double timing(F f){Events e;for(int i=0;i<5;++i)f();ck(cudaDeviceSynchronize());auto batch=[&](int n){ck(cudaEventRecord(e.a));for(int i=0;i<n;++i)f();ck(cudaEventRecord(e.b));ck(cudaEventSynchronize(e.b));float ms;ck(cudaEventElapsedTime(&ms,e.a,e.b));return double(ms)/n;};double pilot=batch(3);int n=std::min(2000,std::max(3,int(20.0/std::max(pilot,0.001))));std::vector<double> v;for(int i=0;i<5;++i)v.push_back(batch(n));std::sort(v.begin(),v.end());return v[2];}
#include <functional>
#include "frozen_plan.h"
struct Case{int m,n,k;std::string group;};
int main(int argc,char** argv){try{
 bool all=false;std::string output="benchmark_results.csv";for(int i=1;i<argc;++i){std::string s=argv[i];if(s=="--deepbench-all")all=true;else if(s=="--csv"&&i+1<argc)output=argv[++i];else throw std::runtime_error("Usage: benchmark_gemm.exe [--deepbench-all] [--csv path]");}
 cudaDeviceProp prop;ck(cudaGetDeviceProperties(&prop,0));cublasHandle_t h;cb(cublasCreate(&h));cb(cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH));int ver;cb(cublasGetVersion(h,&ver));std::cout<<"GPU: "<<prop.name<<"; cuBLAS "<<ver<<"; strict FP32; methods study; frozen shape plan; legacy macros: "<<BENCH_BM<<","<<BENCH_BN<<","<<BENCH_BK<<","<<BENCH_TM<<","<<BENCH_TN<<"\n";
 std::vector<Case> cases;std::set<std::tuple<int,int,int>> seen;auto add=[&](int m,int n,int k,std::string g){if(seen.emplace(m,n,k).second)cases.push_back({m,n,k,g});};
 for(int n:{1,2,7,16,31,32,63,64,127,128,129,255,256,257,511,512,513,1024,1025,2048,2049,4096})add(n,n,n,"square");
 for(auto t:std::vector<std::tuple<int,int,int>>{{1,1024,257},{1024,1,257},{17,4097,33},{4097,17,33},{63,65,7},{127,129,9},{129,127,15},{128,128,17},{255,257,31},{257,255,33},{1000,1000,1000},{1023,1025,1027},{2048,128,512},{128,2048,512},{256,256,4096},{1024,1024,1},{1024,1024,0},{0,17,31},{17,0,31}})add(std::get<0>(t),std::get<1>(t),std::get<2>(t),"edge_rect");
 int selected=0;for(auto t:training_set){if(std::get<3>(t)||std::get<4>(t))continue;if(all||selected<12){add(std::get<0>(t),std::get<1>(t),std::get<2>(t),"deepbench_nn");++selected;}}
 std::mt19937 rng(20261125);std::uniform_real_distribution<float> dist(-1,1);std::ofstream csv(output);if(!csv)throw std::runtime_error("Cannot open CSV");csv<<"group,M,N,K,custom_ms,cublas_ms,custom_GFLOPS,cublas_GFLOPS,custom_over_cublas,max_abs_error,max_scaled_error,validation\n";int failures=0;int case_index=0;
 if(std::getenv("METHOD_SMOKE"))cases={{1,1,0,"smoke"},{65,33,31,"smoke"},{129,257,35,"smoke"},{512,8,500000,"smoke"},{256,256,4096,"smoke"}}; for(auto t:cases){int M=t.m,N=t.n,K=t.k;size_t na=size_t(M)*K,nb=size_t(K)*N,nc=size_t(M)*N;std::vector<float>a(na),b(nb),initial(nc),ref(nc),got(nc);for(auto&x:a)x=dist(rng);for(auto&x:b)x=dist(rng);for(auto&x:initial)x=dist(rng);size_t nw=(M>0&&N>0)?workspace9(M,N,K):0; Buffer da(na),db(nb),dc(nc),dr(nc),workspace(nw);ck(cudaMemcpy(da.p,a.data(),na*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(db.p,b.data(),nb*4,cudaMemcpyHostToDevice));
 int chosen=0, chunk=K>0?K:1; choose_frozen(M,N,K,chosen,chunk); auto custom=[&](float alpha,float beta){ck(launch9(chosen,chunk,M,N,K,alpha,da.p,db.p,beta,dc.p,workspace.p));};
 // Row-major C=A*B is column-major C^T=B^T*A^T (operands reversed).
 auto blas=[&](float alpha,float beta){if(M&&N)cb(cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&alpha,db.p,std::max(1,N),da.p,std::max(1,K),&beta,dr.p,std::max(1,N)));};
 bool pass=true;double maxabs=0,maxscaled=0;for(int mode=0;mode<3;++mode){float alpha=mode==0?1.f:(mode==1?-.75f:0.f),beta=mode==0?0.f:(mode==1?.5f:1.f);ck(cudaMemcpy(dc.p,initial.data(),nc*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(dr.p,initial.data(),nc*4,cudaMemcpyHostToDevice));custom(alpha,beta);blas(alpha,beta);ck(cudaDeviceSynchronize());ck(cudaMemcpy(got.data(),dc.p,nc*4,cudaMemcpyDeviceToHost));ck(cudaMemcpy(ref.data(),dr.p,nc*4,cudaMemcpyDeviceToHost));for(size_t i=0;i<nc;++i){double err=std::abs(double(got[i])-ref[i]);double scaled=err/(0.002+0.0002*std::abs(ref[i]));maxabs=std::max(maxabs,err);maxscaled=std::max(maxscaled,scaled);if(!std::isfinite(got[i])||!std::isfinite(ref[i])||scaled>1)pass=false;}
 // Independent double-precision CPU oracle: all small outputs, otherwise 32 samples.
 size_t checks=(nc<=4096&&K<=512)?nc:std::min(nc,size_t(32));for(size_t q=0;q<checks;++q){size_t idx=checks==nc?q:(q*2654435761ULL+17)%nc;size_t row=idx/N,col=idx%N;double sum=0;for(int k=0;k<K;++k)sum+=double(a[row*K+k])*b[size_t(k)*N+col];double expected=double(alpha)*sum+double(beta)*initial[idx];double tol=.002+.0002*std::abs(expected);if(std::abs(got[idx]-expected)>tol||std::abs(ref[idx]-expected)>tol)pass=false;}}
 double mc=0,mb=0;if(M&&N&&!std::getenv("METHOD_SMOKE")){if((case_index++)%2){mb=timing([&]{blas(1,0);});mc=timing([&]{custom(1,0);});}else{mc=timing([&]{custom(1,0);});mb=timing([&]{blas(1,0);});}}double flops=2.*M*N*K/1e6,gc=mc?flops/mc:0,gb=mb?flops/mb:0,ratio=gb?gc/gb:0;csv<<t.group<<","<<M<<","<<N<<","<<K<<","<<std::setprecision(10)<<mc<<","<<mb<<","<<gc<<","<<gb<<","<<ratio<<","<<maxabs<<","<<maxscaled<<","<<(pass?"PASS":"FAIL")<<"\n";csv.flush();std::cout<<M<<"x"<<N<<"x"<<K<<" custom="<<gc<<" cuBLAS="<<gb<<" GFLOPS ratio="<<ratio<<" "<<(pass?"PASS":"FAIL")<<std::endl;if(!pass)++failures;
 }cb(cublasDestroy(h));std::cout<<"Cases="<<cases.size()<<" failures="<<failures<<std::endl;return failures?2:0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}







