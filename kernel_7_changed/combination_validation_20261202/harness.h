#include "../warp_specialization_sm120/tuning_v2/kernel7_cooperative.cuh"
#include "../warp_specialization_sm120/tuning_v2/kernel7_pingpong.cuh"
#include "../warp_specialization_sm120/tuning_v2/kernel7_cooperative_pingpong.cuh"
#include "../warp_specialization_sm120/tuning_v2/kernel7_cooperative_pingpong_raster.cuh"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include "../kernel_7_changed.cuh"




#include "../benchmark_data/gemm_problems.h"
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void cb(cublasStatus_t e){if(e!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cuBLAS status="+std::to_string(e));}
struct Buf{float*p=nullptr;Buf(size_t n){ck(cudaMalloc(&p,std::max(size_t(1),n)*4));}~Buf(){cudaFree(p);}};
__host__ __device__ float value(size_t i,unsigned seed){unsigned x=unsigned(i)^seed;x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;return float(int(x&0xffff)-32768)/32768.f;}
__global__ void fill(float*p,size_t n,unsigned seed){for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)p[i]=value(i,seed);}
struct Stats{unsigned bad,bits,maxerr;};
__global__ void compare(const float*c,const float*r,const float*o,size_t n,Stats*s){for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x){float e=fabsf(c[i]-r[i]);if(!isfinite(c[i])||!isfinite(r[i])||e>.002f+.0002f*fabsf(r[i]))atomicAdd(&s->bad,1);if(__float_as_uint(c[i])!=__float_as_uint(o[i]))atomicAdd(&s->bits,1);atomicMax(&s->maxerr,__float_as_uint(e));}}
struct Events{cudaEvent_t a,b;Events(){ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));}~Events(){cudaEventDestroy(a);cudaEventDestroy(b);}double batch(std::function<void()>f,int n){ck(cudaEventRecord(a));for(int i=0;i<n;i++)f();ck(cudaEventRecord(b));ck(cudaEventSynchronize(b));float ms;ck(cudaEventElapsedTime(&ms,a,b));return ms/n;}};
struct Case{int m,n,k;std::string group;};
int saved_main(int argc,char**argv){try{
 bool smoke=false,checkOnly=false;std::string prefix="full";for(int i=1;i<argc;i++){std::string s=argv[i];if(s=="--smoke")smoke=true;else if(s=="--check-only")checkOnly=true;else if(s=="--prefix"&&i+1<argc)prefix=argv[++i];else throw std::runtime_error("Usage: benchmark.exe [--smoke] [--check-only] [--prefix name]");}
 Kernel7Cooperative coop;Kernel7PingPong ping;Kernel7CooperativePingPong hybrid;Kernel7CooperativePingPongRaster raster;
 ck(coop.initialize());ck(ping.initialize());ck(hybrid.initialize());ck(raster.initialize());
 if(!coop.blocks_per_sm||!ping.blocks_per_sm||!hybrid.blocks_per_sm||!raster.blocks_per_sm)throw std::runtime_error("A kernel exceeds launch resources");
 cudaDeviceProp prop;ck(cudaGetDeviceProperties(&prop,0));cublasHandle_t h;cb(cublasCreate(&h));cb(cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH));int ver;cb(cublasGetVersion(h,&ver));
 std::ofstream env(prefix+"_environment.txt");env<<"GPU="<<prop.name<<"\nCC="<<prop.major<<'.'<<prop.minor<<"\nSMs="<<prop.multiProcessorCount<<"\ncuBLAS="<<ver<<"\nPrecision=strict FP32, no TF32/Tensor Core\nCTA residency="<<coop.blocks_per_sm<<','<<ping.blocks_per_sm<<','<<hybrid.blocks_per_sm<<','<<raster.blocks_per_sm<<"\nPersistent grid=min(SM count, output task batches)\n";
 std::vector<Case> cases;std::set<std::tuple<int,int,int>> seen;auto add=[&](int m,int n,int k,std::string group){if(seen.emplace(m,n,k).second)cases.push_back({m,n,k,group});};
 if(smoke){for(auto t:std::vector<std::tuple<int,int,int>>{{1,1,0},{17,19,1},{129,257,17},{257,769,33},{1025,1025,7},{2048,2048,17},{1024,1024,0},{0,17,31},{17,0,31}})add(std::get<0>(t),std::get<1>(t),std::get<2>(t),"smoke");}
 else {
   for(int n:{1,2,7,16,31,32,63,64,127,128,129,255,256,257,511,512,513,1024,1025,2048,2049,4096})add(n,n,n,"square");
   for(auto t:std::vector<std::tuple<int,int,int>>{{1,1024,257},{1024,1,257},{17,4097,33},{4097,17,33},{63,65,7},{127,129,9},{129,127,15},{128,128,17},{255,257,31},{257,255,33},{1000,1000,1000},{1023,1025,1027},{2048,128,512},{128,2048,512},{256,256,4096},{1024,1024,1},{1024,1024,0},{0,17,31},{17,0,31}})add(std::get<0>(t),std::get<1>(t),std::get<2>(t),"edge_rect");
   for(auto t:training_set)if(!std::get<3>(t)&&!std::get<4>(t))add(std::get<0>(t),std::get<1>(t),std::get<2>(t),"deepbench_nn");
 }
 const char* names[]={"kernel7","cooperative","pingpong","cooperative_pingpong","cooperative_pingpong_raster","cublas"};
 std::ofstream csv(prefix+"_results.csv"),rounds(prefix+"_rounds.csv"),policies(prefix+"_policies.csv");policies<<"M,N,K,cooperative,pingpong,hybrid,raster\n";csv<<"group,M,N,K,method,median_ms,min_ms,max_ms,GFLOPS,speedup_vs_kernel7,speedup_vs_cublas,max_abs_error,bad_elements_vs_cublas,max_bit_mismatches_vs_kernel7,cpu_sample_pass,validation\n";rounds<<"M,N,K,method,round,ms\n";
 Events events;std::mt19937 rng(20261201);int failures=0,bitFailures=0;
 for(auto s:cases){int M=s.m,N=s.n,K=s.k;policies<<M<<','<<N<<','<<K<<','<<coop.config(M,N,K)<<','<<ping.config(M,N,K)<<','<<hybrid.config(M,N,K)<<','<<raster.config(M,N,K)<<'\n';size_t na=size_t(M)*K,nb=size_t(K)*N,nc=size_t(M)*N;Buf a(na),b(nb),c(nc),ref(nc),original(nc);Stats*stats;ck(cudaMalloc(&stats,sizeof(Stats)));
 auto init=[&](float*p,size_t n,unsigned seed){if(n){fill<<<1024,256>>>(p,n,seed);ck(cudaGetLastError());}};init(a.p,na,11);init(b.p,nb,29);
 auto run=[&](int method,float alpha,float beta){switch(method){case 0:ck(launch_mysgemm_v7<128,128,8,8,8>(M,N,K,alpha,a.p,b.p,beta,c.p));break;case 1:ck(coop.run(M,N,K,alpha,a.p,b.p,beta,c.p));break;case 2:ck(ping.run(M,N,K,alpha,a.p,b.p,beta,c.p));break;case 3:ck(hybrid.run(M,N,K,alpha,a.p,b.p,beta,c.p));break;case 4:ck(raster.run(M,N,K,alpha,a.p,b.p,beta,c.p));break;default:if(M&&N)cb(cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&alpha,b.p,std::max(1,N),a.p,std::max(1,K),&beta,c.p,std::max(1,N)));}};
 std::array<unsigned,6> bad{},bits{};std::array<double,6> errors{};std::array<bool,6> cpu;cpu.fill(true);
 size_t nsamples=std::min(nc,size_t(32));std::vector<size_t> indexes;std::vector<double> sums;
 for(size_t q=0;q<nsamples;q++){size_t idx=(q*2654435761ULL+17)%nc;indexes.push_back(idx);size_t row=idx/N,col=idx%N;double sum=0;for(int k=0;k<K;k++)sum+=double(value(row*K+k,11))*value(size_t(k)*N+col,29);sums.push_back(sum);}
 for(int mode=0;mode<3;mode++){
   float alpha=mode==0?1.f:mode==1?-.75f:0.f,beta=mode==0?0.f:mode==1?.5f:1.f;
   init(c.p,nc,47);run(5,alpha,beta);if(nc)ck(cudaMemcpy(ref.p,c.p,nc*4,cudaMemcpyDeviceToDevice));
   init(c.p,nc,47);run(0,alpha,beta);if(nc)ck(cudaMemcpy(original.p,c.p,nc*4,cudaMemcpyDeviceToDevice));
   for(int method=0;method<6;method++){
     init(c.p,nc,47);run(method,alpha,beta);ck(cudaMemset(stats,0,sizeof(Stats)));
     if(nc){compare<<<1024,256>>>(c.p,ref.p,original.p,nc,stats);ck(cudaGetLastError());}
     Stats hs;ck(cudaMemcpy(&hs,stats,sizeof(hs),cudaMemcpyDeviceToHost));bad[method]=std::max(bad[method],hs.bad);bits[method]=std::max(bits[method],hs.bits);float e;std::memcpy(&e,&hs.maxerr,4);errors[method]=std::max(errors[method],double(e));
     for(size_t q=0;q<nsamples;q++){float got;ck(cudaMemcpy(&got,c.p+indexes[q],4,cudaMemcpyDeviceToHost));double expected=double(alpha)*sums[q]+double(beta)*value(indexes[q],47);if(!std::isfinite(got)||std::abs(got-expected)>.002+.0002*std::abs(expected))cpu[method]=false;}
   }
 }
 std::array<std::vector<double>,6> times;
 if(!checkOnly&&M&&N){
   for(int round=0;round<5;round++){std::array<int,6> order={0,1,2,3,4,5};std::shuffle(order.begin(),order.end(),rng);for(int method:order){auto f=[&](){run(method,1,0);};for(int w=0;w<3;w++)f();double pilot=events.batch(f,1);int n=std::min(256,std::max(1,int(5.0/std::max(pilot,.001))));double ms=events.batch(f,n);times[method].push_back(ms);rounds<<M<<','<<N<<','<<K<<','<<names[method]<<','<<round<<','<<std::setprecision(10)<<ms<<'\n';}}
 }else for(auto&v:times)v.assign(5,0);
 for(auto&v:times)std::sort(v.begin(),v.end());
 for(int method=0;method<6;method++){
   bool pass=bad[method]==0&&cpu[method];if(!pass)failures++;if(method>=1&&method<=4&&bits[method])bitFailures++;
   double ms=times[method][2],g=ms?2.*M*N*K/1e6/ms:0;
   csv<<s.group<<','<<M<<','<<N<<','<<K<<','<<names[method]<<','<<std::setprecision(10)<<ms<<','<<times[method].front()<<','<<times[method].back()<<','<<g<<','<<(ms?times[0][2]/ms:0)<<','<<(ms?times[5][2]/ms:0)<<','<<errors[method]<<','<<bad[method]<<','<<bits[method]<<','<<(cpu[method]?"PASS":"FAIL")<<','<<(pass?"PASS":"FAIL")<<'\n';
 }
 csv.flush();rounds.flush();std::cout<<s.group<<' '<<M<<'x'<<N<<'x'<<K<<" ms [";for(int m=0;m<6;m++)std::cout<<names[m]<<'='<<times[m][2]<<" bad="<<bad[m]<<" bits="<<bits[m]<<"; ";std::cout<<"]\n"<<std::flush;
 ck(cudaFree(stats));
 }
 cb(cublasDestroy(h));std::cout<<"Shapes="<<cases.size()<<" numerical_failures="<<failures<<" modified_bit_failures="<<bitFailures<<std::endl;return bitFailures?3:failures?2:0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
