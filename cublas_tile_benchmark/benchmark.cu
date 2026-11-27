#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include "tile_names.h"
void ck(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
void cb(cublasStatus_t s){if(s!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cuBLAS status="+std::to_string(s));}
struct Buf{float* p;Buf(size_t n){ck(cudaMalloc(&p,n*sizeof(float)));}~Buf(){cudaFree(p);}};
struct Timer{cudaEvent_t a,b;Timer(){ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));}~Timer(){cudaEventDestroy(a);cudaEventDestroy(b);}double batch(const std::function<void()>& f,int n){ck(cudaEventRecord(a));for(int i=0;i<n;i++)f();ck(cudaEventRecord(b));ck(cudaEventSynchronize(b));float ms;ck(cudaEventElapsedTime(&ms,a,b));return ms/n;}};
// Validate every output against a separately computed strict FP32 cuBLAS reference.
// TF32 allows input rounding; the absolute tolerance scales with sqrt(K).
__global__ void check(const float* d,const float* r,size_t n,float atol,float rtol,unsigned* stats){for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x){float e=fabsf(d[i]-r[i]);if(!isfinite(d[i])||!isfinite(r[i])||e>atol+rtol*fabsf(r[i]))atomicExch(stats,1u);atomicMax(stats+1,__float_as_uint(e));}}
struct Candidate{cublasLtMatmulAlgo_t algo;int id,tile,stage;size_t workspace;double screen=0,ms=0,lo=0,hi=0,error=0;};
std::pair<int,int> dims(int tile){for(auto t:tileNames)if(t.id==tile)return {t.m,t.n};return {0,0};}
std::vector<unsigned> caps(cublasLtMatmulAlgo_t& a,cublasLtMatmulAlgoCapAttributes_t attr){size_t n=0;if(cublasLtMatmulAlgoCapGetAttribute(&a,attr,nullptr,0,&n)!=CUBLAS_STATUS_SUCCESS||!n)return {0};std::vector<unsigned> v(n/sizeof(unsigned));cb(cublasLtMatmulAlgoCapGetAttribute(&a,attr,v.data(),n,&n));return v;}
int main(int argc,char**argv){try{
 bool smoke=false;for(int i=1;i<argc;i++){if(std::string(argv[i])=="--smoke")smoke=true;else throw std::runtime_error("Usage: benchmark.exe [--smoke]");}
 cudaDeviceProp p;ck(cudaGetDeviceProperties(&p,0));int rt,driver;ck(cudaRuntimeGetVersion(&rt));ck(cudaDriverGetVersion(&driver));cublasHandle_t blas;cb(cublasCreate(&blas));cublasLtHandle_t lt;cb(cublasLtCreate(&lt));int version;cb(cublasGetVersion(blas,&version));
 std::ofstream env("environment.txt");env<<"GPU="<<p.name<<"\nSM="<<p.multiProcessorCount<<"\nCompute capability="<<p.major<<'.'<<p.minor<<"\nMemory bytes="<<p.totalGlobalMem<<"\nCUDA runtime="<<rt<<"\nCUDA driver API="<<driver<<"\ncuBLAS="<<version<<"\nWorkspace cap=67108864 bytes\nSeed=20261126\n";
 std::cout<<p.name<<"; SM="<<p.multiProcessorCount<<"; cuBLAS="<<version<<std::endl;
 const size_t wsBytes=64ull<<20;Buf ws(wsBytes/4);unsigned* stats;ck(cudaMalloc(&stats,2*sizeof(unsigned)));Timer timer;std::mt19937 rng(20261126);std::uniform_real_distribution<float> dist(-1,1);
 std::ofstream raw("candidates.csv"),out("tile_results.csv"),best("best_results.csv"),reject("search_counts.csv");
 raw<<"mode,M,N,K,algo_id,tile_id,tile_M,tile_N,stages_id,workspace_bytes,screen_ms,max_abs_error\n";
 std::string header="mode,M,N,K,method,algo_id,tile_id,tile_M,tile_N,stages_id,workspace_bytes,median_ms,min_ms,max_ms,TFLOPS,speedup_vs_cublas,max_abs_error,validation\n";out<<header;best<<header;
 reject<<"mode,M,N,K,algorithm_ids,configurations,unsupported,launch_rejected,validation_failed,valid,finalists\n";
 struct Shape{int m,n,k;};std::vector<Shape> shapes={{128,128,4096},{512,512,512},{1024,1024,1024},{2048,2048,2048},{4096,4096,4096},{6912,2048,4096},{2048,128,4096},{128,2048,4096},{1025,1025,1027}};if(smoke)shapes={{128,128,128}};
 int totalFailures=0;
 for(bool tf:{false,true})for(auto s:shapes){int M=s.m,N=s.n,K=s.k;std::string mode=tf?"tf32":"fp32";size_t nc=size_t(M)*N;Buf a(size_t(M)*K),b(size_t(K)*N),c(nc),ref(nc);std::vector<float> host(std::max(size_t(M)*K,size_t(K)*N));for(auto&x:host)x=dist(rng);ck(cudaMemcpy(a.p,host.data(),size_t(M)*K*4,cudaMemcpyHostToDevice));for(auto&x:host)x=dist(rng);ck(cudaMemcpy(b.p,host.data(),size_t(K)*N*4,cudaMemcpyHostToDevice));float alpha=1,beta=0;
 cb(cublasSetMathMode(blas,CUBLAS_PEDANTIC_MATH));cb(cublasSgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,M,N,K,&alpha,a.p,M,b.p,K,&beta,ref.p,M));ck(cudaDeviceSynchronize());
 // Column-major NN: A(M,K), B(K,N), C(M,N). CPU double checks catch layout mistakes.
 for(int q=0;q<32;q++){int row=(q*103+17)%M,col=(q*79+7)%N;std::vector<float> ar(K),bc(K);ck(cudaMemcpy2D(ar.data(),4,a.p+row,size_t(M)*4,4,K,cudaMemcpyDeviceToHost));ck(cudaMemcpy(bc.data(),b.p+size_t(col)*K,K*4,cudaMemcpyDeviceToHost));float r;ck(cudaMemcpy(&r,ref.p+row+size_t(col)*M,4,cudaMemcpyDeviceToHost));double sum=0;for(int k=0;k<K;k++)sum+=double(ar[k])*bc[k];if(std::abs(sum-r)>.002+.0002*std::abs(sum))throw std::runtime_error("CPU reference check failed");}
 cublasComputeType_t compute=tf?CUBLAS_COMPUTE_32F_FAST_TF32:CUBLAS_COMPUTE_32F_PEDANTIC;
 auto classic=[&](){cb(cublasGemmEx(blas,CUBLAS_OP_N,CUBLAS_OP_N,M,N,K,&alpha,a.p,CUDA_R_32F,M,b.p,CUDA_R_32F,K,&beta,c.p,CUDA_R_32F,M,compute,CUBLAS_GEMM_DEFAULT));};
 auto validate=[&](){ck(cudaMemset(stats,0,8));check<<<std::min(size_t(1024),(nc+255)/256),256>>>(c.p,ref.p,nc,tf?.005f*std::sqrt(float(K)):.002f,tf?.005f:.0002f,stats);ck(cudaGetLastError());unsigned h[2];ck(cudaMemcpy(h,stats,8,cudaMemcpyDeviceToHost));float e;std::memcpy(&e,h+1,4);return std::make_pair(h[0]==0,double(e));};
 classic();auto baselineCheck=validate();if(!baselineCheck.first)throw std::runtime_error("cuBLAS baseline validation failed");
 cublasLtMatmulDesc_t desc;cb(cublasLtMatmulDescCreate(&desc,compute,CUDA_R_32F));cublasLtMatrixLayout_t la,lb,lc;cb(cublasLtMatrixLayoutCreate(&la,CUDA_R_32F,M,K,M));cb(cublasLtMatrixLayoutCreate(&lb,CUDA_R_32F,K,N,K));cb(cublasLtMatrixLayoutCreate(&lc,CUDA_R_32F,M,N,M));
 auto invoke=[&](const Candidate& x){return cublasLtMatmul(lt,desc,&alpha,a.p,la,b.p,lb,&beta,c.p,lc,c.p,lc,&x.algo,ws.p,wsBytes,0);};
 int ids[1024],count=0;cb(cublasLtMatmulAlgoGetIds(lt,compute,CUDA_R_32F,CUDA_R_32F,CUDA_R_32F,CUDA_R_32F,CUDA_R_32F,1024,ids,&count));if(count==1024)throw std::runtime_error("Increase algorithm ID capacity");
 std::vector<Candidate> configs;int unsupported=0,launchedBad=0,invalid=0;for(int i=0;i<count;i++){cublasLtMatmulAlgo_t base;if(cublasLtMatmulAlgoInit(lt,compute,CUDA_R_32F,CUDA_R_32F,CUDA_R_32F,CUDA_R_32F,CUDA_R_32F,ids[i],&base)!=CUBLAS_STATUS_SUCCESS)continue;auto tiles=caps(base,CUBLASLT_ALGO_CAP_TILE_IDS),stages=caps(base,CUBLASLT_ALGO_CAP_STAGES_IDS);for(unsigned tile:tiles)for(unsigned stage:stages){Candidate x{base,ids[i],int(tile),int(stage),0};if(cublasLtMatmulAlgoConfigSetAttribute(&x.algo,CUBLASLT_ALGO_CONFIG_TILE_ID,&tile,sizeof(tile))!=CUBLAS_STATUS_SUCCESS||cublasLtMatmulAlgoConfigSetAttribute(&x.algo,CUBLASLT_ALGO_CONFIG_STAGES_ID,&stage,sizeof(stage))!=CUBLAS_STATUS_SUCCESS){unsupported++;continue;}cublasLtMatmulHeuristicResult_t h{};if(cublasLtMatmulAlgoCheck(lt,desc,la,lb,lc,lc,&x.algo,&h)!=CUBLAS_STATUS_SUCCESS||h.state!=CUBLAS_STATUS_SUCCESS||h.workspaceSize>wsBytes){unsupported++;continue;}x.workspace=h.workspaceSize;configs.push_back(x);}}
 std::shuffle(configs.begin(),configs.end(),rng);std::map<int,Candidate> tileBest;int valid=0;
 for(auto x:configs){auto st=invoke(x);if(st!=CUBLAS_STATUS_SUCCESS){launchedBad++;continue;}auto v=validate();if(!v.first){invalid++;totalFailures++;continue;}x.error=v.second;auto f=[&](){cb(invoke(x));};for(int w=0;w<2;w++)f();double pilot=timer.batch(f,2);int n=std::max(2,std::min(30,int(.5/std::max(pilot,.001))));x.screen=timer.batch(f,n);valid++;auto d=dims(x.tile);raw<<mode<<','<<M<<','<<N<<','<<K<<','<<x.id<<','<<x.tile<<','<<d.first<<','<<d.second<<','<<x.stage<<','<<x.workspace<<','<<std::setprecision(10)<<x.screen<<','<<x.error<<'\n';if(!tileBest.count(x.tile)||x.screen<tileBest[x.tile].screen)tileBest[x.tile]=x;}
 std::vector<Candidate> finals;for(auto kv:tileBest)finals.push_back(kv.second);
 // Interleave baseline and per-tile finalists in randomized order for five rounds.
 std::vector<std::vector<double>> times(finals.size()+1);for(int round=0;round<5;round++){std::vector<int> order(finals.size()+1);for(int i=0;i<int(order.size());i++)order[i]=i;std::shuffle(order.begin(),order.end(),rng);for(int idx:order){std::function<void()> f;if(idx==int(finals.size()))f=classic;else f=[&,idx](){cb(invoke(finals[idx]));};for(int w=0;w<3;w++)f();double pilot=timer.batch(f,3);int n=std::max(5,std::min(1000,int(10./std::max(pilot,.001))));times[idx].push_back(timer.batch(f,n));}}
 for(auto&v:times)std::sort(v.begin(),v.end());double baseline=times.back()[2];
 auto row=[&](std::ostream& o,const std::string& method,const Candidate& x){auto d=dims(x.tile);o<<mode<<','<<M<<','<<N<<','<<K<<','<<method<<','<<x.id<<','<<x.tile<<','<<d.first<<','<<d.second<<','<<x.stage<<','<<x.workspace<<','<<std::setprecision(10)<<x.ms<<','<<x.lo<<','<<x.hi<<','<<(2.*M*N*K/1e9/x.ms)<<','<<baseline/x.ms<<','<<x.error<<",PASS\n";};
 Candidate base{};base.id=-1;base.tile=0;base.stage=0;base.ms=baseline;base.lo=times.back().front();base.hi=times.back().back();base.error=baselineCheck.second;row(out,"cublas_default",base);Candidate winner{};winner.ms=1e30;
 for(size_t i=0;i<finals.size();i++){auto&x=finals[i];x.ms=times[i][2];x.lo=times[i].front();x.hi=times[i].back();row(out,"cublasLt_tile",x);if(x.ms<winner.ms)winner=x;}
 if(finals.empty())throw std::runtime_error("No supported cuBLASLt configurations");row(best,"best_searched_tile",winner);row(best,"cublas_default",base);auto d=dims(winner.tile);std::cout<<mode<<' '<<M<<'x'<<N<<'x'<<K<<": "<<valid<<" valid configs, "<<finals.size()<<" tiles; best="<<d.first<<'x'<<d.second<<" algo="<<winner.id<<" stages="<<winner.stage<<" ms="<<winner.ms<<" TFLOPS="<<2.*M*N*K/1e9/winner.ms<<" speedup="<<baseline/winner.ms<<std::endl;
 reject<<mode<<','<<M<<','<<N<<','<<K<<','<<count<<','<<configs.size()+unsupported<<','<<unsupported<<','<<launchedBad<<','<<invalid<<','<<valid<<','<<finals.size()<<'\n';raw.flush();out.flush();best.flush();reject.flush();cb(cublasLtMatrixLayoutDestroy(la));cb(cublasLtMatrixLayoutDestroy(lb));cb(cublasLtMatrixLayoutDestroy(lc));cb(cublasLtMatmulDescDestroy(desc));
 }
 ck(cudaFree(stats));cb(cublasLtDestroy(lt));cb(cublasDestroy(blas));std::cout<<"Validation failures="<<totalFailures<<std::endl;return totalFailures?2:0;
 }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}
