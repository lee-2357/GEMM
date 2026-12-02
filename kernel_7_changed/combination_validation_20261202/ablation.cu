#include "harness.h"
#include "experimental_core.h"
#include "../warp_specialization_sm120/tuning_v2/tuned_plans.h"
#include <memory>
struct Entry{std::string name;std::function<cudaError_t(int,int,int,float,const float*,const float*,float,float*)> call;int regs,spill,shared,resident;};
std::vector<Entry> entries;
template<int L,int BM,int BN,int BK,int TM,int TN,int P,bool R,int S>void add(std::string name){using Plan=validation_ws::Plan<L,BM,BN,BK,TM,TN,P,R,S>;auto p=std::make_shared<Plan>();ck(p->initialize());cudaFuncAttributes a;ck(cudaFuncGetAttributes(&a,validation_ws::persistent<L,BM,BN,BK,TM,TN,P,R,S>));entries.push_back({name,[p](int m,int n,int k,float x,const float*a,const float*b,float y,float*c){return p->run(m,n,k,x,a,b,y,c);},a.numRegs,int(a.localSizeBytes),L*2*(BM*(BK+4)+BK*BN)*4,p->blocks_per_sm});}
int main(){try{
add<1,128,128,16,8,8,128,false,2>("one_lane");
add<2,128,128,16,8,8,128,false,2>("two_lane");
add<2,128,128,16,8,8,128,true,2>("two_lane_raster");
add<2,128,64,16,4,8,128,false,2>("hybrid_compact");
add<2,128,64,16,4,8,128,true,2>("hybrid_compact_raster");
add<2,128,128,8,8,8,128,false,2>("hybrid_bk8");
add<2,128,128,16,8,8,64,false,2>("hybrid_prod64");
add<2,64,128,16,4,8,128,false,2>("hybrid_compact_bk32");
std::ofstream csv("ablation.csv");csv<<"M,N,K,method,regs,local_bytes,shared_bytes,resident,median_ms,min_ms,max_ms,GFLOPS,speed_vs_kernel7,bits\n";Events e;std::mt19937 rng(20261202);cublasHandle_t h;cb(cublasCreate(&h));cb(cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH));
for(auto s:std::vector<Case>{{512,512,512,""},{1024,1024,1024,""},{2048,2048,2048,""},{4096,4096,4096,""},{1760,7000,1760,""},{5124,9124,1760,""},{1024,24000,2048,""},{35,8457,1760,""}}){int M=s.m,N=s.n,K=s.k;size_t nc=size_t(M)*N;Buf a(size_t(M)*K),b(size_t(K)*N),c(nc),o(nc);fill<<<1024,256>>>(a.p,size_t(M)*K,11);fill<<<1024,256>>>(b.p,size_t(K)*N,29);auto base=[&](){ck(launch_mysgemm_v7<128,128,8,8,8>(M,N,K,1,a.p,b.p,0,c.p));};base();ck(cudaMemcpy(o.p,c.p,nc*4,cudaMemcpyDeviceToDevice));Stats*st;ck(cudaMalloc(&st,sizeof(Stats)));std::vector<unsigned>bits(entries.size());
for(size_t i=0;i<entries.size();i++){ck(entries[i].call(M,N,K,1,a.p,b.p,0,c.p));ck(cudaMemset(st,0,sizeof(Stats)));compare<<<1024,256>>>(c.p,o.p,o.p,nc,st);Stats ss;ck(cudaMemcpy(&ss,st,sizeof(ss),cudaMemcpyDeviceToHost));bits[i]=ss.bits;if(ss.bits)throw std::runtime_error("Bit mismatch");}
std::vector<std::vector<double>>ts(entries.size()+2);for(int round=0;round<5;round++){std::vector<int>order(ts.size());for(int i=0;i<int(order.size());i++)order[i]=i;std::shuffle(order.begin(),order.end(),rng);for(int i:order){std::function<void()>f=base;if(i<int(entries.size()))f=[&,i](){ck(entries[i].call(M,N,K,1,a.p,b.p,0,c.p));};else if(i==int(entries.size())+1)f=[&](){float x=1,y=0;cb(cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&x,b.p,N,a.p,K,&y,c.p,N));};for(int w=0;w<3;w++)f();double pilot=e.batch(f,1);int n=std::max(1,std::min(256,int(5./std::max(.001,pilot))));ts[i].push_back(e.batch(f,n));}}
for(auto&t:ts)std::sort(t.begin(),t.end());double baseline=ts[entries.size()][2];for(size_t i=0;i<ts.size();i++){std::string name=i<entries.size()?entries[i].name:i==entries.size()?"kernel7":"cublas";csv<<M<<','<<N<<','<<K<<','<<name<<','<<(i<entries.size()?entries[i].regs:0)<<','<<(i<entries.size()?entries[i].spill:0)<<','<<(i<entries.size()?entries[i].shared:0)<<','<<(i<entries.size()?entries[i].resident:0)<<','<<std::setprecision(10)<<ts[i][2]<<','<<ts[i].front()<<','<<ts[i].back()<<','<<2.*M*N*K/1e6/ts[i][2]<<','<<baseline/ts[i][2]<<','<<(i<entries.size()?bits[i]:0)<<'\n';}csv.flush();ck(cudaFree(st));std::cout<<M<<'x'<<N<<'x'<<K<<" done\n"<<std::flush;}
cb(cublasDestroy(h));return 0;}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}

