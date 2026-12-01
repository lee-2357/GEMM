#define main saved_benchmark_main
#include "tuning_harness_v1.h"
#undef main
#include "ws_core_v2.h"
#include <memory>
struct Entry {std::string name; std::function<cudaError_t(int,int,int,float,const float*,const float*,float,float*)> call;int resident;};
std::vector<Entry> entries;
template<int L,int M,int N,int K,int T,int U,int P,bool R,int S> void add(){using Plan=kernel7_ws_v2::Plan<L,M,N,K,T,U,P,R,S>;auto p=std::make_shared<Plan>();ck(p->initialize());if(p->blocks_per_sm==0)return;std::string name=std::to_string(L)+"_"+std::to_string(M)+"_"+std::to_string(N)+"_"+std::to_string(K)+"_"+std::to_string(T)+"_"+std::to_string(U)+"_"+std::to_string(P)+"_"+std::to_string(R)+"_"+std::to_string(S);entries.push_back({name,[p](int m,int n,int k,float x,const float*a,const float*b,float y,float*c){return p->run(m,n,k,x,a,b,y,c);},p->blocks_per_sm});}
int main(){try{
add<1,32,32,16,2,4,64,false,2>();
add<1,32,32,16,2,4,128,false,2>();
add<1,32,64,16,4,4,64,false,2>();
add<1,32,64,16,4,4,128,false,2>();
add<1,32,64,32,4,4,64,false,2>();
add<1,32,64,32,4,4,128,false,2>();
add<1,64,64,16,4,8,64,false,2>();
add<1,64,64,16,4,8,128,false,2>();
add<1,128,64,16,8,8,64,false,2>();
add<1,128,64,16,8,8,128,false,2>();
add<1,128,128,8,8,8,64,false,2>();
add<1,128,128,8,8,8,128,false,2>();
add<1,64,64,16,4,4,64,false,2>();
add<1,64,64,16,4,4,128,false,2>();
add<1,64,64,32,4,4,64,false,2>();
add<1,64,64,32,4,4,128,false,2>();
add<1,64,128,16,4,8,64,false,2>();
add<1,64,128,16,4,8,128,false,2>();
add<1,128,64,16,4,8,64,false,2>();
add<1,128,64,16,4,8,128,false,2>();
add<1,32,128,32,2,8,64,false,2>();
add<1,32,128,32,2,8,128,false,2>();
add<2,32,32,16,2,4,64,false,2>();
add<2,32,32,16,2,4,128,false,2>();
add<2,32,64,16,4,4,64,false,2>();
add<2,32,64,16,4,4,128,false,2>();
add<2,32,64,32,4,4,64,false,2>();
add<2,32,64,32,4,4,128,false,2>();
add<2,64,64,16,4,8,64,false,2>();
add<2,64,64,16,4,8,128,false,2>();
add<2,128,64,16,8,8,64,false,2>();
add<2,128,64,16,8,8,128,false,2>();
add<2,128,128,8,8,8,64,false,2>();
add<2,128,128,8,8,8,128,false,2>();
add<2,64,64,16,4,4,64,false,2>();
add<2,64,64,16,4,4,128,false,2>();
add<2,64,64,32,4,4,64,false,2>();
add<2,64,64,32,4,4,128,false,2>();
add<2,64,128,16,4,8,64,false,2>();
add<2,64,128,16,4,8,128,false,2>();
add<2,128,64,16,4,8,64,false,2>();
add<2,128,64,16,4,8,128,false,2>();
add<2,32,128,32,2,8,64,false,2>();
add<2,32,128,32,2,8,128,false,2>();
std::ofstream csv("tuning_boundary.csv");csv<<"M,N,K,config,resident,median_ms,speedup,bit_mismatches\n";Events e;std::mt19937 rng(42);
for(auto shape:std::vector<Case>{{128,128,128,""},{512,512,512,""},{1024,1024,1024,""},{2048,2048,2048,""},{1760,16,1760,""},{1760,128,1760,""},{1760,7000,1760,""},{2048,32,2048,""},{1025,1025,1027,""},{35,8457,1760,""}}){int M=shape.m,N=shape.n,K=shape.k;size_t nc=size_t(M)*N;Buf a(size_t(M)*K),b(size_t(K)*N),c(nc),o(nc);fill<<<1024,256>>>(a.p,size_t(M)*K,11);fill<<<1024,256>>>(b.p,size_t(K)*N,29);auto baseline=[&](){ck(launch_mysgemm_v7<128,128,8,8,8>(M,N,K,1,a.p,b.p,0,c.p));};baseline();ck(cudaMemcpy(o.p,c.p,nc*4,cudaMemcpyDeviceToDevice));Stats*st;ck(cudaMalloc(&st,sizeof(Stats)));std::vector<std::vector<double>> ts(entries.size()+1);std::vector<unsigned> mismatches(entries.size());
for(size_t i=0;i<entries.size();i++){ck(entries[i].call(M,N,K,1,a.p,b.p,0,c.p));ck(cudaMemset(st,0,sizeof(Stats)));compare<<<1024,256>>>(c.p,o.p,o.p,nc,st);Stats s;ck(cudaMemcpy(&s,st,sizeof(s),cudaMemcpyDeviceToHost));mismatches[i]=s.bits;if(s.bits)throw std::runtime_error("V2 numerical mismatch "+entries[i].name);}
for(int round=0;round<3;round++){std::vector<int> order(entries.size()+1);for(int i=0;i<int(order.size());i++)order[i]=i;std::shuffle(order.begin(),order.end(),rng);for(int i:order){std::function<void()> f=baseline;if(i<int(entries.size()))f=[&,i](){ck(entries[i].call(M,N,K,1,a.p,b.p,0,c.p));};f();double pilot=e.batch(f,1);int n=std::min(100,std::max(1,int(1./std::max(.001,pilot))));ts[i].push_back(e.batch(f,n));}}
for(auto& t:ts)std::sort(t.begin(),t.end());for(size_t i=0;i<entries.size();i++)csv<<M<<','<<N<<','<<K<<','<<entries[i].name<<','<<entries[i].resident<<','<<std::setprecision(10)<<ts[i][1]<<','<<ts.back()[1]/ts[i][1]<<','<<mismatches[i]<<'\n';csv.flush();std::cout<<M<<'x'<<N<<'x'<<K<<" tested "<<entries.size()<<" configurations\n"<<std::flush;ck(cudaFree(st));}
return 0;}catch(const std::exception&x){std::cerr<<x.what()<<std::endl;return 1;}}
