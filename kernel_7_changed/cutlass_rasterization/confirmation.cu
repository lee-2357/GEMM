#define main full_suite_main
#include "benchmark_rasterization.cu"
#undef main
#include <functional>
#include <cstring>
int main(){try{
 cublasHandle_t h;cb(cublasCreate(&h));cb(cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH));std::mt19937 rng(20261130);std::uniform_real_distribution<float> dist(-1,1);
 std::ofstream out("confirmation.csv");out<<"M,N,K,method,median_ms,min_ms,max_ms,GFLOPS,speedup_vs_original,speedup_vs_cublas,bitwise_equal\n";
 for(auto s:std::vector<Case>{{1024,1024,1024,""},{2048,2048,2048,""},{4096,4096,4096,""},{1760,7000,1760,""},{5124,9124,1760,""},{35,8457,1760,""},{256,256,4096,""},{2048,128,512,""}}){int M=s.m,N=s.n,K=s.k;size_t nc=size_t(M)*N;Buffer a(size_t(M)*K),b(size_t(K)*N),c(nc);std::vector<float> host(std::max(size_t(M)*K,size_t(K)*N));for(auto&x:host)x=dist(rng);ck(cudaMemcpy(a.p,host.data(),size_t(M)*K*4,cudaMemcpyHostToDevice));for(auto&x:host)x=dist(rng);ck(cudaMemcpy(b.p,host.data(),size_t(K)*N*4,cudaMemcpyHostToDevice));
 auto kernel=[&](int method){switch(method){case 0:ck(launch_mysgemm_v7<128,128,8,8,8>(M,N,K,1,a.p,b.p,0,c.p));break;
#define SW(W,I) case I:ck(launch_mysgemm_v7_rasterized<128,128,8,8,8,W>(M,N,K,1,a.p,b.p,0,c.p));break;
 SW(1,1) SW(2,2) SW(4,3) SW(8,4)
 default:float alpha=1,beta=0;cb(cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&alpha,b.p,N,a.p,K,&beta,c.p,N));}};
 std::vector<float> ref(nc),got(nc);kernel(0);ck(cudaMemcpy(ref.data(),c.p,nc*4,cudaMemcpyDeviceToHost));for(int method=1;method<5;method++){kernel(method);ck(cudaMemcpy(got.data(),c.p,nc*4,cudaMemcpyDeviceToHost));if(std::memcmp(ref.data(),got.data(),nc*4)!=0)throw std::runtime_error("confirmation bit mismatch");}
 std::vector<double> t[6];for(int round=0;round<5;round++){std::vector<int> order={0,1,2,3,4,5};std::shuffle(order.begin(),order.end(),rng);for(int method:order)t[method].push_back(timing([&](){kernel(method);}));}for(auto&v:t)std::sort(v.begin(),v.end());const char*names[]={"original","swizzle1","swizzle2","swizzle4","swizzle8","cublas"};for(int method=0;method<6;method++){out<<M<<','<<N<<','<<K<<','<<names[method]<<','<<std::setprecision(10)<<t[method][2]<<','<<t[method].front()<<','<<t[method].back()<<','<<2.*M*N*K/1e6/t[method][2]<<','<<t[0][2]/t[method][2]<<','<<t[5][2]/t[method][2]<<','<<(method<5?"YES":"REFERENCE")<<'\n';}out.flush();std::cout<<M<<'x'<<N<<'x'<<K<<" interleaved confirmation done\n";
 }cb(cublasDestroy(h));return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
