#pragma once
#include <cstdlib>
#include <sstream>
#include <map>
#include <limits>
__global__ void valid9(const float* a,const float* b,size_t n,int* bad){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n&&(!isfinite(a[i])||fabsf(a[i]-b[i])>.002f+.0002f*fabsf(b[i])))atomicExch(bad,1);}
inline double trial9(const std::function<void()>& f,int repeat){
    cudaEvent_t a,b;ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));f();ck(cudaEventRecord(a));
    for(int j=0;j<repeat;++j)f();ck(cudaEventRecord(b));ck(cudaEventSynchronize(b));float ms;ck(cudaEventElapsedTime(&ms,a,b));
    cudaEventDestroy(a);cudaEventDestroy(b);return ms/repeat;
}
inline void choose9(int M,int N,int K,float* A,float* B,float* C,float* R,float* W,cublasHandle_t h,int& chosen,int& chunk){
    if(!M||!N)return;
    static bool tune=std::getenv("K9_TUNE")!=nullptr;
    static std::map<std::tuple<int,int,int>,std::pair<int,int>> plan;
    static bool loaded=false;
    if(!loaded){std::ifstream in("kernel9_plan.csv");std::string line;while(std::getline(in,line)){std::replace(line.begin(),line.end(),',',' ');std::istringstream s(line);int m,n,k,id,c;if(s>>m>>n>>k>>id>>c)plan[{m,n,k}]={id,c};}loaded=true;}
    if(!tune){auto it=plan.find({M,N,K});if(it==plan.end())throw std::runtime_error("Missing tuned shape in kernel9_plan.csv");chosen=it->second.first;chunk=it->second.second;return;}
    float one=1,zero=0;cb(cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&one,B,N,A,std::max(K,1),&zero,R,N));
    int* flag;ck(cudaMalloc(&flag,sizeof(int))); size_t count=size_t(M)*N;
    struct Result{int id,c;double ms;};std::vector<Result> results;
    std::vector<int> chunks={std::max(K,1)};
    if(M<=4096&&N<=4096&&K>=256){for(int parts:{4,16}){int c=std::max(256,((K+parts-1)/parts+31)/32*32);if(c<K)chunks.push_back(c);}if(N<=128&&K>=16384)chunks={1024,2048,4096,8192};}
    for(int id=0;id<=35;++id){
        if(id==25 && !((N==8||N==16)&&K>=512))continue; if(N<=16&&id>0&&id!=25&&!(id>=16&&id<=23))continue;
        if(N>128&&id>=16&&id<=20)continue;
        if(N<=32&&K>100000&&id==0)continue;
        for(int c:chunks){if(id==0&&c!=chunks[0])continue;
            auto f=[&]{ck(launch9(id,c,M,N,K,1,A,B,0,C,W));};
            double ms=trial9(f,1);ck(cudaMemset(flag,0,sizeof(int)));valid9<<<(count+255)/256,256>>>(C,R,count,flag);int bad;ck(cudaMemcpy(&bad,flag,sizeof(int),cudaMemcpyDeviceToHost));bool good=bad==0;
if(good)results.push_back({id,c,ms});
        }
    }
    ck(cudaFree(flag)); if(results.empty())throw std::runtime_error("No numerically valid tuning candidate");
    std::sort(results.begin(),results.end(),[](auto a,auto b){return a.ms<b.ms;});
    double best=std::numeric_limits<double>::infinity();
    for(size_t z=0;z<std::min(size_t(4),results.size());++z){auto r=results[z];auto f=[&]{ck(launch9(r.id,r.c,M,N,K,1,A,B,0,C,W));};std::vector<double> times;int repeat=std::min(100,std::max(2,int(5/std::max(r.ms,.001))));for(int j=0;j<3;++j)times.push_back(trial9(f,repeat));std::sort(times.begin(),times.end());if(times[1]<best){best=times[1];chosen=r.id;chunk=r.c;}}
    std::ofstream out("kernel9_plan.csv",std::ios::app);out<<M<<","<<N<<","<<K<<","<<chosen<<","<<chunk<<"\n";
    std::cout<<"TUNED "<<M<<"x"<<N<<"x"<<K<<" id="<<chosen<<" chunk="<<chunk<<" ms="<<best<<std::endl;
}




