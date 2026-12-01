#pragma once
#include "ws_core_v2.h"
namespace tuned_ws {
template<int Family> struct Plan {
    static constexpr int L=Family==0?1:2;
    static constexpr bool R=Family==3;
    // Cooperative uses two subgroups of the consumer pool. Ping-Pong has one
    // 128-thread pool per lane. Hybrid has two 128-thread groups per lane.
    using Thin=kernel7_ws_v2::Plan<L,64,16,Family>=2?32:64,Family>=2?2:4,2,128,R,2>;
    using Narrow=kernel7_ws_v2::Plan<L,64,32,Family>=1?32:64,Family>=2?2:4,4,128,R,2>;
    using Short=kernel7_ws_v2::Plan<L,32,128,32,Family>=2?2:4,8,128,R,2>;
    using Small=kernel7_ws_v2::Plan<L,64,64,Family==0?64:32,4,Family>=2?4:8,128,R,2>;
    using Medium=kernel7_ws_v2::Plan<L,128,64,Family==0?32:16,Family>=2?4:8,8,128,R,2>;
    using Large=kernel7_ws_v2::Plan<L,128,Family==1?64:128,Family==0?32:16,8,8,128,R,2>;
    Thin thin;Narrow narrow;Short short_;Small small_plan;Medium medium;Large large;
    int sm_count=0,blocks_per_sm=1;
    cudaError_t initialize(){
        cudaError_t e;
        if((e=thin.initialize())!=cudaSuccess)return e;
        if((e=narrow.initialize())!=cudaSuccess)return e;
        if((e=short_.initialize())!=cudaSuccess)return e;
        if((e=small_plan.initialize())!=cudaSuccess)return e;
        if((e=medium.initialize())!=cudaSuccess)return e;
        if((e=large.initialize())!=cudaSuccess)return e;
        sm_count=large.sm_count;
        if(!thin.blocks_per_sm||!narrow.blocks_per_sm||!short_.blocks_per_sm||!small_plan.blocks_per_sm||!medium.blocks_per_sm||!large.blocks_per_sm){blocks_per_sm=0;return cudaErrorInvalidConfiguration;}
        return cudaSuccess;
    }
    const char* config(int M,int N,int K)const{
        if(N<=16)return "thin";if(N<=32)return "narrow";if(M<64)return "short";
        if(M<=512||N<=512)return "small_plan";if(M<=1024&&N<=1024)return "medium";return "large";
    }
    cudaError_t run(int M,int N,int K,float alpha,const float*A,const float*B,float beta,float*C,cudaStream_t stream=0)const{
        if(N<=16)return thin.run(M,N,K,alpha,A,B,beta,C,stream);
        if(N<=32)return narrow.run(M,N,K,alpha,A,B,beta,C,stream);
        if(M<64)return short_.run(M,N,K,alpha,A,B,beta,C,stream);
        if(M<=512||N<=512)return small_plan.run(M,N,K,alpha,A,B,beta,C,stream);
        if(M<=1024&&N<=1024)return medium.run(M,N,K,alpha,A,B,beta,C,stream);
        return large.run(M,N,K,alpha,A,B,beta,C,stream);
    }
};
}

