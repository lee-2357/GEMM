#pragma once
#include "experimental_core.h"
#include "../warp_specialization_sm120/tuning_v2/tuned_plans.h"
namespace combination_validation {
template<bool Raster> struct ImprovedHybrid {
 using Compact=validation_ws::Plan<2,128,64,16,4,8,128,Raster,2>;
 Compact compact; tuned_ws::Plan<Raster?3:2> reference;
 int sm_count=0,blocks_per_sm=1;
 cudaError_t initialize(){auto e=compact.initialize();if(e!=cudaSuccess)return e;e=reference.initialize();sm_count=reference.sm_count;return e;}
 const char* config(int M,int N,int K)const {if(M>=64&&M<=1024&&N>=64&&N<=1024)return "compact_no_spill";return reference.config(M,N,K);}
 cudaError_t run(int M,int N,int K,float a,const float*A,const float*B,float b,float*C,cudaStream_t stream=0)const {
 if(M>=64&&M<=1024&&N>=64&&N<=1024)return compact.run(M,N,K,a,A,B,b,C,stream);
 return reference.run(M,N,K,a,A,B,b,C,stream);
 }
};
}
