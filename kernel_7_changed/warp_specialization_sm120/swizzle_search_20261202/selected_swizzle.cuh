#pragma once
#include "standalone_plans.h"
namespace selected_swizzle {
static constexpr int GlobalWidth = 4;
inline int width_for_shape(int M,int N,int K){
 if(M==1&&N==1&&K==1)return 16;
 if(M==2&&N==2&&K==2)return 16;
 if(M==7&&N==7&&K==7)return 4;
 if(M==16&&N==16&&K==16)return 1;
 if(M==31&&N==31&&K==31)return 32;
 if(M==32&&N==32&&K==32)return 16;
 if(M==63&&N==63&&K==63)return 2;
 if(M==64&&N==64&&K==64)return 2;
 if(M==127&&N==127&&K==127)return 1;
 if(M==128&&N==128&&K==128)return 1;
 if(M==129&&N==129&&K==129)return 16;
 if(M==255&&N==255&&K==255)return 16;
 if(M==256&&N==256&&K==256)return 8;
 if(M==257&&N==257&&K==257)return 8;
 if(M==511&&N==511&&K==511)return 16;
 if(M==512&&N==512&&K==512)return 8;
 if(M==513&&N==513&&K==513)return 1;
 if(M==1024&&N==1024&&K==1024)return 2;
 if(M==1025&&N==1025&&K==1025)return 1;
 if(M==2048&&N==2048&&K==2048)return 4;
 if(M==2049&&N==2049&&K==2049)return 1;
 if(M==4096&&N==4096&&K==4096)return 8;
 if(M==1&&N==1024&&K==257)return 4;
 if(M==1024&&N==1&&K==257)return 1;
 if(M==17&&N==4097&&K==33)return 32;
 if(M==4097&&N==17&&K==33)return 4;
 if(M==63&&N==65&&K==7)return 8;
 if(M==127&&N==129&&K==9)return 1;
 if(M==129&&N==127&&K==15)return 2;
 if(M==128&&N==128&&K==17)return 8;
 if(M==255&&N==257&&K==31)return 8;
 if(M==257&&N==255&&K==33)return 1;
 if(M==1000&&N==1000&&K==1000)return 4;
 if(M==1023&&N==1025&&K==1027)return 32;
 if(M==2048&&N==128&&K==512)return 16;
 if(M==128&&N==2048&&K==512)return 8;
 if(M==256&&N==256&&K==4096)return 1;
 if(M==1024&&N==1024&&K==1)return 1;
 if(M==1024&&N==1024&&K==0)return 32;
 if(M==0&&N==17&&K==31)return 1;
 if(M==17&&N==0&&K==31)return 1;
 if(M==1760&&N==16&&K==1760)return 16;
 if(M==1760&&N==32&&K==1760)return 32;
 if(M==1760&&N==64&&K==1760)return 2;
 if(M==1760&&N==128&&K==1760)return 32;
 if(M==1760&&N==7000&&K==1760)return 16;
 if(M==2048&&N==16&&K==2048)return 32;
 if(M==2048&&N==32&&K==2048)return 4;
 if(M==2048&&N==64&&K==2048)return 32;
 if(M==2048&&N==128&&K==2048)return 8;
 if(M==2048&&N==7000&&K==2048)return 4;
 if(M==2560&&N==16&&K==2560)return 1;
 if(M==2560&&N==32&&K==2560)return 32;
 if(M==2560&&N==64&&K==2560)return 4;
 if(M==2560&&N==128&&K==2560)return 4;
 if(M==2560&&N==7000&&K==2560)return 8;
 if(M==4096&&N==16&&K==4096)return 2;
 if(M==4096&&N==32&&K==4096)return 16;
 if(M==4096&&N==64&&K==4096)return 16;
 if(M==4096&&N==128&&K==4096)return 16;
 if(M==4096&&N==7000&&K==4096)return 4;
 if(M==5124&&N==9124&&K==1760)return 16;
 if(M==35&&N==8457&&K==1760)return 8;
 if(M==5124&&N==9124&&K==2048)return 16;
 if(M==35&&N==8457&&K==2048)return 32;
 if(M==5124&&N==9124&&K==2560)return 8;
 if(M==35&&N==8457&&K==2560)return 4;
 if(M==5124&&N==9124&&K==4096)return 8;
 if(M==35&&N==8457&&K==4096)return 2;
 if(M==7680&&N==16&&K==2560)return 32;
 if(M==7680&&N==32&&K==2560)return 2;
 if(M==7680&&N==64&&K==2560)return 2;
 if(M==7680&&N==128&&K==2560)return 16;
 if(M==3072&&N==16&&K==1024)return 1;
 if(M==3072&&N==32&&K==1024)return 4;
 if(M==3072&&N==64&&K==1024)return 2;
 if(M==3072&&N==128&&K==1024)return 1;
 if(M==512&&N==8&&K==500000)return 16;
 if(M==1024&&N==8&&K==500000)return 32;
 if(M==512&&N==16&&K==500000)return 4;
 if(M==1024&&N==16&&K==500000)return 8;
 if(M==1024&&N==700&&K==512)return 16;
 if(M==7680&&N==24000&&K==2560)return 4;
 if(M==6144&&N==24000&&K==2048)return 4;
 if(M==4608&&N==24000&&K==1536)return 4;
 if(M==8448&&N==24000&&K==2816)return 8;
 if(M==3072&&N==24000&&K==1024)return 4;
 if(M==7680&&N==48000&&K==2560)return 4;
 if(M==6144&&N==48000&&K==2048)return 8;
 if(M==4608&&N==48000&&K==1536)return 2;
 if(M==8448&&N==48000&&K==2816)return 4;
 if(M==3072&&N==48000&&K==1024)return 1;
 if(M==6144&&N==16&&K==2048)return 2;
 if(M==4608&&N==16&&K==1536)return 16;
 if(M==8448&&N==16&&K==2816)return 8;
 if(M==6144&&N==32&&K==2048)return 8;
 if(M==4608&&N==32&&K==1536)return 4;
 if(M==8448&&N==32&&K==2816)return 1;
 if(M==512&&N==24000&&K==2816)return 4;
 if(M==512&&N==24000&&K==2048)return 4;
 if(M==512&&N==24000&&K==2560)return 4;
 if(M==512&&N==24000&&K==1536)return 8;
 if(M==1024&&N==24000&&K==2816)return 4;
 if(M==1024&&N==24000&&K==2048)return 4;
 if(M==1024&&N==24000&&K==2560)return 2;
 if(M==1024&&N==24000&&K==1536)return 8;
 if(M==512&&N==16&&K==512)return 32;
 if(M==1024&&N==16&&K==512)return 2;
 if(M==512&&N==48000&&K==2816)return 4;
 if(M==512&&N==48000&&K==2048)return 8;
 if(M==512&&N==48000&&K==2560)return 4;
 if(M==512&&N==48000&&K==1536)return 4;
 if(M==1024&&N==48000&&K==2816)return 4;
 if(M==1024&&N==48000&&K==2048)return 4;
 if(M==1024&&N==48000&&K==2560)return 4;
 if(M==1024&&N==48000&&K==1536)return 8;
 if(M==512&&N==32&&K==512)return 32;
 if(M==1024&&N==32&&K==512)return 2;
 return GlobalWidth;
}
struct ShapePlan {
 standalone_tuned::Plan<3,1> w1;standalone_tuned::Plan<3,2> w2;standalone_tuned::Plan<3,4> w4;standalone_tuned::Plan<3,8> w8;standalone_tuned::Plan<3,16> w16;standalone_tuned::Plan<3,32> w32;
 cudaError_t initialize(){cudaError_t e;
#define INIT(P) if((e=P.initialize())!=cudaSuccess)return e;
 INIT(w1) INIT(w2) INIT(w4) INIT(w8) INIT(w16) INIT(w32)
#undef INIT
 return cudaSuccess;}
 cudaError_t run(int M,int N,int K,float alpha,const float*A,const float*B,float beta,float*C,cudaStream_t stream=0)const{
 switch(width_for_shape(M,N,K)){
#define CASE(W,P) case W:return P.run(M,N,K,alpha,A,B,beta,C,stream);
 CASE(1,w1) CASE(2,w2) CASE(4,w4) CASE(8,w8) CASE(16,w16) CASE(32,w32)
#undef CASE
 }return cudaErrorInvalidValue;}
};
using GlobalPlan=standalone_tuned::Plan<3,GlobalWidth>;
}
