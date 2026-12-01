#define main benchmark_main
#include "benchmark_v2.cu"
#undef main
int main(){std::cout<<"device maxshared ";int a;cudaDeviceGetAttribute(&a,cudaDevAttrMaxSharedMemoryPerBlockOptin,0);std::cout<<a<<"\n";
#define TEST(P) {P p;std::cout<<#P<<" "<<p.initialize()<<" resident="<<p.blocks_per_sm<<std::endl;}
TEST(tuned_ws::Plan<0>::Thin) TEST(tuned_ws::Plan<0>::Narrow) TEST(tuned_ws::Plan<0>::Short) TEST(tuned_ws::Plan<0>::Small) TEST(tuned_ws::Plan<0>::Medium) TEST(tuned_ws::Plan<0>::Large)
TEST(tuned_ws::Plan<1>::Thin) TEST(tuned_ws::Plan<1>::Large)
TEST(tuned_ws::Plan<2>::Thin) TEST(tuned_ws::Plan<2>::Narrow) TEST(tuned_ws::Plan<2>::Short) TEST(tuned_ws::Plan<2>::Small) TEST(tuned_ws::Plan<2>::Medium) TEST(tuned_ws::Plan<2>::Large)
TEST(tuned_ws::Plan<3>::Large)
}
