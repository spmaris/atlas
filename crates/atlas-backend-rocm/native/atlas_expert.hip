#include "atlas_hip_bridge.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <limits>
#pragma clang fp contract(off)
namespace {
template<unsigned Kind> __global__ void pointwise(const float* x,const float* r,uint64_t n,float scalar,float* y){
    const uint64_t stride=static_cast<uint64_t>(gridDim.x)*blockDim.x;
    for(uint64_t i=static_cast<uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=stride){
        if constexpr(Kind==0){const float v=scalar>0.0f && x[i]>scalar?scalar:x[i];y[i]=v/(1.0f+expf(-v));}
        if constexpr(Kind==1){const float v=scalar>0.0f?(r[i]>scalar?scalar:(r[i]<-scalar?-scalar:r[i])):r[i];y[i]=__fmul_rn(x[i],v);}
        if constexpr(Kind==2){y[i]=__fmul_rn(x[i],scalar);}
    }
}
bool span(const void* p,uint64_t offset,uint64_t n){const uint64_t max=static_cast<uint64_t>(std::numeric_limits<size_t>::max());return p!=nullptr && n!=0u && offset<=max && n<=(max-offset)/4u;}
// Per row: each 32-column scale block is summed from zero over the unscaled E2M1
// values in ascending column order, multiplied by its E8M0 scale, then added to
// the row accumulator, blocks ascending (the CPU reference order).
// `activation_scales` is null for an unquantized activation; otherwise each block partial is multiplied
// by its activation scale (`activation_scales[block * 32 / activation_block]`) and then by its weight
// scale, left to right, as the reference kernel.
__global__ void packed_f4(const float* x,const float* activation_scales,uint64_t activation_block,const unsigned char* w,const unsigned char* s,uint64_t columns,uint64_t rows,float* y){
    const uint64_t row=static_cast<uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(row>=rows)return;
    const uint64_t blocks=columns/32u+(columns%32u!=0u);
    const float magnitudes[8]={0.0f,0.5f,1.0f,1.5f,2.0f,3.0f,4.0f,6.0f};
    float accumulator=0.0f;
    for(uint64_t block=0;block<blocks;++block){
        float partial=0.0f;
        const uint64_t end=(block*32u+32u)<columns?(block*32u+32u):columns;
        for(uint64_t c=block*32u;c<end;++c){
            const unsigned byte=w[row*(columns/2u)+c/2u];const unsigned nibble=c%2u==0u?byte&15u:byte>>4u;
            const float v=nibble&8u?-magnitudes[nibble&7u]:magnitudes[nibble&7u];
            partial=__fadd_rn(partial,__fmul_rn(x[c],v));
        }
        const unsigned encoded=s[row*blocks+block];
        const float scale=encoded==0u?__uint_as_float(0x00400000u):(encoded==255u?__uint_as_float(0x7fc00000u):__uint_as_float(encoded<<23u));
        if(activation_scales==nullptr){accumulator=__fadd_rn(accumulator,__fmul_rn(partial,scale));}
        else{accumulator=__fadd_rn(accumulator,__fmul_rn(__fmul_rn(partial,activation_scales[block*32u/activation_block]),scale));}
    }y[row]=accumulator;
}
}
namespace {
int32_t packed_f4_launch(const void* input,uint64_t io,const void* activation_scales,uint64_t ao,uint64_t activation_block,const void* weights,uint64_t wo,const void* scales,uint64_t so,uint64_t columns,uint64_t rows,void* output,uint64_t oo){
    const uint64_t max=static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    if(columns==0u || columns%2u!=0u || rows==0u || columns>UINT64_MAX/rows/4u || !span(input,io,columns) || !span(output,oo,rows) || weights==nullptr || scales==nullptr || wo>max || so>max)return static_cast<int32_t>(hipErrorInvalidValue);
    const uint64_t blocks=columns/32u+(columns%32u!=0u);
    if(rows*(columns/2u)>max-wo || rows*blocks>max-so)return static_cast<int32_t>(hipErrorInvalidValue);
    if(activation_scales!=nullptr){
        // The activation block is a whole number of 32-column weight blocks that divides the columns.
        if(activation_block==0u || activation_block%32u!=0u || columns%activation_block!=0u || !span(activation_scales,ao,columns/activation_block))return static_cast<int32_t>(hipErrorInvalidValue);
    }
    constexpr uint32_t block=64u;const uint64_t grid=rows/block+(rows%block!=0u);
    if(grid>UINT32_MAX)return static_cast<int32_t>(hipErrorInvalidConfiguration);
    hipLaunchKernelGGL(packed_f4,dim3(static_cast<uint32_t>(grid)),dim3(block),0,nullptr,reinterpret_cast<const float*>(static_cast<const unsigned char*>(input)+io),activation_scales==nullptr?nullptr:reinterpret_cast<const float*>(static_cast<const unsigned char*>(activation_scales)+ao),activation_block,static_cast<const unsigned char*>(weights)+wo,static_cast<const unsigned char*>(scales)+so,columns,rows,reinterpret_cast<float*>(static_cast<unsigned char*>(output)+oo));
    return static_cast<int32_t>(hipGetLastError());
}
}
extern "C" int32_t atlas_hip_packed_f4_v1(const void* input,uint64_t io,const void* weights,uint64_t wo,const void* scales,uint64_t so,uint64_t columns,uint64_t rows,void* output,uint64_t oo){
    return packed_f4_launch(input,io,nullptr,0u,0u,weights,wo,scales,so,columns,rows,output,oo);
}
extern "C" int32_t atlas_hip_packed_f4_scaled_v1(const void* input,uint64_t io,const void* activation_scales,uint64_t ao,uint64_t activation_block,const void* weights,uint64_t wo,const void* scales,uint64_t so,uint64_t columns,uint64_t rows,void* output,uint64_t oo){
    if(activation_scales==nullptr)return static_cast<int32_t>(hipErrorInvalidValue);
    return packed_f4_launch(input,io,activation_scales,ao,activation_block,weights,wo,scales,so,columns,rows,output,oo);
}
extern "C" int32_t atlas_hip_expert_pointwise_v1(uint32_t kind,const void* input,uint64_t io,const void* right,uint64_t ro,uint64_t n,float scalar,void* output,uint64_t oo){
    if(kind>2u || !std::isfinite(scalar) || (kind!=2u && scalar<0.0f) || !span(input,io,n) || !span(right,ro,n) || !span(output,oo,n))return static_cast<int32_t>(hipErrorInvalidValue);
    const float* x=reinterpret_cast<const float*>(static_cast<const unsigned char*>(input)+io);
    const float* r=reinterpret_cast<const float*>(static_cast<const unsigned char*>(right)+ro);
    float* y=reinterpret_cast<float*>(static_cast<unsigned char*>(output)+oo);
    constexpr uint32_t threads=256u;const uint64_t wanted=n/threads+(n%threads!=0u);
    const uint32_t grid=static_cast<uint32_t>(wanted<65535u?wanted:65535u);
    if(kind==0u)hipLaunchKernelGGL(pointwise<0>,dim3(grid),dim3(threads),0,nullptr,x,r,n,scalar,y);
    if(kind==1u)hipLaunchKernelGGL(pointwise<1>,dim3(grid),dim3(threads),0,nullptr,x,r,n,scalar,y);
    if(kind==2u)hipLaunchKernelGGL(pointwise<2>,dim3(grid),dim3(threads),0,nullptr,x,r,n,scalar,y);
    return static_cast<int32_t>(hipGetLastError());
}
