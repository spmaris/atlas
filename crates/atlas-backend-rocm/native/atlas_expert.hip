#include "atlas_hip_block_dot.h"
#include "atlas_hip_bridge.h"
#include "atlas_hip_math.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <limits>
#pragma clang fp contract(off)
namespace {
template<unsigned Kind> __global__ void pointwise(const float* x,const float* r,uint64_t n,float scalar,float* y){
    const uint64_t stride=static_cast<uint64_t>(gridDim.x)*blockDim.x;
    for(uint64_t i=static_cast<uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=stride){
        if constexpr(Kind==0){const float v=scalar>0.0f && x[i]>scalar?scalar:x[i];y[i]=v/(1.0f+atlas_exp_rounded(-v));}
        if constexpr(Kind==1){const float v=scalar>0.0f?(r[i]>scalar?scalar:(r[i]<-scalar?-scalar:r[i])):r[i];y[i]=__fmul_rn(x[i],v);}
        if constexpr(Kind==2){y[i]=__fmul_rn(x[i],scalar);}
    }
}
// silu, multiply and the optional scale as one pass: each step is the single rounded operation of the
// `pointwise` kinds above, held in a `float` local; an absent scale performs no multiplication.
__global__ void gated_product(const float* x,const float* r,uint64_t n,float limit,bool has_scale,float scale,float* y){
    const uint64_t stride=static_cast<uint64_t>(gridDim.x)*blockDim.x;
    for(uint64_t i=static_cast<uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=stride){
        const float g=limit>0.0f && x[i]>limit?limit:x[i];
        const float silu=g/(1.0f+atlas_exp_rounded(-g));
        const float v=limit>0.0f?(r[i]>limit?limit:(r[i]<-limit?-limit:r[i])):r[i];
        const float product=__fmul_rn(silu,v);
        y[i]=has_scale?__fmul_rn(product,scale):product;
    }
}
bool span(const void* p,uint64_t offset,uint64_t n){const uint64_t max=static_cast<uint64_t>(std::numeric_limits<size_t>::max());return p!=nullptr && n!=0u && offset<=max && n<=(max-offset)/4u;}
// Per row: each 32-column scale block is summed from zero over the unscaled E2M1
// values in ascending column order, multiplied by its E8M0 scale, then added to
// the row accumulator, blocks ascending (the CPU reference order).
// `activation_scales` is null for an unquantized activation; otherwise each block partial is multiplied
// by its activation scale (`activation_scales[block * 32 / activation_block]`) and then by its weight
// scale, left to right, as the reference kernel.
// One thread forms one (row, 32-column block) partial and its scale products; `atlas_row_block_dot`
// then adds a row's scaled partials in ascending block order from 0.0f.
__global__ void packed_f4(const float* x,const float* activation_scales,uint64_t activation_block,const unsigned char* w,const unsigned char* s,uint64_t columns,uint64_t rows,bool vector,float* y){
    const uint64_t blocks=columns/32u+(columns%32u!=0u);
    atlas_row_block_dot(rows,blocks,[&](uint64_t row,uint64_t block){
        const float magnitudes[8]={0.0f,0.5f,1.0f,1.5f,2.0f,3.0f,4.0f,6.0f};
        float partial=0.0f;
        const uint64_t end=(block*32u+32u)<columns?(block*32u+32u):columns;
        if(vector && end-block*32u==32u){
            // The same 32 terms in the same order, fetched in 16-byte loads (alignment checked by
            // the launcher): low nibble first, as the scalar loop.
            const uint4 q=*reinterpret_cast<const uint4*>(w+row*(columns/2u)+block*16u);
            const uint32_t words[4]={q.x,q.y,q.z,q.w};
            const float4* xv=reinterpret_cast<const float4*>(x+block*32u);
#pragma unroll
            for(uint32_t word=0;word<4u;++word){
                const float4 a=xv[word*2u];const float4 b=xv[word*2u+1u];
                const float xk[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
#pragma unroll
                for(uint32_t i=0;i<8u;++i){
                    const unsigned nibble=(words[word]>>(4u*i))&15u;
                    const float v=nibble&8u?-magnitudes[nibble&7u]:magnitudes[nibble&7u];
                    partial=__fadd_rn(partial,__fmul_rn(xk[i],v));
                }
            }
        }else for(uint64_t c=block*32u;c<end;++c){
            const unsigned byte=w[row*(columns/2u)+c/2u];const unsigned nibble=c%2u==0u?byte&15u:byte>>4u;
            const float v=nibble&8u?-magnitudes[nibble&7u]:magnitudes[nibble&7u];
            partial=__fadd_rn(partial,__fmul_rn(x[c],v));
        }
        const unsigned encoded=s[row*blocks+block];
        const float scale=encoded==0u?__uint_as_float(0x00400000u):(encoded==255u?__uint_as_float(0x7fc00000u):__uint_as_float(encoded<<23u));
        if(activation_scales==nullptr)return __fmul_rn(partial,scale);
        return __fmul_rn(__fmul_rn(partial,activation_scales[block*32u/activation_block]),scale);
    },y);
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
    const uint64_t per_group=atlas_rows_per_group(blocks);const uint64_t grid=rows/per_group+(rows%per_group!=0u);
    if(grid>UINT32_MAX)return static_cast<int32_t>(hipErrorInvalidConfiguration);
    const float* x=reinterpret_cast<const float*>(static_cast<const unsigned char*>(input)+io);
    const unsigned char* w=static_cast<const unsigned char*>(weights)+wo;
    // 16-byte loads need a 16-byte aligned input, weight base and row stride (32 columns).
    const bool vector=reinterpret_cast<uintptr_t>(x)%16u==0u && reinterpret_cast<uintptr_t>(w)%16u==0u && columns%32u==0u;
    hipLaunchKernelGGL(packed_f4,dim3(static_cast<uint32_t>(grid)),dim3(ATLAS_DOT_THREADS),0,nullptr,x,activation_scales==nullptr?nullptr:reinterpret_cast<const float*>(static_cast<const unsigned char*>(activation_scales)+ao),activation_block,w,static_cast<const unsigned char*>(scales)+so,columns,rows,vector,reinterpret_cast<float*>(static_cast<unsigned char*>(output)+oo));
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
extern "C" int32_t atlas_hip_expert_gated_product_v1(const void* gate,uint64_t go,const void* up,uint64_t uo,uint64_t n,float limit,uint32_t has_scale,float scale,void* output,uint64_t oo){
    if(has_scale>1u || !std::isfinite(limit) || limit<0.0f || !std::isfinite(scale) || !span(gate,go,n) || !span(up,uo,n) || !span(output,oo,n))return static_cast<int32_t>(hipErrorInvalidValue);
    const float* x=reinterpret_cast<const float*>(static_cast<const unsigned char*>(gate)+go);
    const float* r=reinterpret_cast<const float*>(static_cast<const unsigned char*>(up)+uo);
    float* y=reinterpret_cast<float*>(static_cast<unsigned char*>(output)+oo);
    constexpr uint32_t threads=256u;const uint64_t wanted=n/threads+(n%threads!=0u);
    const uint32_t grid=static_cast<uint32_t>(wanted<65535u?wanted:65535u);
    hipLaunchKernelGGL(gated_product,dim3(grid),dim3(threads),0,nullptr,x,r,n,limit,has_scale!=0u,scale,y);
    return static_cast<int32_t>(hipGetLastError());
}
