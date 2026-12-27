// Single-step native FP32/BF16 reference. Same calling scale and online softmax,
// using ordinary (nonrotated) dense keys and values. GQA group size is four.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <limits>

namespace {
constexpr int dim=128, group=4;
struct alignas(64) State {
    float y[group][dim],m[group],den[group];
    const float* q;
    void init(const float* z) {
        q=z;
        for(int j=0;j<group;++j) {
            m[j]=-std::numeric_limits<float>::infinity();
            den[j]=0.f;
            std::fill(y[j],y[j]+dim,0.f);
        }
    }
    inline void step(const float* k,const float* v) {
        for(int j=0;j<group;++j) {
            float s=0.f;
            #pragma omp simd reduction(+:s)
            for(int d=0;d<dim;++d)s+=q[j*dim+d]*k[d];
            s*=0.08838834764831844055f;
            if(s>m[j]) {
                float scale=std::exp(m[j]-s);
                den[j]=den[j]*scale+1.f;
                #pragma omp simd
                for(int d=0;d<dim;++d)y[j][d]=y[j][d]*scale+v[d];
                m[j]=s;
            } else {
                float a=std::exp(s-m[j]);
                den[j]+=a;
                #pragma omp simd
                for(int d=0;d<dim;++d)y[j][d]+=a*v[d];
            }
        }
    }
    void end(float* out) const {
        for(int j=0;j<group;++j) {
            #pragma omp simd
            for(int d=0;d<dim;++d)out[j*dim+d]=y[j][d]/den[j];
        }
    }
};
}

extern "C" int dense_decode(const void* history,int total,int bytes,const std::int32_t* lengths,
        int heads,int tail,const float* q,const float* k,const float* v,float* dest) {
    if(!history || !lengths || !q || !k || !v || !dest || (bytes!=2 && bytes!=4) ||
       total<1 || total>8000000 || tail<1 || tail>100000 || heads<1 || heads>128) return 1;
    int offset=0;
    State state;
    alignas(64) float pair[2*dim];
    for(int h=0;h<heads;++h) {
        const int len=lengths[h];
        if(len<1 || len>total-offset)return 2;
        state.init(q+h*group*dim);
        for(int i=0;i<len;++i) {
            std::size_t p=std::size_t(offset+i)*dim*2;
            if(bytes==4) {
                auto src=static_cast<const float*>(history)+p;
                state.step(src,src+dim);
            } else {
                auto src=static_cast<const std::uint16_t*>(history)+p;
                #pragma omp simd
                for(int m=0;m<dim*2;++m) {
                    std::uint32_t bits=std::uint32_t(src[m])<<16;
                    std::memcpy(pair+m,&bits,4);
                }
                state.step(pair,pair+dim);
            }
        }
        for(int i=0;i<tail;++i) {
            std::size_t p=std::size_t(h*tail+i)*dim;
            state.step(k+p,v+p);
        }
        state.end(dest+h*group*dim);
        offset+=len;
    }
    return (offset==total)?0:3;
}
