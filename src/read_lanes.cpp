// Single-query GQA with four shared-query heads on AVX512F + BW.
// Both packed and dense variants use the same reduction and online softmax.
// The existing reader is included unchanged for its BF16 and FWHT primitives.
#include <immintrin.h>
#include "read_compact.cpp"
namespace lanes {
constexpr int G=4, R=128;
using Reg=__m512;
inline Reg zero(){return _mm512_setzero_ps();}
inline Reg splat(float x){return _mm512_set1_ps(x);}
inline Reg load_bf(const unsigned char* p){
    __m256i u=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u),16));
}

struct Packed {
    const unsigned char* bytes;
    Reg table;
    float scale;
    template<int B>
    inline Reg get(int i) const {
        __m512i ix;
        if constexpr(B==2){
            std::int32_t w;
            std::memcpy(&w,bytes+(i/4),4);
            const __m512i shifts=_mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);
            ix=_mm512_srlv_epi32(_mm512_set1_epi32(w),shifts);
            ix=_mm512_and_si512(ix,_mm512_set1_epi32(3));
        }else{
            std::int64_t w;
            std::memcpy(&w,bytes+(i/2),8);
            __m512i pair=_mm512_set1_epi64(w);
            const __m512i part=_mm512_setr_epi32(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1);
            const __m512i shifts=_mm512_setr_epi32(0,4,8,12,16,20,24,28,0,4,8,12,16,20,24,28);
            // Only the low 4 bits enter permutexvar_ps.
            ix=_mm512_srlv_epi32(_mm512_permutexvar_epi32(part,pair),shifts);
        }
        return _mm512_mul_ps(splat(scale),_mm512_permutexvar_ps(ix,table));
    }
};

struct Dense{
    const unsigned char* bytes;
    template<int B>
    inline Reg get(int i) const{
        if constexpr(B==16)return load_bf(bytes+2*i);
        else return _mm512_loadu_ps(bytes+4*i);
    }
};

// Accumulate rotated vectors in compressed coordinates. The value center
// contributes only to ordinary tokens. Rescale the scalar mass with softmax.
struct alignas(64) State {
    float top[G],mass[G],den[G],bias[G];
    float acc[G][R];
    const float* q;
    inline void init(const float* ptr){
        q=ptr;
        for(int j=0;j<G;++j){
            top[j]=-std::numeric_limits<float>::infinity();
            den[j]=mass[j]=bias[j]=0;
            std::fill(acc[j],acc[j]+R,0.f);
        }
    }

    template<int B,bool centered,class Vec>
    inline void add_row(const Vec& key,const Vec& val){
        Reg a=zero(),b=zero(),c=zero(),d=zero();
        for(int i=0;i<R;i+=16){
            Reg x=key.template get<B>(i);
            a=_mm512_fmadd_ps(x,_mm512_loadu_ps(q+i),a);
            b=_mm512_fmadd_ps(x,_mm512_loadu_ps(q+R+i),b);
            c=_mm512_fmadd_ps(x,_mm512_loadu_ps(q+2*R+i),c);
            d=_mm512_fmadd_ps(x,_mm512_loadu_ps(q+3*R+i),d);
        }
        float z[G]={_mm512_reduce_add_ps(a),_mm512_reduce_add_ps(b),
                    _mm512_reduce_add_ps(c),_mm512_reduce_add_ps(d)};
        float w[G];
        for(int j=0;j<G;++j){
            float s=(z[j]+(centered?bias[j]:0.f))*factor;
            if(s>top[j]){
                float p=std::exp(top[j]-s);
                for(int i=0;i<R;i+=16){
                    Reg u=_mm512_load_ps(acc[j]+i);
                    _mm512_store_ps(acc[j]+i,_mm512_mul_ps(splat(p),u));
                }
                den[j]*=p;
                mass[j]*=p;
                top[j]=s;
                w[j]=1.f;
            }else w[j]=std::exp(s-top[j]);
            den[j]+=w[j];
            if constexpr(centered)mass[j]+=w[j];
        }
        Reg wa=splat(w[0]),wb=splat(w[1]),wc=splat(w[2]),wd=splat(w[3]);
        for(int i=0;i<R;i+=16){
            Reg u=val.template get<B>(i);
            _mm512_store_ps(acc[0]+i,_mm512_fmadd_ps(u,wa,_mm512_load_ps(acc[0]+i)));
            _mm512_store_ps(acc[1]+i,_mm512_fmadd_ps(u,wb,_mm512_load_ps(acc[1]+i)));
            _mm512_store_ps(acc[2]+i,_mm512_fmadd_ps(u,wc,_mm512_load_ps(acc[2]+i)));
            _mm512_store_ps(acc[3]+i,_mm512_fmadd_ps(u,wd,_mm512_load_ps(acc[3]+i)));
        }
    }

    template<int B>
    inline void fixed(const Stream& s,int start,int count){
        Reg levels=_mm512_loadu_ps(s.table+(B-2)*16);
        for(int at=start;at<start+count;++at){
            std::size_t off=std::size_t(at)*B*16,g=std::size_t(at)*2;
            Packed k{s.key+off,levels,bf16(s.kgain+g)};
            Packed v{s.val+off,levels,bf16(s.vgain+g)};
            add_row<B,(B==2)>(k,v);
        }
    }
    template<int B>
    inline void dense(const unsigned char* p,int count){
        for(int i=0;i<count;++i,p+=2*R*(B/8))
            add_row<B,false>(Dense{p},Dense{p+R*(B/8)});
    }
    inline void suffix(const float* k,const float* v,int count){
        for(int i=0;i<count;++i,k+=R,v+=R)
            add_row<32,false>(Dense{reinterpret_cast<const Byte*>(k)},Dense{reinterpret_cast<const Byte*>(v)});
    }
};

template<bool compact>
void finish(State& hist,const State& live,const float* signs,const float* center,float* out){
    // Either group can dominate. Never take an exponential of a positive logit.
    for(int j=0;j<G;++j){
        float m=std::max(hist.top[j],live.top[j]);
        float a=std::exp(hist.top[j]-m),b=std::exp(live.top[j]-m);
        float inv=1.f/(hist.den[j]*a+live.den[j]*b);
        if constexpr(compact)fwht(hist.acc[j]);
        for(int d=0;d<R;++d){
            float y=hist.acc[j][d];
            if constexpr(compact)y=y*signs[d]*factor+hist.mass[j]*center[d];
            out[j*R+d]=(y*a+live.acc[j][d]*b)*inv;
        }
    }
}

bool basic(int heads,int tail,int stride,const float* q,const float* k,const float* v,float* dest){
    return heads>0 && heads<=128 && tail>0 && stride>=tail && stride<=1000000 && q && k && v && dest;
}
} // lanes

extern "C" int step_packed(const Byte* raw,std::size_t size,int layer,int heads,int tail,int stride,
     const float* q,const float* k,const float* v,const float* lut,const float* signs,float* dest){
    using namespace lanes;
    if(!basic(heads,tail,stride,q,k,v,dest)||!lut||!signs||!raw||size<64)return 1;
    const int l=integer(raw+8),n=integer(raw+16),total=integer(raw+44);
    if(integer(raw)!=0x334b5641||integer(raw+4)!=1||integer(raw+12)!=heads||
        integer(raw+20)!=R||integer(raw+24)!=4||integer(raw+28)!=4||integer(raw+32)!=4||
        integer(raw+36)!=2||integer(raw+40)!=2||l<1||l>512||layer<0||layer>=l||
        n<5||total<1||total>100000000)return 2;
    for(int i=48;i<64;i+=4)if(integer(raw+i))return 3;
    const int num=l*heads;
    if(size!=64+num*(4+512+12*132)+std::size_t(total)*68)return 4;
    const Byte* counts=raw+64;
    int all=0,base=0;
    for(int i=0;i<num;++i){
        int x=integer(counts+4*i);
        if(x<0||x>n-4||x>total-all)return 5;
        all+=x;
        if(i<layer*heads)base=all;
    }
    if(all!=total)return 6;
    const Byte* centers=counts+num*4;
    const Byte* p=centers+num*512;
    Stream sink,rest,ordinary;
    sink.set(p,4,4,num*4,lut);
    rest.set(p,4,4,num*8,lut);
    ordinary.set(p,2,2,total,lut);
    if(p!=raw+size)return 7;
    alignas(64) float rotated[G*R],ck[R],cv[R];
    State hist,live;
    for(int h=0;h<heads;++h){
        int id=layer*heads+h,len=integer(counts+4*id);
        copy_bf(centers+id*512,ck);
        copy_bf(centers+id*512+256,cv);
        hist.init(rotated);
        const float* u=q+h*G*R;
        for(int j=0;j<G;++j){
            hist.bias[j]=dot(u+j*R,ck);
            for(int i=0;i<R;++i)rotated[j*R+i]=u[j*R+i]*signs[i]*factor;
            fwht(rotated+j*R);
        }
        hist.fixed<4>(sink,id*4,4);
        hist.fixed<2>(ordinary,base,len);
        hist.fixed<4>(rest,id*8,8);
        live.init(u);
        live.suffix(k+std::size_t(h)*stride*R,v+std::size_t(h)*stride*R,tail);
        finish<true>(hist,live,signs,cv,dest+h*G*R);
        base+=len;
    }
    return 0;
}

extern "C" int step_dense(const Byte* input,int total,int bytes,const std::int32_t* counts,
     int heads,int tail,int stride,const float* q,const float* k,const float* v,float* dest){
    using namespace lanes;
    if(!basic(heads,tail,stride,q,k,v,dest)||!input||!counts||total<1||total>8000000||
       (bytes!=2&&bytes!=4))return 1;
    int base=0;
    State hist,live;
    for(int h=0;h<heads;++h){
        int len=counts[h];
        if(len<1||len>total-base)return 2;
        hist.init(q+h*G*R);
        auto pos=input+std::size_t(base)*2*R*bytes;
        if(bytes==2)hist.dense<16>(pos,len);
        else hist.dense<32>(pos,len);
        live.init(q+h*G*R);
        live.suffix(k+std::size_t(h)*stride*R,v+std::size_t(h)*stride*R,tail);
        finish<false>(hist,live,nullptr,nullptr,dest+h*G*R);
        base+=len;
    }
    return base==total?0:3;
}
