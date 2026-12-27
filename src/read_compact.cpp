// Direct CPU attention on a single AnchorImage. No expansion of the historical rows.
// The caller validates the buffer with Image.parse. Verify the layout again here.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <cstddef>

namespace {
constexpr int D=128, Tile=8;
constexpr float factor=0.08838834764831844055f;
using Byte=unsigned char;

inline int integer(const Byte* p) {
    std::int32_t x;
    std::memcpy(&x,p,sizeof x);
    return x;
}
inline float bf16(const Byte* p) {
    std::uint16_t word;
    std::memcpy(&word,p,2);
    std::uint32_t raw=std::uint32_t(word)<<16;
    float f;
    std::memcpy(&f,&raw,4);
    return f;
}
inline void copy_bf(const Byte* p,float* y) {
    #pragma omp simd
    for(int j=0;j<D;++j) y[j]=bf16(p+2*j);
}
inline float dot(const float* q,const float* x) {
    float a=0.0f;
    #pragma omp simd reduction(+:a)
    for(int i=0;i<D;++i) a+=q[i]*x[i];
    return a;
}
inline void add(float* acc, const float* x, float scale) {
    #pragma omp simd
    for(int i=0;i<D;++i) acc[i]+=scale*x[i];
}
inline void fwht(float* x) {
    for(int w=1;w<D;w*=2)
        for(int j=0;j<D;j+=w*2) {
            #pragma omp simd
            for(int a=0;a<w;++a) {
                const float u=x[j+a],v=x[j+a+w];
                x[j+a]=u+v;
                x[j+a+w]=u-v;
            }
        }
}

// State of one query. Keep direct, rotated and centered contributions separate.
struct alignas(64) Row {
    float direct[D],rot[D],qr[D];
    const float* q;
    float highest,denom,mass,bias;
    int last;

    void init(const float* src,const float* center,const float* signs,int t) {
        q=src;
        last=t;
        highest=-std::numeric_limits<float>::infinity();
        denom=mass=0;
        bias=dot(q,center);
        #pragma omp simd
        for(int j=0;j<D;++j) {
            direct[j]=rot[j]=0;
            qr[j]=src[j]*signs[j]*factor;
        }
        fwht(qr);
    }
    inline void use(const float* k,const float* v,bool rotate,bool centered) {
        float s=dot(rotate?qr:q,k);
        s=(s+(centered?bias:0.f))*factor;
        float w=1.f;
        if(s>highest) {
            float z=std::exp(highest-s);
            #pragma omp simd
            for(int j=0;j<D;++j) {
                direct[j]*=z;
                rot[j]*=z;
            }
            mass*=z;
            denom*=z;
            highest=s;
        } else w=std::exp(s-highest);
        denom+=w;
        if(centered)mass+=w;
        add(rotate?rot:direct,v,w);
    }
    void end(float* out,const float* center,const float* signs) {
        fwht(rot);
        #pragma omp simd
        for(int j=0;j<D;++j)
            out[j]=(direct[j]+rot[j]*(signs[j]*factor)+mass*center[j])/denom;
    }
};

template<int Bits>
inline void load_code(const Byte* code,float gain,const float* lut,float* out) {
    // Low two bits then the optional third bit plane. Four-bit uses nibbles.
    #pragma omp simd
    for(int j=0;j<D;++j) {
        int index;
        if constexpr(Bits==4) index=(code[j>>1]>>(4*(j&1)))&15;
        else {
            index=(code[j>>2]>>(2*(j&3)))&3;
            if constexpr(Bits==3) index|=((code[32+(j>>3)]>>(j&7))&1)<<2;
        }
        out[j]=gain*lut[index];
    }
}
struct Stream {
    int kbits,vbits;
    const Byte *key,*kgain,*val,*vgain;
    const float* table;

    static bool valid(int b) { return b==2 || b==3 || b==4 || b==16; }
    static std::size_t price(int k,int v) {
        return (k==16 && v==16)?512:16*(k+v)+4;
    }
    void set(const Byte*& p,int k,int v,int count,const float* lut) {
        kbits=k; vbits=v;
        key=p;
        table=lut;
        if(k==16) {
            kgain=vgain=val=nullptr;
            p+=std::size_t(count)*512;
        } else {
            p+=std::size_t(count)*k*16;
            kgain=p; p+=std::size_t(count)*2;
            val=p; p+=std::size_t(count)*v*16;
            vgain=p; p+=std::size_t(count)*2;
        }
    }
    inline void decode(const Byte* arr,const Byte* gains,int b,std::size_t i,float* out) const {
        float scale=bf16(gains+2*i);
        const float* lut=table+(b-2)*16;
        const Byte* q=arr+i*b*16;
        if(b==2)load_code<2>(q,scale,lut,out);
        else if(b==3)load_code<3>(q,scale,lut,out);
        else load_code<4>(q,scale,lut,out);
    }
    void block(Row* read,int batch,int start,int count,bool centered) const {
        alignas(64) float k[D],v[D];
        for(int j=0;j<count;++j) {
            std::size_t i=start+j;
            if(kbits==16) {
                copy_bf(key+i*512,k);
                copy_bf(key+i*512+256,v);
            } else {
                decode(key,kgain,kbits,i,k);
                decode(val,vgain,vbits,i,v);
            }
            for(int m=0;m<batch;++m)read[m].use(k,v,kbits!=16,centered);
        }
    }
};
}

// Input q is [H,G,T,128]. k and v are [H,capacity,128] FP32 continuation
// slots (already include the T current tokens at [offset,offset+T)).
extern "C" int compact_attention(const Byte* raw,std::size_t size,
        int layer,int heads,int groups,int t,int offset,int capacity,
        const float* q,const float* k,const float* v,
        const float* table,const float* signs,float* out) {
    if(!raw || size<64 || !q || !k || !v || !out || !table || !signs)return 1;
    if(integer(raw)!=0x334b5641 || integer(raw+4)!=1 || integer(raw+20)!=128 ||
       integer(raw+24)!=4)return 2;
    int l=integer(raw+8),h=integer(raw+12),n=integer(raw+16);
    int a=integer(raw+28),b=integer(raw+32),x=integer(raw+36),y=integer(raw+40);
    int total=integer(raw+44);
    for(int i=48;i<64;i+=4)if(integer(raw+i))return 2;
    if(l<1||l>512||layer<0||layer>=l||h!=heads||h<1||h>128||
       !Stream::valid(a)||(b!=0&&!Stream::valid(b))||
       x<2||x>4||y<2||y>4||total<1||n<5)return 3;
    if(groups<1 || groups>128 || offset<0 || t<1 || capacity<1 ||
       offset>capacity || t>capacity-offset || capacity>1000000 || t>65536)return 4;
    const int num=h*l,r=b?8:0;
    std::size_t expected=64+num*(4+512+4*Stream::price(a,a)+r*Stream::price(b,b))+
                         std::size_t(total)*Stream::price(x,y);
    if(size!=expected)return 5;
    const Byte* counts=raw+64;
    int base=0,all=0;
    for(int i=0;i<num;++i) {
        int length=integer(counts+4*i);
        if(length<0 || length>n-4 || length>total-all)return 6;
        all+=length;
        if(i<layer*h)base=all;
    }
    if(all!=total)return 6;
    const Byte* centers=counts+num*4;
    const Byte* p=centers+num*512;
    Stream sink,rest,ord;
    sink.set(p,a,a,num*4,table);
    if(r)rest.set(p,b,b,num*r,table);
    ord.set(p,x,y,total,table);
    if(p!=raw+size)return 7;

    alignas(64) float centerK[D],centerV[D];
    Row rows[Tile];
    for(int u=0;u<h;++u) {
        int id=layer*h+u;
        int len=integer(counts+id*4);
        copy_bf(centers+id*512,centerK);
        copy_bf(centers+id*512+256,centerV);
        for(int begin=0;begin<groups*t;begin+=Tile) {
            int batch=std::min(Tile,groups*t-begin);
            std::size_t index=std::size_t(u)*groups*t+begin;
            int last=-1;
            for(int j=0;j<batch;++j) {
                int pos=offset+(begin+j)%t;
                last=std::max(last,pos);
                rows[j].init(q+(index+j)*D,centerK,signs,pos);
            }
            sink.block(rows,batch,id*4,4,false);
            ord.block(rows,batch,base,len,true);
            if(r)rest.block(rows,batch,id*r,r,false);
            for(int pos=0;pos<=last;++pos) {
                std::size_t z=(std::size_t(u)*capacity+pos)*D;
                for(int j=0;j<batch;++j)
                    if(pos<=rows[j].last)rows[j].use(k+z,v+z,false,false);
            }
            for(int j=0;j<batch;++j)rows[j].end(out+(index+j)*D,centerV,signs);
        }
        base+=len;
    }
    return 0;
}

