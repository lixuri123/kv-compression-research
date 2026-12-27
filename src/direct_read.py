"""Read packed historical KV directly. Newly supplied tokens remain in FP32."""
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import torch
from anchor_codec import Image
from vector_codec import levels
from codec import rotation
from cpu_decode import CPUDecode
from packed import ROOT

FLAGS=["-std=c++17","-march=native","-O3","-Wall","-Wextra","-fPIC","-ffp-contract=fast",
       "-fopenmp-simd","-fstack-usage","-shared"]
SOURCE=Path(__file__).with_name("read_compact.cpp")


@lru_cache(maxsize=1)
def build():
    if sys.byteorder!="little":raise RuntimeError("this reader needs a little endian host")
    compiler=subprocess.check_output(["g++","--version"]).splitlines()[0]
    sig=hashlib.sha256(SOURCE.read_bytes()+compiler+str(FLAGS).encode()).hexdigest()[:16]
    out=ROOT/".cache"/"direct"/sig
    out.mkdir(exist_ok=True,parents=True)
    library=out/"read.so"
    if not library.is_file():
        tmp=out/f"read-{os.getpid()}.so"
        subprocess.run(["g++",*FLAGS,str(SOURCE),"-o",str(tmp)],cwd=out,check=True)
        tmp.replace(library)
    lib=ct.CDLL(str(library))
    fn=lib.compact_attention
    fn.argtypes=[ct.c_void_p,ct.c_size_t]+[ct.c_int]*6+[ct.c_void_p]*6
    fn.restype=ct.c_int
    return fn,library


@lru_cache(maxsize=1)
def constants():
    lut=torch.zeros(3,16,dtype=torch.float32)
    for b in (2,3,4):lut[b-2,:2**b]=levels(b)
    signs=rotation(torch.device("cpu"))[:,0].sign().contiguous()
    return lut,signs


def read(image,layer,q,k,v,off):
    if not isinstance(image,Image):raise TypeError("expected AnchorImage")
    if q.ndim!=4 or k.ndim!=3 or v.shape!=k.shape:raise ValueError("GQA dimensions")
    h,g,t,d=q.shape
    cap=k.shape[1]
    l,heads=image.lengths.shape
    if (d!=128 or k.shape!=(h,cap,d) or h!=heads or not 0<=layer<l or off<0 or
        not 1<=t<=cap-off or not 1<=g<=128 or not 1<=cap<=1000000):
        raise ValueError("GQA geometry")
    if any(w.device.type!="cpu" or w.dtype!=torch.float32 for w in (q,k,v)):
        raise ValueError("FP32 CPU reads only")
    if image.raw.dtype!=torch.uint8 or image.raw.device.type!="cpu" or not image.raw.is_contiguous():
        raise ValueError("compact source")
    fn,_=build()
    out=torch.empty(q.shape,dtype=torch.float32)
    buf=(q.contiguous(),k.contiguous(),v.contiguous(),*constants(),out)
    err=fn(image.raw.data_ptr(),image.size,layer,h,g,t,off,cap,*(x.data_ptr() for x in buf))
    if err:raise ValueError("compact attention rejected input",err)
    return out


class DirectHead:
    def __init__(self,index,layer,img,capacity):
        self.index=index
        self.layer=layer
        self.img=img
        self.h=img.lengths.shape[1]
        self.keys=torch.empty((self.h,capacity,128),dtype=torch.float32)
        self.vals=torch.empty_like(self.keys)

    def apply(self,q,k,v,step,out):
        t=len(step)
        at=int(step[0])
        ix=slice(self.index*self.h,(self.index+1)*self.h)
        self.keys[:,at:at+t].copy_(k[ix])
        self.vals[:,at:at+t].copy_(v[ix])
        out[ix]=read(self.img,self.layer,q[ix],self.keys,self.vals,at)


class DirectDecode(CPUDecode):
    """Never invoke Image.rows(). The only historical data kept are Image buffers."""
    def __init__(self,images,room):
        if not images or room<1:raise ValueError("empty")
        self.n=len(images)
        self.l,self.h=images[0].lengths.shape
        self.at=0
        self.d=128
        self.room=room
        if any(img.lengths.shape!=(self.l,self.h) for img in images):raise ValueError("geometry")
        self.starts=torch.tensor([img.n+img.fields.tail for img in images])[:,None]
        self.layers=[[DirectHead(j,i,img,room) for j,img in enumerate(images)] for i in range(self.l)]
        self.historical_bytes=sum(img.size for img in images)
        self.live_bytes=sum(b.keys.nbytes+b.vals.nbytes for seq in self.layers for b in seq)
        self.shared_bytes=sum(t.nbytes for t in constants())

