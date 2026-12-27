"""Matched single-query attention kernels for the AVX512 host. No model changes."""
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import subprocess
import os
from pathlib import Path
import sys

import torch
from direct_read import constants,FLAGS,SOURCE,DirectDecode,read
from anchor_codec import Image,Layout
from packed import ROOT


def supported():
    p=Path("/proc/cpuinfo")
    if not p.exists() or sys.byteorder!="little":return False
    flags=p.read_text().split("\n\n")[0].lower().split()
    return "avx512f" in flags and "avx512bw" in flags


@lru_cache(maxsize=1)
def compile_code():
    if not supported():raise RuntimeError("requires AVX-512F/BW")
    path=Path(__file__).with_name("read_lanes.cpp")
    version=subprocess.check_output(["g++","--version"]).splitlines()[0]
    sig=sha256(SOURCE.read_bytes()+path.read_bytes()+version+str(FLAGS).encode()).hexdigest()[:16]
    folder=ROOT/".cache"/"direct"/sig
    folder.mkdir(exist_ok=True,parents=True)
    obj=folder/"lanes.so"
    if not obj.is_file():
        tmp=folder/f"lanes-{os.getpid()}.so"
        subprocess.run(["g++",*FLAGS,str(path),"-o",str(tmp)],cwd=folder,check=True)
        tmp.replace(obj)
    lib=ct.CDLL(str(obj))
    p=ct.c_void_p;i=ct.c_int
    a,b=lib.step_packed,lib.step_dense
    a.argtypes=[p,ct.c_size_t,i,i,i,i,p,p,p,p,p,p]
    b.argtypes=[p,i,i,p,i,i,i,p,p,p,p]
    a.restype=b.restype=i
    return a,b,sig


def checked(q,k,v,n):
    h=q.size(0)
    if (q.shape!=(h,4,1,128) or v.shape!=k.shape or k.ndim!=3 or k.size(0)!=h or
         k.size(2)!=128 or not 1<=n<=k.size(1) or any(t.dtype!=torch.float32 or
          not t.is_contiguous() or t.device.type!="cpu" for t in (q,k,v))):
        raise ValueError("requires one CPU query, GQA group size 4")
    return h,torch.empty_like(q)


def packed(img,layer,q,k,v,n):
    h,out=checked(q,k,v,n)
    if (not isinstance(img,Image) or img.fields!=Layout() or not 0<=layer<img.lengths.size(0)
        or h!=img.lengths.size(1) or img.raw.dtype!=torch.uint8 or img.raw.device.type!="cpu"
        or not img.raw.is_contiguous()):raise ValueError("expected 4-bit fixed and 2-bit ordinary positions")
    fn=compile_code()[0]
    vals=(q,k,v,*constants(),out)
    rc=fn(img.raw.data_ptr(),img.size,layer,h,n,k.size(1),*(x.data_ptr() for x in vals))
    if rc:raise ValueError(("bad compact inputs",rc))
    return out


def dense(source,lengths,q,k,v,n):
    h,out=checked(q,k,v,n)
    if (source.ndim!=3 or source.shape[1:]!=(2,128) or lengths.shape!=(h,) or
        lengths.dtype!=torch.int32 or source.dtype not in (torch.bfloat16,torch.float32)
        or any(w.device.type!="cpu" or not w.is_contiguous() for w in (lengths,source))):
        raise ValueError("invalid historical rows")
    fn=compile_code()[1]
    rc=fn(source.data_ptr(),len(source),source.element_size(),lengths.data_ptr(),h,n,k.size(1),
          q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr())
    if rc:raise ValueError(("bad dense inputs",rc))
    return out


class Step:
    def __init__(self,original):self.head=original

    def apply(self,q,k,v,step,out):
        item=self.head
        if len(step)!=1 or q.size(1)!=4 or item.img.fields!=Layout():
            return item.apply(q,k,v,step,out)
        off=int(step[0])
        block=slice(item.index*item.h,(item.index+1)*item.h)
        item.keys[:,off].copy_(k[block,0])
        item.vals[:,off].copy_(v[block,0])
        out[block]=packed(item.img,item.layer,q[block].contiguous(),item.keys,item.vals,off+1)


class PackedSteps(DirectDecode):
    def __init__(self,images,room):
        super().__init__(images,room)
        if supported():
            self.layers=[[Step(item) for item in group] for group in self.layers]
