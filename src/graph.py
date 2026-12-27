"""Optional CUDA-graph replay of Packed single-token decoding. Each branch remains independent."""
import copy
import torch

class DecodeGraph:
    def __init__(self,model,src,first):
        self.limit=((max(k.size(0) for k in src.ks)*5//4+4095)//4096)*4096
        self.width=8192
        p=self.p=copy.copy(src)
        p.top=[self.width]*p.l
        p.starts=p.starts.clone()
        p.base=p.base.clone()
        p.next=p.next.clone()
        p.cu=p.cu.clone()
        p.offset=torch.tensor(src.offset,dtype=torch.int64,device='cuda')
        p.ks=[k.new_empty((self.limit,1,p.d)) for k in src.ks]
        p.vs=[v.new_empty((self.limit,1,p.d)) for v in src.vs]
        self.load(src)
        self.ids=first.clone()
        self.graph=torch.cuda.CUDAGraph()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                p.offset.fill_(src.offset)
                p.forward(model,self.ids)
        torch.cuda.current_stream().wait_stream(stream)
        p.offset.fill_(src.offset)
        with torch.cuda.graph(self.graph,stream=stream):
            self.out=p.forward(model,self.ids).argmax(-1,keepdim=True)
        p.offset.fill_(src.offset)

    def load(self,src):
        p=self.p
        for x,y in zip(p.ks+p.vs,src.ks+src.vs):
            x[:y.size(0)].copy_(y)
        for dst,org in [(p.next,src.next),(p.cu,src.cu),(p.starts,src.starts),(p.base,src.base)]:
            dst.copy_(org)
        p.offset.fill_(src.offset)

    def step(self,token):
        self.ids.copy_(token)
        self.graph.replay()
        return self.out.clone()


def start(model,packed,ids):
    import os
    if getattr(packed,"intervention",None) is not None:
        return None
    if os.getenv("USE_GRAPHS","0")!='1' or packed.seq+packed.capacity>8192 or packed.capacity-packed.offset<16:
        return None
    # Alternating pair, RULER and development batches used to re-capture on each
    # switch. Retain a small set of independent graphs under a byte limit.
    key=str(packed.n) if os.getenv("GRAPH_REUSE","1")=="1" else ("single" if packed.n==1 else "batch")
    attr="_decode_graph_"+key
    live=getattr(model,"_decode_cache_order",[])
    if attr in live:
        live.remove(attr)
    graph=getattr(model,attr,None)
    if graph and (graph.p.n!=packed.n or max(k.size(0) for k in packed.ks)>graph.limit):
        delattr(model,attr)
        del graph
        graph=None
    if graph is None:
        cap=int(os.getenv("GRAPH_CACHE_GIB","10"))*2**30
        used=lambda g: g.limit*2*g.p.d*2*g.p.l
        possible=(max(k.size(0) for k in packed.ks)*5//4+4096)*2*packed.d*2*packed.l
        while live and (len(live)>=4 or possible+sum(used(getattr(model,a)) for a in live)>cap):
            delattr(model,live.pop(0))
        graph=DecodeGraph(model,packed,ids)
        setattr(model,attr,graph)
    else: graph.load(packed)
    live.append(attr)
    model._decode_cache_order=live
    return graph

