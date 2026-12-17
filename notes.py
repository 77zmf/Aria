"""Aria v0.1.1 的因果主干。输入是两行谱，列按十六分格排列，没有人工统计维度。"""
import os,sys
for var in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var]='1'
from material import *
import mlx.core as mx
# ARIA_DEVICE=cpu 退回旧的单核 CPU 后端。默认用 Apple 芯片的 GPU。
DEVICE=os.environ.get('ARIA_DEVICE','gpu')
if DEVICE not in ('cpu','gpu'):raise ValueError('ARIA_DEVICE must be cpu or gpu')
mx.set_default_device(mx.gpu if DEVICE=='gpu' else mx.cpu)
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten,tree_unflatten
mx.set_cache_limit((512 if DEVICE=='gpu' else 24)*1024**2)
SEED=131218
BOS=177
EOS=90
W=48
SPAN=16
WINDOW=160
BATCH=6
class Relation(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.RMSNorm(W)
        self.join=nn.Linear(W*4,W)
        self.project=nn.Linear(W,W)
    def __call__(self,raw,h,dist):
        def past(x,d):
            return mx.concatenate([mx.zeros_like(x[:,:d]),x[:,:-d]],axis=1)
        # 当前两端及左右两个子区间。距离2时，输入含第1与3列、第1与2列和第2与3列的信息。
        p=self.norm(h)
        z=mx.concatenate([past(raw,dist),raw,past(p,max(1,dist//2)),p],axis=-1)
        return h+self.project(nn.gelu(self.join(z)))
class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(W,3*W,bias=False)
        self.norm=nn.RMSNorm(W)
        self.out=nn.Linear(W,W)
        self.pos=nn.RoPE(W//3)
    def __call__(self,x):
        b,n,d=x.shape
        z=self.qkv(self.norm(x)).reshape(b,n,3,3,W//3)
        q,k,v=[a.squeeze(2).transpose(0,2,1,3) for a in mx.split(z,3,axis=2)]
        scores=self.pos(q) @ self.pos(k).transpose(0,1,3,2)/4
        times=mx.arange(n)
        a=mx.softmax(mx.where(times[:,None]>=times[None,:],scores,-1e9),axis=-1)
        return x+self.out((a@v).transpose(0,2,1,3).reshape(b,n,d))
class Aria(nn.Module):
    def __init__(self):
        super().__init__()
        self.pitch=nn.Embedding(90,24)
        self.kind=nn.Embedding(4,8)
        self.pair=nn.Linear(64,W)
        self.merge=[Relation() for _ in range(5)]
        self.global_memory=Memory()
        self.control=nn.Linear(W*2,W)
        self.norm=nn.RMSNorm(W)
        self.top=nn.Linear(W,91)
        self.below=nn.Linear(W+32,W)
        self.low=nn.Linear(W,90)
    def event(self,t):
        p=mx.where(t==BOS,89,mx.where(t==0,0,1+(t-1)%88))
        kind=mx.where(t==BOS,3,mx.where(t==0,0,mx.where(t>88,2,1)))
        return mx.concatenate([self.pitch(p),self.kind(kind)],-1)
    def __call__(self,prev,upper,global_on=True):
        # prev[t] 是此前最后一列，upper[t] 仅在计算同一列的下声部时使用。
        b,t,_=prev.shape
        assert t>=SPAN and t%SPAN==0
        raw=self.pair(self.event(prev).reshape(b,t,64))
        h=raw
        for i,layer in enumerate(self.merge):h=layer(raw,h,1<<i)
        summary=self.global_memory(h[:,SPAN-1::SPAN])
        old=mx.concatenate([mx.zeros_like(summary[:,:1]),summary[:,:-1]],axis=1)
        if not global_on:old=mx.zeros_like(old)
        context=mx.broadcast_to(old[:,:,None,:],(b,t//SPAN,SPAN,W)).reshape(b,t,W)
        x=self.norm(h+nn.gelu(self.control(mx.concatenate([context,h],axis=-1))))
        return self.top(x),self.low(nn.gelu(self.below(mx.concatenate([x,self.event(upper)],axis=-1))))
def objective(net,prev,upper,labels):
    a,b=net(prev,upper)
    def ce(z,y):
        return nn.losses.cross_entropy(z,mx.maximum(0,y))*(y>=0)
    return (ce(a,labels[:,:,0])+ce(b,labels[:,:,1])).sum()/mx.maximum(1,(labels>=0).sum())
def actions(a):
    # 休止0，延续1，重新起音2..89。终止只能发生在新列开始前。
    return np.where(a==0,0,np.where(a>88,1,a+1))
class Corpus:
    def __init__(self,part):
        idx=np.load(RUN/(part+'.index.npz'))
        self.ptr=idx['offsets'];self.dual=idx['paired']
        self.f=(RUN/(part+'.notes')).open('rb',buffering=0)
        assert self.ptr[-1]*2==os.fstat(self.f.fileno()).st_size
    def piece(self,i):
        a,b=map(int,self.ptr[i:i+2])
        return np.frombuffer(os.pread(self.f.fileno(),2*(b-a),2*a),dtype='u1').reshape(-1,2).astype('i4')
def passages(a,dual,offset):
    # 每个目标在整首中计一次。随机移动计算边界，避免末尾位置透露答案。
    n=len(a);y=actions(a)
    if not dual:y[:,1]=-1
    start=0;end=offset
    while start<=n:
        left=max(0,end-WINDOW)
        right=min(end,n+1)
        prev=np.zeros((WINDOW,2),'i4');up=np.zeros(WINDOW,'i4')
        target=np.full((WINDOW,2),-1,'i4')
        if not left:prev[0]=BOS
        a0=max(left,1)
        prev[a0-left:right-left]=a[a0-1:right-1]
        up[:min(n,right)-left]=a[left:right,0]
        target[start-left:min(n,right)-left]=y[start:min(n,right)]
        if right>n:target[n-left,0]=EOS
        yield prev,up,target
        start=right;end+=WINDOW//2
def pack(rows):return tuple(mx.array(np.stack(t)) for t in zip(*rows))
