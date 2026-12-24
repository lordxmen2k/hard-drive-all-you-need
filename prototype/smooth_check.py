import time, math, numpy as np
from collections import Counter
from lexicon.bond import keys_for

t0=time.time()
def load(p):
    with open(p) as f: return f.read().split()
train=load("data/wt2_train.txt"); valid=load("data/wt2_valid.txt")
cnt=Counter(train); V=20000
vocab=["<unk>"]+[w for w,_ in cnt.most_common(V)]; stoi={w:i for i,w in enumerate(vocab)}; V=len(vocab)
tr=np.array([stoi.get(w,0) for w in train],dtype=np.int32)
va=np.array([stoi.get(w,0) for w in valid],dtype=np.int32)
rng=np.random.default_rng(20261224)
marks=rng.integers(0,2**63,size=V,dtype=np.uint64)*np.uint64(2)+rng.integers(0,2,size=V,dtype=np.uint64)
K=5
allk=[];allw=[]
for k in range(1,K+1):
    kk,ww=keys_for(tr,k,marks); allk.append(kk); allw.append(ww)
allk=np.concatenate(allk); allw=np.concatenate(allw).astype(np.int32)
order=np.lexsort((allw,allk)); sk=allk[order]; sw=allw[order]
chg=np.empty(len(sk),dtype=bool); chg[0]=True; chg[1:]=(sk[1:]!=sk[:-1])|(sw[1:]!=sw[:-1])
starts=np.flatnonzero(chg); uk=sk[starts]; uw=sw[starts]; un=np.diff(np.append(starts,len(sk))).astype(np.int32)
kchg=np.empty(len(uk),dtype=bool); kchg[0]=True; kchg[1:]=uk[1:]!=uk[:-1]
kstart=np.flatnonzero(kchg); U=uk[kstart]
nk=np.diff(np.append(kstart,len(uk)))
kidx=np.repeat(np.arange(len(U)),nk)
coord=kidx.astype(np.int64)*(1<<32)+uw.astype(np.int64)
totals=np.add.reduceat(un.astype(np.int64),kstart)
ndist=nk
print("keys",len(U),"pairs",len(uk),"%.0fs"%(time.time()-t0))
uni=np.bincount(tr,minlength=V).astype(np.float64)+1.0; P0=uni/uni.sum()

def val_arrays(seq):
    L=len(seq)-1-K; tgt=seq[K+1:K+1+L]
    c=[None]*(K+1); n=[None]*(K+1); d=[None]*(K+1)
    for k in range(1,K+1):
        kk,ww=keys_for(seq,k,marks)
        idx=np.searchsorted(U,kk).astype(np.int64)
        ok=idx<len(U); ok[ok]=U[idx[ok]]==kk[ok]
        target=idx*(1<<32)+ww.astype(np.int64)
        pos=np.clip(np.searchsorted(coord,target),0,len(coord)-1)
        hit=ok&(coord[pos]==target)
        cc=np.where(hit,un[pos].astype(np.float64),0.0)
        idxc=np.clip(idx,0,len(U)-1)
        nn=np.where(ok,totals[idxc].astype(np.float64),0.0)
        dd=np.where(ok,ndist[idxc].astype(np.float64),0.0)
        off=K-(k-1)
        c[k]=cc[off:off+L]; n[k]=nn[off:off+L]; d[k]=dd[off:off+L]
    return c,n,d,tgt
c,n,d,tgt=val_arrays(va)
print("val arrays %.0fs"%(time.time()-t0))

def ppl_dir(al):
    p=P0[tgt].copy()
    for k in range(1,K+1):
        a=al[k]; nz=n[k]>0
        p[nz]=(c[k][nz]+a*p[nz])/(n[k][nz]+a)
    return float(np.exp(-np.log(np.clip(p,1e-300,None)).mean()))

def ppl_abs(D):
    p=P0[tgt].copy()
    for k in range(1,K+1):
        nz=n[k]>0
        pmax=np.maximum(c[k][nz]-D[k],0.0)/n[k][nz]
        lam=(D[k]*d[k][nz])/n[k][nz]
        p[nz]=pmax+lam*p[nz]
    return float(np.exp(-np.log(np.clip(p,1e-300,None)).mean()))

def ppl_wb(lam):
    p=P0[tgt].copy()
    for k in range(1,K+1):
        nz=n[k]>0
        p[nz]=(c[k][nz]+lam[k]*d[k][nz]*p[nz])/(n[k][nz]+lam[k]*d[k][nz])
    return float(np.exp(-np.log(np.clip(p,1e-300,None)).mean()))

al=[0]+[1.0]*K
for k in range(1,K+1):
    best=(1e18,None)
    for a in [1,2,5,10,20,50,100,200,400,800,1600,3200]:
        al[k]=a; v=ppl_dir(al)
        if v<best[0]: best=(v,a)
    al[k]=best[1]; print("dirichlet k=%d a=%s ppl=%.1f"%(k,best[1],best[0]))
print("dirichlet final %.1f"%ppl_dir(al))
D=[0]+[0.5]*K
for k in range(1,K+1):
    best=(1e18,None)
    for x in [0.2,0.4,0.5,0.6,0.7,0.75,0.8,0.85,0.9,0.95,1.0]:
        D[k]=x; v=ppl_abs(D)
        if v<best[0]: best=(v,x)
    D[k]=best[1]; print("absdisc k=%d D=%s ppl=%.1f"%(k,best[1],best[0]))
print("absdisc final %.1f"%ppl_abs(D))
lam=[0]+[1.0]*K
for k in range(1,K+1):
    best=(1e18,None)
    for x in [0.1,0.2,0.3,0.5,0.7,1.0,1.5,2.0,3.0]:
        lam[k]=x; v=ppl_wb(lam)
        if v<best[0]: best=(v,x)
    lam[k]=best[1]; print("wb k=%d lam=%s ppl=%.1f"%(k,best[1],best[0]))
print("wb final %.1f"%ppl_wb(lam),"%.0fs"%(time.time()-t0))
np.savez("prototype/val_counts.npz",c=np.array(c[1:]),n=np.array(n[1:]),d=np.array(d[1:]),tgt=tgt,P0=P0)
