import sys; sys.path.insert(0,".")
import numpy as np
from lexicon.model import Lexicon
from lexicon import bond as B
from lexicon.store import read_entries
m=Lexicon.load("data/wt2.lex", cache=8192); h=m.h; V=m.V
ent=read_entries(m.pager,h["bond_root"]); U=ent["key"].astype(np.uint64)
nc=ent["b"].astype(np.int64); celloff=ent["a"].astype(np.int64); tot=ent["c"].astype(float)
n1=ent["d"].astype(float); n2=ent["e"].astype(float); n3=ent["f"].astype(float); n4=ent["g"].astype(float); n3p=ent["i"].astype(float)
raw=m.pager.span(h["bcells_off"]*4096, int(h["n_bcells"])*8); cells=np.frombuffer(raw,dtype=np.uint32)
cw=cells[0::2].astype(np.int64); cc=cells[1::2].astype(float)
kidx=np.repeat(np.arange(len(U),dtype=np.int64), nc); coord=kidx*(1<<32)+cw
print("coord sorted", bool(np.all(coord[1:]>coord[:-1])))
P0=m.p0(); K=5
stoi={m.word(i):i for i in range(1,V+1)}
va=np.array([stoi.get(w,0) for w in open("data/wt2_train.txt").read().split()[:300000]],dtype=np.int32)
def disc(ix):
    a,b,c,d=n1[ix],n2[ix],n3[ix],n4[ix]; ok=(a>0)&(b>0)&(c>0)&(d>0)
    Y=np.where(ok,a/np.maximum(a+2*b,1),0.0)
    D1=np.maximum(np.where(ok,1-2*Y*b/np.maximum(a,1),0.5),0.05)
    D2=np.maximum(np.where(ok,2-3*Y*c/np.maximum(b,1),1.0),0.1)
    D3=np.maximum(np.where(ok,3-4*Y*d/np.maximum(c,1),1.5),0.1)
    return D1,D2,D3
L=len(va)-1-K; tgt=va[K+1:K+1+L]
for Kuse in [1,2,3,4,5]:
    p=P0[tgt].copy()
    for k in range(1,Kuse+1):
        kk,ww=B.keys_for(va,k,m.marks)
        idx=np.searchsorted(U,kk).astype(np.int64); ok=idx<len(U); ok[ok]=U[idx[ok]]==kk[ok]
        target=idx*(1<<32)+ww.astype(np.int64)
        pos=np.clip(np.searchsorted(coord,target),0,len(coord)-1)
        hit=ok&(coord[pos]==target); idxc=np.clip(idx,0,len(U)-1)
        c=np.where(hit,cc[pos],0.0); idxc=idxc
        off=K-(k-1); sl=slice(off,off+L)
        c=c[sl]; idxc=idxc[sl]; ok=ok[sl]
        t=np.where(ok,tot[idxc],0.0); nz=t>0
        D1,D2,D3=disc(idxc); D=np.where(c==1,D1,np.where(c==2,D2,D3))
        gamma=(D1*n1[idxc]+D2*n2[idxc]+D3*n3p[idxc])/np.where(nz,t,1.0)
        term=np.where(c>0,np.maximum(c-D,0.0)/np.where(nz,t,1.0),0.0)
        p=np.where(nz,term+gamma*p,p)
    print("train ppl Kuse",Kuse, round(float(np.exp(-np.log(np.clip(p,1e-300,None)).mean())),1))
# inspect one k=5 key: counts of cells
kk,ww=B.keys_for(va,5,m.marks)
for j in [1000,5000,20000]:
    key=kk[j]; idx=int(np.searchsorted(U,np.uint64(key)))
    e=m.bond_entry(int(key)); print("j",j,"key hit",bool(U[idx]==key),"entry",e[:9])
    w,c=m.bond_cells(int(e[0]),int(e[1])); print("   cells", len(w), "sum c", int(c.sum()), "tot", e[2], "target", int(ww[j]), "in cells", int(ww[j]) in set(int(x) for x in w))
