import sys; sys.path.insert(0,".")
import numpy as np
from lexicon.model import Lexicon
from lexicon import bond as B
from lexicon.store import read_entries
m=Lexicon.load("data/wt2.lex", cache=8192); h=m.h; V=m.V; K=h["K"]
ent=read_entries(m.pager,h["bond_root"]); U=ent["key"].astype(np.uint64)
nc=ent["b"].astype(np.int64); off=ent["a"].astype(np.int64); tot=ent["c"].astype(float)
n1=ent["d"].astype(float); n2=ent["e"].astype(float); n3p=ent["f"].astype(float)
raw=m.pager.span(h["bcells_off"]*4096, int(h["n_bcells"])*8); cells=np.frombuffer(raw,dtype=np.uint32)
cw=cells[0::2].astype(np.int64); cc=cells[1::2].astype(float)
kidx=np.repeat(np.arange(len(U),dtype=np.int64), nc); coord=kidx*(1<<32)+cw
# per-key n3exact from cells (cells ordered by key)
cs=np.r_[0, np.cumsum(nc)[:-1]]
n3x=np.add.reduceat((cc==3).astype(float), cs)
n3pp=np.add.reduceat((cc>=3).astype(float), cs)
print("check n3plus match:", bool(np.all(n3pp==n3p)), "keys", len(U))
P0=m.p0(); stoi={m.word(i):i for i in range(1,V+1)}
va=np.array([stoi.get(w,0) for w in open("data/wt2_valid.txt").read().split()],dtype=np.int32)
L=len(va)-1-K; tgt=va[K+1:K+1+L]
def run(use_n3x):
    p=P0[tgt].copy()
    for k in range(1,K+1):
        kk,ww=B.keys_for(va,k,m.marks)
        idx=np.searchsorted(U,kk).astype(np.int64); ok=idx<len(U); ok[ok]=U[idx[ok]]==kk[ok]
        target=idx*(1<<32)+ww.astype(np.int64); pos=np.searchsorted(coord,target); posc=np.clip(pos,0,len(coord)-1)
        hit=ok&(coord[posc]==target); idxc=np.clip(idx,0,len(U)-1)
        c=np.where(hit,cc[posc],0.0)
        s=K-k+1; sl=slice(s,s+L); c=c[sl]; idxc=idxc[sl]; ok=ok[sl]
        t=np.where(ok,tot[idxc],0.0); nz=t>0
        D1,D2,D3=h["D"][k-1]
        D=np.where(c==1,D1,np.where(c==2,D2,D3))
        n3k = n3x[idxc] if use_n3x else n3p[idxc]
        gamma=(D1*n1[idxc]+D2*n2[idxc]+D3*n3k)/np.where(nz,t,1.0)
        term=np.where(c>0,np.maximum(c-D,0.0)/np.where(nz,t,1.0),0.0)
        p=np.where(nz,term+gamma*p,p)
    return float(np.exp(-np.log(np.clip(p,1e-300,None)).mean()))
print("gamma n3plus (normalised):", round(run(False),1))
print("gamma n3exact (prototype):", round(run(True),1))
