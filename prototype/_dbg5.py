import sys; sys.path.insert(0,".")
import numpy as np
from lexicon.model import Lexicon, bond_of
from lexicon import bond as B
from lexicon.store import read_entries
m=Lexicon.load("data/wt2.lex", cache=8192)
V=m.V; stoi={m.word(i):i for i in range(1,V+1)}
va=np.array([stoi.get(w,0) for w in open("data/wt2_valid.txt").read().split()],dtype=np.int32)
ent=read_entries(m.pager,m.h["bond_root"]); U=ent["key"].astype(np.uint64)
nc=ent["b"].astype(np.int64); celloff=ent["a"].astype(np.int64)
tot=ent["c"].astype(float); n1=ent["d"].astype(float); n2=ent["e"].astype(float); n3=ent["f"].astype(float); n4=ent["g"].astype(float)
raw=m.pager.span(m.h["bcells_off"]*4096, int((celloff+nc).max())*8); cells=np.frombuffer(raw,dtype=np.uint32)
cw=cells[0::2].astype(np.int64); cc=cells[1::2].astype(float)
kidx=np.repeat(np.arange(len(U),dtype=np.int64), nc); coord=kidx*(1<<32)+cw
K=5; P0=m.p0()
for t in [100, 5000, 20000]:
    tgt=int(va[t+1]); p=P0[tgt]; line=[]
    for k in range(1,K+1):
        kk,ww=B.keys_for(va,k,m.marks)
        j=t+1-k
        key=kk[j]; assert int(key)==bond_of([int(x) for x in va[t-k+1:t+1]], m.marks)
        idx=int(np.searchsorted(U,np.uint64(key)))
        ok = idx<len(U) and int(U[idx])==int(key)
        target=idx*(1<<32)+tgt
        pos=int(np.clip(np.searchsorted(coord,target),0,len(coord)-1))
        c = cc[pos] if (ok and coord[pos]==target) else 0.0
        tt = tot[idx] if ok else 0.0
        a,b,cc3,d=n1[idx],n2[idx],n3[idx],n4[idx]
        okl=(a>0)&(b>0)&(cc3>0)&(d>0)
        Y=a/(a+2*b) if okl else 0.0
        D1=max(1-2*Y*b/max(a,1),0.05) if okl else 0.5
        D2=max(2-3*Y*cc3/max(b,1),0.1) if okl else 1.0
        D3=max(3-4*Y*d/max(cc3,1),0.1) if okl else 1.5
        D = D1 if c==1 else (D2 if c==2 else D3)
        gamma=(D1*a+D2*b+D3*cc3)/max(tt,1.0)
        term=max(c-D,0)/max(tt,1.0) if tt>0 else 0.0
        if tt>0: p=term+gamma*p
        line.append((k, ok, c, tt, round(p,6)))
    r=m.ladder([int(x) for x in va[t+1-K:t+1]])
    print(t, "tgt",m.word(tgt), line)
    print("    paged p[tgt]", round(float(r["p"][tgt]),6), "sum", round(float(r["p"].sum()),4))
