import time, math, numpy as np
from collections import Counter
from lexicon.bond import keys_for

t0=time.time()
def load(p):
    with open(p) as f: return f.read().split()
train=load("data/wt2_train.txt"); valid=load("data/wt2_valid.txt")
cnt=Counter(train); V=20000
vocab=["<unk>"]+[w for w,_ in cnt.most_common(V)]
stoi={}
for i,w in enumerate(vocab): stoi.setdefault(w,i)
tr=np.array([stoi.get(w,0) for w in train],dtype=np.int32)
va=np.array([stoi.get(w,0) for w in valid],dtype=np.int32)
rng=np.random.default_rng(20261224)
marks=rng.integers(0,2**63,size=len(vocab),dtype=np.uint64)*np.uint64(2)+rng.integers(0,2,size=len(vocab),dtype=np.uint64)
K=5
N=len(tr)

def build(uk, uw, un):
    kchg=np.empty(len(uk),dtype=bool); kchg[0]=True; kchg[1:]=uk[1:]!=uk[:-1]
    kstart=np.flatnonzero(kchg)
    kidx=np.repeat(np.arange(len(uk[kstart])), np.diff(np.append(kstart,len(uk))))
    coord=kidx.astype(np.int64)*(1<<32)+uw.astype(np.int64)
    tab=dict(U=uk[kstart],coord=coord,cnt=un.astype(np.float64))
    tot=np.add.reduceat(un.astype(np.int64),kstart).astype(np.float64)
    tab['tot']=tot
    tab['ndist']=np.diff(np.append(kstart,len(uk))).astype(np.float64)
    for name,fn in (('n1',lambda c: c==1),('n2',lambda c: c==2),('n3',lambda c: c>=3)):
        tab[name]=np.add.reduceat(np.where(fn(un),1,0).astype(np.float64),kstart)
    tab['D']=discounts(un)
    return tab

def discounts(un):
    n1=float((un==1).sum()); n2=float((un==2).sum()); n3=float((un==3).sum()); n4=float((un==4).sum())
    if min(n1,n2,n3,n4)==0: return (0.5,1.0,1.5)
    Y=n1/(n1+2*n2)
    D1=1-2*Y*n2/n1; D2=2-3*Y*n3/n2; D3=3-4*Y*n4/n3
    return (max(D1,0.05),max(D2,0.1),max(D3,0.1))

def raw_table(k):
    kk,ww=keys_for(tr,k,marks)
    ar=np.lexsort((ww,kk)); sk=kk[ar]; sw=ww[ar]
    chg=np.empty(len(sk),dtype=bool); chg[0]=True; chg[1:]=(sk[1:]!=sk[:-1])|(sw[1:]!=sw[:-1])
    s=np.flatnonzero(chg)
    return build(sk[s],sw[s],np.diff(np.append(s,len(sk))).astype(np.int32))

def cont_table(k):
    kk_all,_=keys_for(tr,k,marks)
    kk=kk_all[1:]; nxt=tr[k+1:]; prev=tr[:N-k-1]
    dt=np.dtype([('k',np.uint64),('w',np.int32),('u',np.int32)])
    a=np.empty(len(kk),dtype=dt); a['k']=kk; a['w']=nxt; a['u']=prev
    u=np.unique(a)
    same=np.empty(len(u),dtype=bool); same[0]=False
    same[1:]=(u['k'][1:]==u['k'][:-1])&(u['w'][1:]==u['w'][:-1])
    s=np.flatnonzero(~same)
    return build(u['k'][s],u['w'][s],np.diff(np.append(s,len(u))).astype(np.int32))

tabs={}; tabs[K]=raw_table(K); print("raw K %.0fs"%(time.time()-t0))
for k in range(1,K): tabs[k]=cont_table(k); print("cont",k,"%.0fs"%(time.time()-t0))
# unigram continuation distribution
dt=np.dtype([('u',np.int32),('w',np.int32)])
a=np.empty(N-1,dtype=dt); a['u']=tr[:-1]; a['w']=tr[1:]
u=np.unique(a); uw=u['w']
uni_cont=np.bincount(uw,minlength=len(vocab)).astype(np.float64)
P0=uni_cont/uni_cont.sum()
print("unigram cont done %.0fs"%(time.time()-t0))

def lookup(tab, kk, ww):
    U=tab['U']; coord=tab['coord']
    idx=np.searchsorted(U,kk).astype(np.int64)
    ok=idx<len(U); ok[ok]=U[idx[ok]]==kk[ok]
    target=idx*(1<<32)+ww.astype(np.int64)
    pos=np.clip(np.searchsorted(coord,target),0,len(coord)-1)
    hit=ok&(coord[pos]==target)
    idxc=np.clip(idx,0,len(U)-1)
    c=np.where(hit,tab['cnt'][pos],0.0)
    return ok, idxc, c

L=len(va)-1-K; tgt=va[K+1:K+1+L]
cols={}
for k in range(1,K+1):
    kk,ww=keys_for(va,k,marks)
    ok,idxc,c=lookup(tabs[k],kk,ww)
    off=K-(k-1)
    sl=slice(off,off+L)
    tab=tabs[k]
    cols[k]=dict(c=c[sl],tot=np.where(ok[sl],tab['tot'][idxc[sl]],0.0),
                 n1=np.where(ok[sl],tab['n1'][idxc[sl]],0.0),n2=np.where(ok[sl],tab['n2'][idxc[sl]],0.0),
                 n3=np.where(ok[sl],tab['n3'][idxc[sl]],0.0),D=tab['D'])
print("val lookups %.0fs"%(time.time()-t0))

def ppl():
    p=P0[tgt].copy()
    for k in range(1,K+1):
        col=cols[k]; tot=col['tot']; c=col['c']; D1,D2,D3=col['D']
        D=np.where(c==1,D1,np.where(c==2,D2,D3))
        nz=tot>0
        gamma=(D1*col['n1']+D2*col['n2']+D3*col['n3'])/np.where(nz,tot,1.0)
        term=np.where(c>0,np.maximum(c-D,0.0)/np.where(nz,tot,1.0),0.0)
        pnew=term+gamma*p
        p=np.where(nz,pnew,p)
    return float(np.exp(-np.log(np.clip(p,1e-300,None)).mean()))
print("KN ppl %.1f"%ppl())
for k in range(1,K+1): print("D at k=%d"%k, tabs[k]['D'])

for k in range(1,K+1):
    t=tabs[k]
    print("k",k,"nkeys",len(t["U"]),"ncells",len(t["coord"]),"n1",int(t["n1"].sum()),"n2",int(t["n2"].sum()),"n3plus",int(t["n3"].sum()),"tot",int(t["tot"].sum()))
print("P0 top", [(vocab[i], round(float(P0[i]),5)) for i in np.argsort(-P0)[:6]])
print("P0[0]", P0[0], "sum", P0.sum())
