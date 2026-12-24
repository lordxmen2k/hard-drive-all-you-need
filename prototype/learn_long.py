import collections, math, time, numpy as np
rng=np.random.default_rng(0); t0=time.time()
def load(p):
    with open(p) as f: return f.read().split()
tr=load("data/wt2_train.txt"); va=load("data/wt2_valid.txt")
cnt=collections.Counter(tr); Vlist=[w for w,_ in cnt.most_common(20000)]
stoi={w:i for i,w in enumerate(Vlist)}; V=len(Vlist)+1; unk=V-1
tr=np.array([stoi.get(w,unk) for w in tr],dtype=np.int32)
va=np.array([stoi.get(w,unk) for w in va],dtype=np.int32)
d=64; B=256; steps=6000; lr0=0.002
Phi=rng.normal(0,0.05,(V,d)).astype(np.float32); Psi=rng.normal(0,0.05,(V,d)).astype(np.float32)
mP=np.zeros_like(Phi); vP=np.zeros_like(Phi); mQ=np.zeros_like(Psi); vQ=np.zeros_like(Psi)
b1,b2,eps=0.9,0.999,1e-8
N=len(tr)-2
def evalppl(n=10000):
    lp=0.0
    for s in range(0,n,512):
        u=va[s:s+512]; v=va[s+1:s+513]
        lo=Psi[u]@Phi.T; lo-=lo.max(1,keepdims=True); e=np.exp(lo); pr=e/e.sum(1,keepdims=True)
        lp+=float(np.log(np.clip(pr[np.arange(len(v)),v],1e-12,1)).sum())
    return math.exp(-lp/n)
for t in range(1,steps+1):
    lr=lr0*0.5*(1+math.cos(math.pi*t/steps))
    idx=rng.integers(0,N,B); u=tr[idx]; v=tr[idx+1]
    ctx=Psi[u]
    logits=ctx@Phi.T; logits-=logits.max(1,keepdims=True)
    e=np.exp(logits); p=e/e.sum(1,keepdims=True)
    g=p; g[np.arange(B),v]-=1.0; g/=B
    gPhi=g.T@ctx; gctx=g@Phi
    gPsi=np.zeros_like(Psi); np.add.at(gPsi,u,gctx)
    for Pm,gm,m,vm in ((Phi,gPhi,mP,vP),(Psi,gPsi,mQ,vQ)):
        m*=b1; m+=(1-b1)*gm; vm*=b2; vm+=(1-b2)*gm*gm
        mh=m/(1-b1**t); vh=vm/(1-b2**t)
        Pm-=lr*mh/(np.sqrt(vh)+eps)
    if t%1000==0:
        print("step %d ppl %.1f %.0fs"%(t,evalppl(),time.time()-t0), flush=True)
print("final ppl %.1f"%evalppl(), flush=True)
np.save("prototype/phi_learned.npy",Phi); np.save("prototype/psi_learned.npy",Psi)
