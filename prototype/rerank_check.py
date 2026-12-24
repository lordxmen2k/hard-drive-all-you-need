import collections, math, numpy as np
def load(p):
    with open(p) as f: return f.read().split()
tr=load("data/wt2_train.txt"); va=load("data/wt2_valid.txt")
cnt=collections.Counter(tr)
Vlist=[w for w,_ in cnt.most_common(30000)]
stoi={w:i for i,w in enumerate(Vlist)}; V=len(Vlist)+1; unk=V-1
tr=[stoi.get(w,unk) for w in tr]; va=[stoi.get(w,unk) for w in va]
Phi=np.load("prototype/phi.npy"); Psi=np.load("prototype/psi.npy")
big=collections.defaultdict(collections.Counter)
for a,b in zip(tr,tr[1:]): big[a][b]+=1
n=30000
acc_n={b:0 for b in (0,2,5,10,20)}; cov=0; n_ok=0
for i in range(n):
    a=va[i]; t=va[i+1]
    cand=big[a].most_common(40)
    cs=[v for v,_ in cand]; wts=np.array([c for _,c in cand],dtype=float)
    if t not in cs:
        cs=cs+[t]; wts=np.append(wts,0.0)
    cov+= 1 if big[a].get(t,0)>0 else 0
    cos=Phi[cs]@Psi[a]                # amplitudes (cosines)
    base=np.log(wts+1e-9)
    for beta in acc_n:
        sc=base+beta*cos
        if cs[int(np.argmax(sc))]==t: acc_n[beta]+=1
    n_ok+=1
print("positions",n_ok,"target in bigram list: %.3f"%(cov/n_ok))
for b in sorted(acc_n): print("beta=%3d  top1-within-candidates %.4f"%(b,acc_n[b]/n_ok))
# candidate coverage: does cosine alone (over full vocab) put target in top-50?
hit=0
for i in range(2000):
    s=Phi@Psi[va[i]]; top=np.argpartition(-s,50)[:50]
    hit+= 1 if va[i+1] in top else 0
print("cosine top50 recall (2000 pos): %.3f"%(hit/2000))
