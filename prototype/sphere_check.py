import collections, math, time, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import svds

t0=time.time()
def load(p):
    with open(p) as f: return f.read().split()
tr=load("data/wt2_train.txt"); va=load("data/wt2_valid.txt")
cnt=collections.Counter(tr)
Vlist=[w for w,_ in cnt.most_common(30000)]
stoi={w:i for i,w in enumerate(Vlist)}
V=len(Vlist)+1; unk=V-1
def norm(ws): return [stoi.get(w,unk) for w in ws]
tr=norm(tr); va=norm(va)
N=len(tr)
rows=[];cols=[]
for a,b in zip(tr,tr[1:]):
    rows.append(a); cols.append(b)
A=coo_matrix((np.ones(len(rows),dtype=np.float32),(rows,cols)),shape=(V,V)).tocsr()
A.sum_duplicates()
print("A nnz",A.nnz,"%.1fs"%(time.time()-t0))
rowsum=np.asarray(A.sum(1)).ravel(); colsum=np.asarray(A.sum(0)).ravel(); tot=float(A.sum())
Ac=A.tocoo(); rs=rowsum[Ac.row]; cs=colsum[Ac.col]
pmi=np.log((Ac.data*tot)/(rs*cs)+1e-12)
ppmi=np.maximum(pmi,0).astype(np.float32)
P=coo_matrix((ppmi,(Ac.row,Ac.col)),shape=(V,V)).tocsr()
print("ppmi nnz",P.nnz,"%.1fs"%(time.time()-t0))
k=128
U,s,Vt=svds(P,k=k)
idx=np.argsort(-s); s=s[idx]; U=U[:,idx]; Vt=Vt[idx,:]
print("svd %.1fs"%(time.time()-t0),"s[0..3]",s[:3],"s[-1]",s[-1])
Phi=(Vt.T*np.sqrt(s)); Psi=(U*np.sqrt(s))
Phi=(Phi/(np.linalg.norm(Phi,axis=1,keepdims=True)+1e-9)).astype(np.float32)
Psi=(Psi/(np.linalg.norm(Psi,axis=1,keepdims=True)+1e-9)).astype(np.float32)
np.save("prototype/phi.npy",Phi); np.save("prototype/psi.npy",Psi); np.save("prototype/s.npy",s)

# bigram list model (smoothed) for the same positions
big=collections.defaultdict(collections.Counter)
for a,b in zip(tr,tr[1:]): big[a][b]+=1
uni=np.bincount(tr,minlength=V).astype(np.float64); pu=(uni+1)/(uni.sum()+V)
al=0.2
def p_bigram(a,b):
    c=big[a].get(b,0); tt=sum(big[a].values())
    return (c+al*pu[b]*V)/(tt+al*V) if tt else pu[b]

# evaluate on first 40000 valid positions
n=40000
ctx=[va[i] for i in range(n)]; tgt=[va[i+1] for i in range(n)]
lp_b=0.0
for a,b in zip(ctx,tgt): lp_b+=math.log(p_bigram(a,b))
print("bigram ppl %.1f"%(math.exp(-lp_b/n)))

# sphere: amplitude = cos(psi(ctx), phi(v)); p ~ amplitude^2
def born_ppl(lam):
    lp=0.0
    B=500
    for st in range(0,n,B):
        C=Psi[ctx[st:st+B]]          # B×k
        S=(C@Phi.T)                   # B×V amplitudes
        S2=S*S
        S2/=S2.sum(1,keepdims=True)
        for i,b in enumerate(tgt[st:st+B]):
            pb=p_bigram(ctx[st+i],b)
            lp+=math.log(max(lam*pb+(1-lam)*float(S2[i,b]),1e-12))
    return math.exp(-lp/n)
print("born-only ppl %.1f"%born_ppl(0.0),"%.1fs"%(time.time()-t0))
for lam in (0.3,0.5,0.7,0.85,0.95):
    print("lam=%.2f mixed ppl %.1f"%(lam,born_ppl(lam)),"%.1fs"%(time.time()-t0))
