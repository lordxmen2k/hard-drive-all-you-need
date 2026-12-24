import re, json, time, numpy as np
from collections import Counter
from lexicon.bond import keys_for, salt, rotl

HOLD={"norway","malta","ghana","cuba","denmark","sweden","japan","zambia"}
text=open("data/simplewiki_qa_holdout.txt").read()
toks=re.findall(r"[a-z]+|[0-9]+|[.!?;,]", text.lower())
cnt=Counter(toks); V=40000
vocab=["<unk>"]+[w for w,_ in cnt.most_common(V)]
stoi={}
for i,w in enumerate(vocab): stoi.setdefault(w,i)
tr=np.array([stoi.get(w,0) for w in toks],dtype=np.int32)
rng=np.random.default_rng(20261224)
marks=rng.integers(0,2**63,size=len(vocab),dtype=np.uint64)*np.uint64(2)+rng.integers(0,2,size=len(vocab),dtype=np.uint64)
def build(seq,k):
    kk, ww = keys_for(seq, k, marks)
    ar=np.lexsort((ww,kk)); sk=kk[ar]; sw=ww[ar]
    chg=np.empty(len(sk),dtype=bool); chg[0]=True; chg[1:]=(sk[1:]!=sk[:-1])|(sw[1:]!=sw[:-1])
    s=np.flatnonzero(chg); uk=sk[s]; uw=sw[s]; un=np.diff(np.append(s,len(sk))).astype(np.int32)
    kchg=np.empty(len(uk),dtype=bool); kchg[0]=True; kchg[1:]=uk[1:]!=uk[:-1]
    kstart=np.flatnonzero(kchg); U=uk[kstart]; klen=np.diff(np.append(kstart,len(uk))).astype(np.int32)
    tot=np.add.reduceat(un.astype(np.int64),kstart).astype(np.int64)
    return dict(U=U,kstart=kstart,klen=klen,kw=uw,kc=un,tot=tot)
t0=time.time()
fwd={k:build(tr,k) for k in range(1,6)}; print("fwd %.0fs"%(time.time()-t0))
revseq=tr[::-1].copy()
rev={k:build(revseq,k) for k in range(4,9)}; print("rev %.0fs"%(time.time()-t0))
uni=np.bincount(tr,minlength=len(vocab)).astype(np.float64)+1.0; P0=uni/uni.sum()
def bond(ids):
    k=len(ids); b=np.uint64(salt(k))
    for i,w in enumerate(reversed(ids)):
        b = b ^ np.uint64(rotl(np.uint64(marks[w]), i))
    return b
def lookup(tab,key):
    U=tab['U']; i=int(np.searchsorted(U,key))
    if i>=len(U) or U[i]!=key: return None
    s=int(tab['kstart'][i]); e=s+int(tab['klen'][i]); return tab['kw'][s:e],tab['kc'][s:e],float(tab['tot'][i])
def quorum_dist(res,p):
    w,c,tot=res; D=np.where(c==1,0.75,np.where(c==2,1.0,1.5))
    p=p*float(D.sum())/tot; np.add.at(p, w, np.maximum(c-D,0)/tot); return p
def p_fwd(ctx):
    p=P0.copy()
    for r in range(1,min(5,len(ctx))+1):
        res=lookup(fwd[r], bond(ctx[-r:]))
        if res: p=quorum_dist(res,p)
    return p
def p_rev(ctx):   # ctx is the phrase in original order; rev table takes reversed(ctx)
    k=len(ctx)
    if k not in rev: return None
    res=lookup(rev[k], bond(list(reversed(ctx))))
    if res is None: return None
    return quorum_dist(res, P0.copy())
TOK=re.compile(r"[a-z]+|[0-9]+|[.!?;,]")
SKIP={"the","a","an","of",".",",",";","?","!",":","is","and","in","to","(","what"}
def top(p):
    p=p.copy()
    for s in SKIP:
        if s in stoi: p[stoi[s]]=0
    i=int(np.argmax(p)); return vocab[i], float(p[i]/max(p.sum(),1e-12))
pairs=json.load(open("eval/qa_capital.json"))
print("=== echo reading: phrase P = question minus the wh-word; ask what precedes P")
ok=okh=nh=0
for e,a in pairs:
    q="What is the capital of %s?"%e.capitalize()
    ph=[t for t in TOK.findall(q.lower()) if t not in ("what","?")]
    p=p_rev(ph)
    ans,share=(top(p) if p is not None else ("<none>",0.0))
    good=ans==a
    if e in HOLD: nh+=1; okh+=good; print("HOLDOUT %-9s exp %-10s pred %-11s share %.2f %s"%(e,a,ans,share,"OK" if good else "FAIL"))
    else: ok+=good
print("trained %d/%d, held-out %d/%d"%(ok,len(pairs)-nh,okh,nh))
