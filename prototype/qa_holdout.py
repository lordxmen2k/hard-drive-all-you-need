import re, json, time, numpy as np
from collections import Counter
from lexicon.bond import keys_for, salt, rotl

HOLD={"norway","malta","ghana","cuba","denmark","sweden","japan","zambia"}
lines=open("data/simplewiki_qa.txt").read().split("\n")
keep=[]
for ln in lines:
    p=ln.split()
    if p[:5]==["what","is","the","capital","of"] and len(p)>5 and p[5] in HOLD: continue
    if p[:2]==["what","is"] and len(p)>3 and p[3]=="'s" and p[2] in HOLD: continue
    if p[:3]==["the","capital","of"] and len(p)>3 and p[3] in HOLD and "is" in p: continue
    keep.append(ln)
open("data/simplewiki_qa_holdout.txt","w").write("\n".join(keep))
print("lines", len(lines), "->", len(keep))

text="\n".join(keep)
toks=re.findall(r"[a-z]+|[0-9]+|[.!?;,]", text.lower())
cnt=Counter(toks); V=40000
vocab=["<unk>"]+[w for w,_ in cnt.most_common(V)]
stoi={}
for i,w in enumerate(vocab): stoi.setdefault(w,i)
tr=np.array([stoi.get(w,0) for w in toks],dtype=np.int32)
rng=np.random.default_rng(20261224)
marks=rng.integers(0,2**63,size=len(vocab),dtype=np.uint64)*np.uint64(2)+rng.integers(0,2,size=len(vocab),dtype=np.uint64)
tf={}
for k in range(1,6):
    kk, ww = keys_for(tr, k, marks)
    ar=np.lexsort((ww,kk)); sk=kk[ar]; sw=ww[ar]
    chg=np.empty(len(sk),dtype=bool); chg[0]=True; chg[1:]=(sk[1:]!=sk[:-1])|(sw[1:]!=sw[:-1])
    s=np.flatnonzero(chg); uk=sk[s]; uw=sw[s]; un=np.diff(np.append(s,len(sk))).astype(np.int32)
    kchg=np.empty(len(uk),dtype=bool); kchg[0]=True; kchg[1:]=uk[1:]!=uk[:-1]
    kstart=np.flatnonzero(kchg); U=uk[kstart]; klen=np.diff(np.append(kstart,len(uk))).astype(np.int32)
    tot=np.add.reduceat(un.astype(np.int64),kstart).astype(np.int64)
    tf[k]=dict(U=U,kstart=kstart,klen=klen,kw=uw,kc=un,tot=tot)
print("built %.0fs"%(time.time()-t0 if False else 0))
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
def dist(ctx):
    p=P0.copy()
    for r in range(1,min(5,len(ctx))+1):
        res=lookup(tf[r], bond(ctx[-r:]))
        if res:
            w,c,tot=res; D=np.where(c==1,0.75,np.where(c==2,1.0,1.5))
            p*=float(D.sum())/tot; np.add.at(p, w, np.maximum(c-D,0)/tot)
    return p
TOK=re.compile(r"[a-z]+|[0-9]+|[.!?;,]")
def ask(q):
    out=[]
    for _ in range(8):
        ctx=[stoi.get(t,0) for t in TOK.findall(q.lower())]+[stoi.get(w,0) for w in out]
        p=dist(ctx[-5:])
        if "?" in stoi: p[stoi["?"]]=0
        w=vocab[int(np.argmax(p))]; out.append(w)
        if w in (".","!",";"): break
    return " ".join(out).replace(" .","").strip()
pairs=json.load(open("eval/qa_capital.json"))
ok=0; okh=0; nh=0
for e,a in pairs:
    ans=ask("What is the capital of %s?"%e.capitalize())
    good=ans.split()[0]==a if ans else False
    if e in HOLD: nh+=1; okh+=good; print("HOLDOUT %-10s exp %-10s got %-16s %s"%(e,a,ans,"OK" if good else "FAIL"))
    else: ok+=good
print("trained countries %d/%d ; held out %d/%d"%(ok,len(pairs)-nh,okh,nh))
