import re, time, math, numpy as np
from collections import Counter
from lexicon.bond import keys_for

t0=time.time()
text=open("data/simplewiki_lead.txt").read()
toks=re.findall(r"[a-z]+|[0-9]+|[.!?;,]", text.lower())
print("tokens", len(toks), "%.0fs"%(time.time()-t0))
cnt=Counter(toks); V=40000
vocab=["<unk>"]+[w for w,_ in cnt.most_common(V)]
stoi={}
for i,w in enumerate(vocab): stoi.setdefault(w,i)
tr=np.array([stoi.get(w,0) for w in toks],dtype=np.int32)
rng=np.random.default_rng(20261224)
marks=rng.integers(0,2**63,size=len(vocab),dtype=np.uint64)*np.uint64(2)+rng.integers(0,2,size=len(vocab),dtype=np.uint64)
K=5

def build(uk, uw, un):
    kchg=np.empty(len(uk),dtype=bool); kchg[0]=True; kchg[1:]=uk[1:]!=uk[:-1]
    kstart=np.flatnonzero(kchg)
    klen=np.diff(np.append(kstart,len(uk)))
    kidx=np.repeat(np.arange(len(kstart)), klen)
    coord=kidx.astype(np.int64)*(1<<32)+uw.astype(np.int64)
    return dict(U=uk[kstart], kstart=kstart, klen=klen, kw=uw, kc=un.astype(np.float64),
                coord=coord, tot=np.add.reduceat(un.astype(np.int64),kstart).astype(np.float64))

tabs={}
for k in range(1,K+1):
    kk,ww=keys_for(tr,k,marks)
    ar=np.lexsort((ww,kk)); sk=kk[ar]; sw=ww[ar]
    chg=np.empty(len(sk),dtype=bool); chg[0]=True; chg[1:]=(sk[1:]!=sk[:-1])|(sw[1:]!=sw[:-1])
    s=np.flatnonzero(chg)
    tabs[k]=build(sk[s],sw[s],np.diff(np.append(s,len(sk))).astype(np.int32))
    print("order",k,"keys",len(tabs[k]['U']),"%.0fs"%(time.time()-t0))

uni=np.bincount(tr,minlength=len(vocab)).astype(np.float64)+1.0
P0=uni/uni.sum()

def dist(ctx_ids):
    k=min(K,len(ctx_ids)); ctx=list(ctx_ids[-k:])
    p=P0.copy()
    for r in range(1,k+1):
        kk=np.array([0],dtype=np.uint64)
        # compute bond of last r words
        from lexicon.bond import salt, rotl
        b=np.uint64(salt(r))
        for i in range(r):
            b = b ^ rotl(np.uint64(marks[ctx[-1-i]]), i)
        U=tabs[r]['U']; idx=int(np.searchsorted(U,b))
        if idx>=len(U) or U[idx]!=b: continue
        s=int(tabs[r]['kstart'][idx]); e=s+int(tabs[r]['klen'][idx])
        w=tabs[r]['kw'][s:e]; c=tabs[r]['kc'][s:e]; tot=float(tabs[r]['tot'][idx])
        # absolute discounting with D=0.75
        D=np.where(c==1,0.75,np.where(c==2,1.0,1.5))
        nd=len(w); gamma=float(D.sum())/tot
        p*=gamma
        np.add.at(p, w, np.maximum(c-D,0)/tot)
    return p

# ---- QA pairs
capitals=set("paris rome tokyo beijing london berlin madrid lisbon moscow cairo nairobi ottawa canberra brasilia buenos mexico new delhi kabul algiers bogota caracas havana copenhagen cairo tallinn accra athens budapest tehran tokyo kingston nairobi vilnius valletta lusaka harare dodoma kampala kigali bamako niamey dakar abuja luanda maputo windhoek gaborone maseru mbabane kathmandu thimphu dhaka colombo male kabul islamabad riyadh doha kuwait manama muscat sanaa amman beirut damascus baghdad tehran ankara tirana skopje podgorica sarajevo zagreb ljubljana bratislava warsaw prague budapest vienna bern brussels amsterdam luxembourg dublin reykjavik oslo stockholm helsinki".split())
pairs=[]
low=text.lower()
def addsent(ent,ans):
    if ent not in capitals and ans not in capitals: pass
    return
for m in re.finditer(r"(?:^|\.\s|\s)the capital (?:city )?of ([a-z]+) is ([a-z]+)", low):
    ent,ans=m.group(1),m.group(2)
    if ans in capitals: pairs.append((ent,ans))
for m in re.finditer(r"([a-z]+) is the capital (?:city |and largest city |and most populous city |and biggest city )?of ([a-z]+)", low):
    ans,ent=m.group(1),m.group(2)
    if ans in capitals: pairs.append((ent,ans))
pairs=sorted(set(pairs))
print("QA pairs", len(pairs))
for e,a in pairs: print("  ", e, "->", a)

def tokens_of(s): return [stoi.get(t,-1) for t in re.findall(r"[a-z]+|[0-9]+|[.!?;,]", s.lower())]
correct=0; abst=0; wrong=0
for ent,ans in pairs:
    probe=tokens_of("the capital of "+ent+" is")
    if any(t<0 for t in probe): wrong+=1; continue
    p=dist(probe)
    for w in ("." ,",",";","?","!"):
        if w in stoi: p[stoi[w]]=0
    top=int(np.argmax(p)); share=float(p[top]/p.sum())
    pred=vocab[top]
    ok = (pred==ans)
    correct+=ok; print("%-12s -> %-10s pred %-12s share %.2f %s"%(ent,ans,pred,share,"OK" if ok else ""))
print("correct", correct, "of", len(pairs), "%.0fs"%(time.time()-t0))
