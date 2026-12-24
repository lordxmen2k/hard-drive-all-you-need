"""Associative read-out prototype: can the model answer from sentence association counts, no question templates?"""
import re, json, time, numpy as np

t0=time.time()
text=open("data/simplewiki_lead.txt").read().lower()
toks=re.findall(r"[a-z]+|[0-9]+|[.!?;,]", text)
print("tokens", len(toks), "%.1fs"%(time.time()-t0))
from collections import Counter
cnt=Counter(toks); V=30000
vocab=["<unk>"]+[w for w,_ in cnt.most_common(V)]
stoi={w:i for i,w in enumerate(vocab)}
ids=np.fromiter((stoi.get(w,0) for w in toks), dtype=np.int32, count=len(toks))
print("ids %.1fs"%(time.time()-t0))
N=len(ids)
freq=np.bincount(ids,minlength=len(vocab)).astype(np.float64)
W=8
D=len(vocab)
# for each query word, co-occurrence counts with all words within window W
def cooc(q):
    qid=stoi.get(q,0)
    pos=np.flatnonzero(ids==qid)
    out=np.zeros(D,dtype=np.float64)
    for d in range(-W,W+1):
        if d==0: continue
        p=pos+d
        p=p[(p>=0)&(p<N)]
        np.add.at(out, ids[p], 1.0)   # directed: tally word at offset d
    return out

queries=set(["capital","of","the","what","is","?"])
pairs=json.load(open("eval/qa_capital.json"))
for e,a in pairs: queries.add(e); queries.add(a)
t0=time.time()
CO={q:cooc(q) for q in queries}
print("cooc %d queries %.1fs"%(len(queries), time.time()-t0))
Ntot=float(N)
def logidf(q):
    qid=stoi.get(q,0); return float(np.log(Ntot/(freq[qid]+1.0)))
stop=set([w for w,_ in cnt.most_common(30)])  # data-derived function words (top 30)
TOK=re.compile(r"[a-z]+|[0-9]+|[.!?;,]")
punct=set([".",",",";","?","!","(",")",":"])
def ask(q, mode="A"):
    qs=[t for t in TOK.findall(q.lower()) if t in stoi]
    qs=[t for t in qs if t not in ("what","is","the","of","?",".",",")]
    cands=np.ones(D,dtype=bool)
    for t in qs: cands[stoi[t]]=False
    cands&=~np.isin(np.arange(D), [stoi[t] for t in stop if t in stoi])
    cands&=~np.isin(np.arange(D), [stoi[t] for t in punct if t in stoi])
    score=np.zeros(D,dtype=np.float64)
    if mode=="A":
        for t in qs:
            c=CO[t]; p=c/max(freq[stoi[t]],1.0); score+=logidf(t)*np.log(p+1e-12)
    elif mode=="B":
        for t in qs:
            c=CO[t]; pmi=np.log((c*Ntot)/((freq+1.0)*(freq[stoi[t]]+1.0))+1e-12); score+=logidf(t)*pmi
    elif mode=="C":
        for t in qs:
            c=CO[t]; score+=logidf(t)*(c/max(freq[stoi[t]],1.0))
    score[~cands]=-1e30
    top=np.argsort(-score)[:5]
    return [(vocab[i], float(score[i])) for i in top]
for mode in ["A","B","C"]:
    ok=0; wrong=[]
    for e,a in pairs:
        q="What is the capital of %s?"%e.capitalize()
        top=ask(q,mode)
        if top[0][0]==a: ok+=1
        else: wrong.append((e,a,top[:3]))
    print(mode, "exact %d/%d"%(ok,len(pairs)), "wrong:", [(w[0],w[1],w[2][0][0]) for w in wrong[:8]])
print("ask sample:", ask("What is the capital of Norway?","B"))
