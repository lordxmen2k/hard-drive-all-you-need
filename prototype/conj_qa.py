"""Conjunction read-out prototype (generic): sentences matching all content query words; rank candidates by PMI."""
import re, json, time, numpy as np
from collections import Counter, defaultdict

t0=time.time()
raw=open("data/simplewiki_lead.txt").read().lower()
TOK=re.compile(r"[a-z]+|[0-9]+|[.!?;,]")
toks=TOK.findall(raw)
cnt=Counter(toks); V=30000
vocab=["<unk>"]+[w for w,_ in cnt.most_common(V)]
stoi={w:i for i,w in enumerate(vocab)}
# sentences as id lists
sents=[]; cur=[]
for w in toks:
    i=stoi.get(w,0); cur.append(i)
    if w in ".!?":
        sents.append(np.array(cur,dtype=np.int32)); cur=[]
if cur: sents.append(np.array(cur,dtype=np.int32))
print("sentences", len(sents), "%.1fs"%(time.time()-t0))
NS=len(sents)
df=np.zeros(len(vocab),dtype=np.float64)   # sentence frequency
for s in sents:
    df[np.unique(s)]+=1
freq=np.bincount(np.concatenate(sents), minlength=len(vocab)).astype(np.float64)
print("df done %.1fs"%(time.time()-t0))
FUNC=set(range(1,41))  # top-40 types by frequency = the model's function words (data-derived)
PUNCT=set(stoi[t] for t in [".",",",";","?","!"] if t in stoi)
qwords_used=set()
for w in ["capital","norway","france","oslo","paris"]: qwords_used.add(stoi[w])
def cands_for_query(q):
    qs=[stoi[t] for t in TOK.findall(q.lower()) if t in stoi]
    content=[i for i in qs if i not in FUNC and i not in PUNCT and i>0]
    return content
# index: for the rare content word, which sentences
def readout(q, mode="pmi"):
    content=cands_for_query(q)
    if not content: return []
    anchor=min(content, key=lambda i: df[i])
    hits=[s for s in sents if (s==anchor).any() and all((s==c).any() for c in content)]
    tally=Counter()
    for s in hits:
        for i in np.unique(s):
            if i not in content and i not in FUNC and i not in PUNCT and i>0:
                tally[int(i)]+=1
    if not tally: return []
    scored=[]
    nmax=max(1,tally.most_common(1)[0][1])
    for i,c in tally.items():
        if mode=="count": sc=c
        elif mode=="pmi": sc=np.log((c/len(hits)+1e-12)/max(df[i]/NS,1e-12))
        elif mode=="idf": sc=np.log(df[i])
        scored.append((vocab[i], float(sc), c, round(float(df[i]),0)))
    scored.sort(key=lambda x:-x[1])
    return scored[:5]
pairs=json.load(open("eval/qa_capital.json"))
for mode in ["count","pmi"]:
    ok=0; wrong=[]
    for e,a in pairs:
        r=readout("What is the capital of %s?"%e, mode)
        top=r[0][0] if r else "<none>"
        if top==a: ok+=1
        else: wrong.append((e,a,r[:3]))
    print(mode, "exact %d/%d"%(ok,len(pairs)))
    for w in wrong[:6]: print("   ", w)
print("sample:", readout("What is the capital of Norway?","pmi"))
