import re, json, numpy as np
from lexicon.bond import salt, rotl

vocab=json.load(open("data/qam_vocab.json")); stoi={w:i for i,w in enumerate(vocab)}
marks=np.load("data/qam_marks.npy"); tr=np.load("data/qam_tr.npy"); V=len(vocab)
uni=np.bincount(tr,minlength=V).astype(np.float64)+1.0; P0=uni/uni.sum()
tf={k:np.load(f"data/qam_fwd{k}.npz") for k in range(1,6)}
TOK=re.compile(r"[a-z]+|[0-9]+|[.!?;,]")

def bond(ids):
    k=len(ids); b=np.uint64(salt(k))
    for i,w in enumerate(reversed(ids)):
        b = b ^ np.uint64(rotl(np.uint64(marks[w]), i))
    return b

def lookup(tab, key):
    U=tab['U']; i=int(np.searchsorted(U,key))
    if i>=len(U) or U[i]!=key: return None
    s=int(tab['kstart'][i]); e=s+int(tab['klen'][i])
    return tab['kw'][s:e], tab['kc'][s:e], float(tab['tot'][i])

def dist(ctx):
    p=P0.copy()
    for r in range(1,min(5,len(ctx))+1):
        if len(ctx[-r:])!=r: continue
        res=lookup(tf[r], bond(ctx[-r:]))
        if res:
            w,c,tot=res
            D=np.where(c==1,0.75,np.where(c==2,1.0,1.5))
            p*=float(D.sum())/tot
            np.add.at(p, w, np.maximum(c-D,0)/tot)
    return p

def ask(q, maxlen=12):
    ids=[stoi.get(t,0) for t in TOK.findall(q.lower())]
    out=[]
    for _ in range(maxlen):
        ctx=ids+[stoi.get(w,0) for w in out]
        p=dist(ctx[-5:])
        for s in ("?",): 
            if s in stoi: p[stoi[s]]=0
        i=int(np.argmax(p)); w=vocab[i]; out.append(w)
        if w in (".","!",";"): break
    return " ".join(out).replace(" .","").strip()

pairs=json.load(open("eval/qa_capital.json"))
ok=0
for e,a in pairs:
    q="What is the capital of %s?"%e.capitalize()
    ans=ask(q)
    good=(ans.split()[0] if ans else "")==a
    ok+=good
    print("%-13s %-55s -> %-20s %s"%(e,q,ans,"OK" if good else "FAIL exp "+a))
print("correct",ok,"of",len(pairs))
