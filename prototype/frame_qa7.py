"""Frame read-out v7: word-level tokenisation with hyphens/apostrophes; punctuation-aware slot extraction."""
import re, json, time, numpy as np
from collections import Counter, defaultdict

t0=time.time()
raw=open("data/simplewiki_lead.txt").read().lower().replace("\u2019","'")
TOKRE=re.compile(r"[a-z]+(?:['\-][a-z]+)*|[0-9]+|[.,!?;:()\"\-]")
toks=TOKRE.findall(raw)
PUN=set(".,!?;:()\"-")
V=80000
cnt=Counter(w for w in toks if w not in PUN)
vocab=["<unk>"]+[w for w,_ in cnt.most_common(V)]
stoi={w:i for i,w in enumerate(vocab)}
PID={p:-(i+1) for i,p in enumerate(sorted(PUN))}
sents=[]; cur=[]
for w in toks:
    if w in ".!?":
        if cur: sents.append(np.array(cur,dtype=np.int32)); cur=[]
    elif w in PID:
        if cur: cur.append(PID[w])
    else:
        cur.append(stoi.get(w,0))
if cur: sents.append(np.array(cur,dtype=np.int32))
print("sentences", len(sents), "tokens", len(toks), "%.1fs"%(time.time()-t0))
post=defaultdict(list)
for si,s in enumerate(sents):
    for w in np.unique(s):
        if w>0: post[int(w)].append(si)
df={w:len(v) for w,v in post.items()}
freq=np.zeros(len(vocab))
for s in sents:
    np.add.at(freq,s[s>0],1)
idf=np.log(len(sents)/(freq+1.0))
FUNC=set(range(1,101))   # 100 most frequent words of the corpus = its function words
def is_word(i): return i>0 and i not in FUNC
COMMA=PID[","]; LP=PID["("]; RP=PID[")"]
def match(sent, frame, gapmax=5):
    n=len(frame); m=len(sent)
    if n==0 or m<n: return None
    for s0 in range(m):
        if sent[s0]!=frame[0]: continue
        pos=[s0]; gstarted=False; g=0; ok=True
        for k in range(1,n):
            p=pos[-1]+1
            while p<m and sent[p]!=frame[k]:
                if sent[p]<0: ok=False; break
                p+=1
            if not ok or p>=m: ok=False; break
            gap=p-pos[-1]-1
            if gap:
                if gstarted or gap>gapmax: ok=False; break
                gstarted=True; g+=gap
            pos.append(p)
        if not ok: continue
        # the gap may not sit between the frame's last two tokens (that would bind the anchor to the wrong complement)
        if n>=2 and pos[-1]-pos[-2]>1: continue
        return (pos[0],pos[-1],pos)
    return None
def hits_for(qt, hole, gapmax=5):
    frame=[w for k,w in enumerate(qt) if k!=hole]
    if not frame: return [], frame
    anchor=min(range(len(frame)), key=lambda i: df.get(frame[i],0))
    return [(si,m) for si in post.get(frame[anchor],[]) if (m:=match(sents[si], frame, gapmax))], frame
def slot_word(s,a,fset):
    p=a-1; depth=0
    while p>=0:
        v=int(s[p])
        if v==RP:
            depth+=1; p-=1; continue
        if v==LP and depth>0:
            depth-=1; p-=1; continue
        if v==COMMA:                      # comma-delimited appositive: keep looking left past it
            p-=1; continue
        if v>0:
            if depth>0: p-=1; continue
            if is_word(v) and v not in fset: return v
            return None
        p-=1
    return None
def answer(q,gapmax=5,verbose=False):
    qt=[stoi.get(w,0) for w in re.findall(r"[a-z]+(?:['\-][a-z]+)*|[0-9]+", q.lower().replace("\u2019","'"))]
    chosen=None
    for hole in range(len(qt)):
        hits,frame=hits_for(qt,hole,gapmax)
        if hits: chosen=(hole,hits,frame); break
    if chosen is None: return Counter(),0,None,[]
    hole,hits,frame=chosen; fset=set(frame); tally=Counter(); detail=[]
    for si,(a,b,pos) in hits:
        s=sents[si]; w=slot_word(s,a,fset) if hole==0 else None
        if w is not None: tally[vocab[w]]+=1
        detail.append((si,vocab[w] if w is not None else None," ".join(vocab[i] if i>0 else "·" for i in s[max(0,a-2):b+2])))
    return tally,len(hits),hole,detail
pairs=json.load(open("eval/qa_capital.json"))
ok=0; fails=[]; rows=[]
for e,a in pairs:
    tally,nh,hole,detail=answer("What is the capital of %s?"%e)
    top=tally.most_common(3); pred=top[0][0] if top else "<none>"
    share=(top[0][1]/sum(tally.values())) if top else 0.0
    rows.append((e,pred,a,round(share,2),sum(tally.values()),nh,hole))
    if pred==a: ok+=1
    else: fails.append((e,a,top,nh,hole,[(d[1],d[2]) for d in detail]))
print("exact %d/%d"%(ok,len(pairs)))
for f in fails: print("  FAIL",f)
print("low margin:")
for r in rows:
    if r[3]<1.0: print("   ",r)
