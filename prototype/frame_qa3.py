"""Frame read-out v3: hole-in-question frame, anchored adjacency (fixed positions), one inserted block, V=80k."""
import re, json, time, numpy as np
from collections import Counter, defaultdict

t0=time.time()
raw=open("data/simplewiki_lead.txt").read().lower()
words=re.findall(r"[a-z]+|[0-9]+", raw)
V=80000
cnt=Counter(words); vocab=["<unk>"]+[w for w,_ in cnt.most_common(V)]
stoi={w:i for i,w in enumerate(vocab)}
sents=[]; cur=[]
for m in re.finditer(r"[a-z]+|[0-9]+|[.!?]", raw):
    w=m.group(0)
    if w in ".!?":
        if cur: sents.append(cur); cur=[]
    else: cur.append(stoi.get(w,0))
if cur: sents.append(cur)
print("sentences", len(sents), "vocab", len(vocab), "%.1fs"%(time.time()-t0))
post=defaultdict(list)
for si,s in enumerate(sents):
    for w in set(s): post[w].append(si)
df={w:len(v) for w,v in post.items()}
freq=np.zeros(len(vocab))
for s in sents: freq[s]+=1
idf=np.log(len(sents)/(freq+1.0))
print("index %.1fs"%(time.time()-t0))
FUNC=set(range(1,101))
def is_word(i): return i>0 and i not in FUNC
def match(sent, frame, anchor_pos, gapmax=5):
    n=len(frame); m=len(sent)
    if n==0 or m<n: return None
    for s0 in range(m):
        if sent[s0]!=frame[0]: continue
        pos=[s0]; gstarted=False; g=0; ok=True
        for k in range(1,n):
            p=pos[-1]+1
            while p<m and sent[p]!=frame[k]: p+=1
            if p>=m: ok=False; break
            gap=p-pos[-1]-1
            if gap:
                if gstarted: ok=False; break
                gstarted=True; g+=gap
                if g>gapmax: ok=False; break
            pos.append(p)
        if not ok: continue
        a=pos[anchor_pos]
        if anchor_pos>0 and sent[a-1]!=frame[anchor_pos-1]: continue
        if anchor_pos<n-1 and sent[a+1]!=frame[anchor_pos+1]: continue
        return (pos[0], pos[-1])
    return None
def answer(q, gapmax=5, verbose=False):
    qt=[stoi.get(w,0) for w in re.findall(r"[a-z]+|[0-9]+", q.lower())]
    cands=[]
    for hole in range(len(qt)):
        frame=[w for k,w in enumerate(qt) if k!=hole]
        if not frame: continue
        anchor=min(range(len(frame)), key=lambda i: df.get(frame[i],0))
        hits=[]
        for si in post.get(frame[anchor],[]):
            mm=match(sents[si], frame, anchor, gapmax)
            if mm: hits.append((si,mm))
        if hits and verbose:
            print("   hole",hole,vocab[qt[hole]],"hits",len(hits),"anchor",vocab[frame[anchor]])
            for si,(a,b) in hits[:4]: print("       "," ".join(vocab[i] for i in sents[si][max(0,a-3):b+3]))
        if not hits: continue
        score=sum(idf[w] for w in frame)+np.log(1+len(hits))
        cands.append((score, hole, hits, frame, anchor))
    if not cands: return Counter(), 0
    score,hole,hits,frame,anchor=max(cands, key=lambda x:x[0])
    tally=Counter()
    for si,(a,b) in hits:
        s=sents[si]
        if hole==0:
            p=a-1
            if p>=0 and is_word(s[p]): tally[vocab[s[p]]]+=1
        elif hole==len(qt)-1:
            p=b+1
            if p<len(s) and is_word(s[p]): tally[vocab[s[p]]]+=1
    return tally, len(hits)
pairs=json.load(open("eval/qa_capital.json"))
ok=0; fails=[]
for e,a in pairs:
    tally,nh=answer("What is the capital of %s?"%e)
    top=tally.most_common(3)
    pred=top[0][0] if top else "<none>"
    if pred==a: ok+=1
    else: fails.append((e,a,top,nh))
print("exact %d/%d"%(ok,len(pairs)))
for f in fails: print("  FAIL", f)
print("norway:"); print(answer("What is the capital of Norway?", verbose=True))
