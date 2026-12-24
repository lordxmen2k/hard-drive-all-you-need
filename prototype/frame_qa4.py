"""Frame read-out v4."""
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
freq=np.bincount(np.concatenate([np.array(s) for s in sents[:1]]) if False else np.zeros(1,dtype=np.int32), minlength=len(vocab)).astype(float)
freq=np.zeros(len(vocab))
for s in sents:
    for w in s: freq[w]+=1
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
        return (pos[0], pos[-1], [p for p in pos])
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
        if not hits: continue
        score=sum(idf[w] for w in frame)-idf[qt[hole]]+np.log(1+len(hits))
        cands.append((score, hole, hits, frame, anchor))
    if not cands: return Counter(), 0, None
    score,hole,hits,frame,anchor=max(cands, key=lambda x:x[0])
    fset=set(frame)
    tally=Counter()
    for si,(a,b,pos) in hits:
        s=sents[si]
        if hole==0:
            for p in range(0,a):
                if is_word(s[p]) and s[p] not in fset:
                    tally[vocab[s[p]]]+=1; break
        elif hole==len(qt)-1:
            for p in range(b+1,len(s)):
                if is_word(s[p]) and s[p] not in fset:
                    tally[vocab[s[p]]]+=1; break
    return tally, len(hits), hole
pairs=json.load(open("eval/qa_capital.json"))
ok=0; fails=[]; margins=[]
for e,a in pairs:
    tally,nh,hole=answer("What is the capital of %s?"%e)
    top=tally.most_common(3)
    pred=top[0][0] if top else "<none>"
    share=(top[0][1]/sum(tally.values())) if top else 0.0
    margins.append((e,pred,round(share,2),sum(tally.values()),nh,hole))
    if pred==a: ok+=1
    else: fails.append((e,a,top,nh,hole))
print("exact %d/%d"%(ok,len(pairs)))
for f in fails: print("  FAIL", f)
bad=[m for m in margins if m[2]<1.0 or m[3]>1]
print("cases with share<1 or >1 candidate:"); 
for m in bad: print("   ",m)
print("norway:"); print(answer("What is the capital of Norway?"))
