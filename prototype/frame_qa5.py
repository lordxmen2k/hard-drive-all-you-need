"""Frame read-out v5: slot priority = question's first token; inspect margins."""
import re, json, time, numpy as np
from collections import Counter, defaultdict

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
post=defaultdict(list)
for si,s in enumerate(sents):
    for w in set(s): post[w].append(si)
df={w:len(v) for w,v in post.items()}
freq=np.zeros(len(vocab))
for s in sents:
    for w in s: freq[w]+=1
idf=np.log(len(sents)/(freq+1.0))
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
        return (pos[0], pos[-1], pos)
    return None
def hits_for(qt, hole, gapmax=5):
    frame=[w for k,w in enumerate(qt) if k!=hole]
    if not frame: return [], frame
    anchor=min(range(len(frame)), key=lambda i: df.get(frame[i],0))
    hits=[]
    for si in post.get(frame[anchor],[]):
        mm=match(sents[si], frame, anchor, gapmax)
        if mm: hits.append((si,mm))
    return hits, frame
def answer(q, gapmax=5, verbose=False):
    qt=[stoi.get(w,0) for w in re.findall(r"[a-z]+|[0-9]+", q.lower())]
    order=[0]+[h for h in range(1,len(qt))]
    chosen=None
    for hole in order:
        hits, frame = hits_for(qt, hole, gapmax)
        if hits:
            chosen=(hole,hits,frame); break
    if chosen is None: return Counter(), 0, None, []
    hole,hits,frame=chosen
    fset=set(frame); tally=Counter(); detail=[]
    for si,(a,b,pos) in hits:
        s=sents[si]
        word=None
        if hole==0:
            for p in range(0,a):
                if is_word(s[p]) and s[p] not in fset: word=vocab[s[p]]; break
        elif hole==len(qt)-1:
            for p in range(b+1,len(s)):
                if is_word(s[p]) and s[p] not in fset: word=vocab[s[p]]; break
        if word: tally[word]+=1
        detail.append((si,word," ".join(vocab[i] for i in s[max(0,a-2):b+2])))
    return tally, len(hits), hole, detail
pairs=json.load(open("eval/qa_capital.json"))
ok=0; fails=[]; rows=[]
for e,a in pairs:
    tally,nh,hole,detail=answer("What is the capital of %s?"%e)
    top=tally.most_common(3)
    pred=top[0][0] if top else "<none>"
    share=(top[0][1]/sum(tally.values())) if top else 0.0
    rows.append((e,pred,a,round(share,2),sum(tally.values()),nh,hole))
    if pred==a: ok+=1
    else: fails.append((e,a,top,nh,hole,[d[1] for d in detail]))
print("exact %d/%d"%(ok,len(pairs)))
for f in fails: print("  FAIL", f)
print("low margin:")
for r in rows:
    if r[3]<1.0: print("   ",r)
print("detail lebanon:", answer("What is the capital of Lebanon?")[3])
print("detail afghanistan:", answer("What is the capital of Afghanistan?")[3])
print("detail bangladesh:", answer("What is the capital of Bangladesh?")[3])
