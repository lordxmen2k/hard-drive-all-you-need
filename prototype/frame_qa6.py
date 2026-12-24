"""Frame read-out v6: punctuation-aware sentence matching, appositive subject extraction."""
import re, json, time, numpy as np
from collections import Counter, defaultdict

raw=open("data/simplewiki_lead.txt").read().lower()
PUNCT=set(".,!?;:()[]\"'")
toks=re.findall(r"[a-z]+|[0-9]+|[.,!?;:()]|\[|\]", raw)
V=80000
cnt=Counter(w for w in toks if w not in PUNCT)
vocab=["<unk>"]+[w for w,_ in cnt.most_common(V)]
stoi={w:i for i,w in enumerate(vocab)}
# token ids: words -> vocab id; punctuation -> negative codes
PUNCT_ID={p:-(i+1) for i,p in enumerate(sorted(PUNCT))}
sents=[]; cur=[]
for w in toks:
    if w in ".!?":
        if cur: sents.append(np.array(cur,dtype=np.int32)); cur=[]
    elif w in PUNCT_ID:
        if cur: cur.append(PUNCT_ID[w])
    else:
        cur.append(stoi.get(w,0))
if cur: sents.append(np.array(cur,dtype=np.int32))
print("sentences", len(sents), "%.1fs"%(time.time()-0))
post=defaultdict(list)
for si,s in enumerate(sents):
    for w in np.unique(s):
        if w>0: post[int(w)].append(si)
df={w:len(v) for w,v in post.items()}
freq=np.zeros(len(vocab))
for s in sents:
    pos=s[s>0]; np.add.at(freq,pos,1)
idf=np.log(len(sents)/(freq+1.0))
COMMA=PUNCT_ID[","]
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
            while p<m and sent[p]!=frame[k]:
                if sent[p]<0: ok=False; break     # punctuation inside the span
                p+=1
            if not ok or p>=m: ok=False; break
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
def slot_word(s, a, fset):
    """word filling the slot before position a: skip punctuation; an appositive between commas is skipped."""
    p=a-1
    if p<0: return None
    if s[p]==COMMA:
        q=p-1
        while q>=0 and s[q]!=COMMA: q-=1
        p=q-1
        while p>=0 and s[p]<=0: p-=1
        if p<0:
            p=0
            while p<a and s[p]<=0: p+=1
            if p>=a: return None
    else:
        while p>=0 and s[p]<=0: p-=1
    if p<0: return None
    w=int(s[p])
    if not is_word(w) or w in fset: return None
    return w
def answer(q, gapmax=5, verbose=False):
    qw=re.findall(r"[a-z]+|[0-9]+", q.lower())
    qt=[stoi.get(w,0) for w in qw]
    chosen=None
    for hole in range(len(qt)):
        hits, frame = hits_for(qt, hole, gapmax)
        if hits: chosen=(hole,hits,frame); break
    if chosen is None: return Counter(), 0, None, []
    hole,hits,frame=chosen
    fset=set(frame); tally=Counter(); detail=[]
    for si,(a,b,pos) in hits:
        s=sents[si]; word=None
        if hole==0: word=slot_word(s,a,fset)
        if word is not None: tally[vocab[word]]+=1
        detail.append((si, vocab[word] if word is not None else None, " ".join(vocab[i] if i>0 else "·" for i in s[max(0,a-2):b+2])))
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
    else: fails.append((e,a,top,nh,hole,detail))
print("exact %d/%d"%(ok,len(pairs)))
for f in fails: print("  FAIL", f)
print("low margin:")
for r in rows:
    if r[3]<1.0: print("   ",r)
print("france detail:", answer("What is the capital of France?")[3])
