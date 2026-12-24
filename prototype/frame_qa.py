"""Frame read-out prototype: try every question token as the slot; the frame (remaining tokens) is matched as an
ordered subsequence of a training sentence within a span of len+gap; the word in the slot is the flank outside the span."""
import re, json, time, numpy as np
from collections import Counter, defaultdict

t0=time.time()
raw=open("data/simplewiki_lead.txt").read().lower()
TOK=re.compile(r"[a-z]+|[0-9]+|[.!?;,]")
words=re.findall(r"[a-z]+|[0-9]+", raw)
V=30000
cnt=Counter(words)
vocab=["<unk>"]+[w for w,_ in cnt.most_common(V)]
stoi={w:i for i,w in enumerate(vocab)}
# sentences: list of (word-id list, punctuation-free positions)
sents=[]
cur=[]
for m in re.finditer(r"[a-z]+|[0-9]+|[.!?]", raw):
    w=m.group(0)
    if w in ".!?":
        if cur: sents.append(cur); cur=[]
    else:
        cur.append(stoi.get(w,0))
if cur: sents.append(cur)
print("sentences", len(sents), "%.1fs"%(time.time()-t0))
NS=len(sents)
post=defaultdict(list)
for si,s in enumerate(sents):
    for w in set(s): post[w].append(si)
df={w:len(v) for w,v in post.items()}
print("index %.1fs"%(time.time()-t0))
FUNC=set(range(1,101))   # the model's function words: the 100 most frequent types
def is_word(i):
    return i>0 and i not in FUNC
def match(sent, frame, gap=2):
    """ordered subsequence matching within span <= len(frame)+gap; returns (start,end) or None"""
    n=len(frame); m=len(sent)
    if n==0 or m<n: return None
    # greedy left-to-right with backtracking over gap budget: DP on (i,j,skips)
    # simple DP: reachable positions
    from functools import lru_cache
    # dp: for each frame idx, minimal end position for start s (try all starts)
    for s0 in range(m):
        if sent[s0]!=frame[0]: continue
        j=s0; ok=True
        for f in frame[1:]:
            j+=1
            while j<m and sent[j]!=f: j+=1
            if j>=m: ok=False; break
        if ok and (j-s0+1)<=n+gap: return (s0,j)
    return None
def answer(q, gap=2, verbose=False):
    qt=[stoi.get(w,0) for w in re.findall(r"[a-z]+|[0-9]+", q.lower())]
    best=None
    for hole in range(len(qt)):
        frame=[w for k,w in enumerate(qt) if k!=hole]
        anchor=min(frame, key=lambda i: df.get(i,0))
        hits=[]
        for si in post.get(anchor,[]):
            s=sents[si]; mm=match(s, frame, gap)
            if mm: hits.append((si,mm))
        if best is None or len(hits)>len(best[1]):
            best=(hole, hits, frame)
    hole,hits,frame=best
    tally=Counter()
    for si,(a,b) in hits:
        s=sents[si]
        if hole==0:
            if a-1>=0 and is_word(s[a-1]): tally[vocab[s[a-1]]]+=1
        elif hole==len(qt)-1:
            if b+1<len(s) and is_word(s[b+1]): tally[vocab[s[b+1]]]+=1
        else:
            if a-1>=0 and is_word(s[a-1]): tally[vocab[s[a-1]]]+=1
            if b+1<len(s) and is_word(s[b+1]): tally[vocab[s[b+1]]]+=1
    tot=sum(tally.values())
    return tally, tot, len(hits), hole
pairs=json.load(open("eval/qa_capital.json"))
ok=0; fails=[]
for e,a in pairs:
    tally,tot,nh,hole=answer("What is the capital of %s?"%e)
    top=tally.most_common(3)
    pred=top[0][0] if top else "<none>"
    if pred==a: ok+=1
    else: fails.append((e,a,top,nh))
print("exact %d/%d"%(ok,len(pairs)))
for f in fails: print("  FAIL", f)
print("norway:", answer("What is the capital of Norway?"))
