import re, numpy as np
from collections import Counter, defaultdict
raw=open("data/simplewiki_lead.txt").read().lower()
TOK=re.compile(r"[a-z]+|[0-9]+|[.!?;,]")
words=re.findall(r"[a-z]+|[0-9]+", raw)
V=30000; cnt=Counter(words)
vocab=["<unk>"]+[w for w,_ in cnt.most_common(V)]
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
def match(sent, frame, gap=4):
    n=len(frame); m=len(sent)
    if n==0 or m<n: return None
    for s0 in range(m):
        if sent[s0]!=frame[0]: continue
        j=s0; ok=True
        for f in frame[1:]:
            j+=1
            while j<m and sent[j]!=f: j+=1
            if j>=m: ok=False; break
        if ok and (j-s0+1)<=n+gap: return (s0,j)
    return None
for e in ["bahrain","botswana","japan","france","colombia"]:
    qt=[stoi.get(w,0) for w in re.findall(r"[a-z]+|[0-9]+", ("what is the capital of "+e).lower())]
    print("="*12, e, "tokens:", [vocab[i] for i in qt])
    for hole in range(len(qt)):
        frame=[w for k,w in enumerate(qt) if k!=hole]
        anchor=min(frame, key=lambda i: len(post.get(i,[])))
        hits=[si for si in post.get(anchor,[]) if match(sents[si], frame, 4)]
        print("  hole",hole,vocab[qt[hole]],"frame",[vocab[i] for i in frame],"hits",len(hits))
        for si in hits[:3]:
            print("      ", " ".join(vocab[i] for i in sents[si][:24]))
