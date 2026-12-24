import collections, math, sys, time
t0=time.time()
def load(p):
    with open(p) as f: return f.read().split()
tr=load("data/wt2_train.txt"); va=load("data/wt2_valid.txt")
print("train",len(tr),"valid",len(va),"load %.1fs"%(time.time()-t0))
# bigram counts on a top-V vocab
cnt=collections.Counter(tr); V={w for w,_ in cnt.most_common(30000)}
def norm(ws): return [w if w in V else "<unk>" for w in ws]
tr=norm(tr); va=norm(va)
bi=collections.defaultdict(collections.Counter)
for a,b in zip(tr,tr[1:]): bi[a][b]+=1
uni=collections.Counter(tr); N=len(tr)
# bigram with add-alpha smoothing
al=0.2; Vs=len(V|{"<unk>"})
def p_bigram(a,b):
    c=bi[a].get(b,0); tot=sum(bi[a].values()) if a in bi else 0
    pu=(uni.get(b,0)+1)/(N+Vs)
    return (c+al*pu*Vs)/(tot+al*Vs) if tot else pu
# top-1 accuracy and perplexity of plain bigram
lp=0.0; hit=0; n=0; cand_hit=0
for a,b in zip(va,va[1:]):
    p=p_bigram(a,b); lp+=math.log(p); n+=1
    top=bi[a].most_common(1)
    hit+= 1 if top and top[0][0]==b else 0
print("bigram ppl %.1f top1 %.3f n=%d"%(math.exp(-lp/n), hit/n, n), "%.1fs"%(time.time()-t0))
