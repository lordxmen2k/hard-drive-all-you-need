import re, time, numpy as np
from collections import Counter
from lexicon.bond import keys_for

t0=time.time()
text=open("data/simplewiki_lead.txt").read()
toks=re.findall(r"[a-z]+|[0-9]+|[.!?;,]", text.lower())
cnt=Counter(toks); V=40000
vocab=["<unk>"]+[w for w,_ in cnt.most_common(V)]
stoi={}
for i,w in enumerate(vocab): stoi.setdefault(w,i)
tr=np.array([stoi.get(w,0) for w in toks],dtype=np.int32)
np.save("data/qa_tr.npy", tr)
import json
json.dump(vocab, open("data/qa_vocab.json","w"))
rng=np.random.default_rng(20261224)
marks=rng.integers(0,2**63,size=len(vocab),dtype=np.uint64)*np.uint64(2)+rng.integers(0,2,size=len(vocab),dtype=np.uint64)
np.save("data/qa_marks.npy", marks)
print("tokens", len(tr), "V", len(vocab), "%.0fs"%(time.time()-t0))

def table(seq, k):
    kk, ww = keys_for(seq, k, marks)
    ar=np.lexsort((ww,kk)); sk=kk[ar]; sw=ww[ar]
    chg=np.empty(len(sk),dtype=bool); chg[0]=True; chg[1:]=(sk[1:]!=sk[:-1])|(sw[1:]!=sw[:-1])
    s=np.flatnonzero(chg)
    uk=sk[s]; uw=sw[s]; un=np.diff(np.append(s,len(sk))).astype(np.int32)
    kchg=np.empty(len(uk),dtype=bool); kchg[0]=True; kchg[1:]=uk[1:]!=uk[:-1]
    kstart=np.flatnonzero(kchg)
    U=uk[kstart]; klen=np.diff(np.append(kstart,len(uk))).astype(np.int32)
    tot=np.add.reduceat(un.astype(np.int64),kstart).astype(np.int64)
    return U, kstart, klen, uw, un, tot

for k in range(1,6):
    U,kstart,klen,uw,un,tot=table(tr,k)
    np.savez(f"data/qa_fwd{k}.npz", U=U, kstart=kstart, klen=klen, kw=uw, kc=un, tot=tot)
    print("fwd",k,"keys",len(U),"pairs",len(uw),"%.0fs"%(time.time()-t0), flush=True)
trrev=tr[::-1].copy()
for k in range(5,9):
    U,kstart,klen,uw,un,tot=table(trrev,k)
    np.savez(f"data/qa_rev{k}.npz", U=U, kstart=kstart, klen=klen, kw=uw, kc=un, tot=tot)
    print("rev",k,"keys",len(U),"pairs",len(uw),"%.0fs"%(time.time()-t0), flush=True)
print("DONE %.0fs"%(time.time()-t0))
