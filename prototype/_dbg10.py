import sys; sys.path.insert(0,".")
import numpy as np
from collections import Counter
from lexicon.model import Lexicon
from lexicon.bond import keys_for
from lexicon.store import read_entries
m=Lexicon.load("data/wt2.lex", cache=8192); h=m.h; V=m.V
ent=read_entries(m.pager,h["bond_root"]); U=ent["key"].astype(np.uint64)
load=lambda p: open(p).read().split()
train=load("data/wt2_train.txt")
cnt=Counter(train); vocab=["<unk>"]+[w for w,_ in cnt.most_common(20000)]
stoi={}
for i,w in enumerate(vocab): stoi.setdefault(w,i)
tr=np.array([stoi.get(w,0) for w in train],dtype=np.int32)
print("vocab same?", [m.word(i) for i in range(1,8)], vocab[1:8])
rng=np.random.default_rng(20261224)
marks=rng.integers(0,2**63,size=len(vocab),dtype=np.uint64)*np.uint64(2)+rng.integers(0,2,size=len(vocab),dtype=np.uint64)
print("marks same?", bool(np.all(marks[1:]==m.marks[1:20001])))
N=len(tr); k=1
kk_all,_=keys_for(tr,k,marks)
kk=kk_all[1:]; nxt=tr[k+1:]; prev=tr[:N-k-1]
dt=np.dtype([('k',np.uint64),('w',np.int32),('u',np.int32)])
a=np.empty(len(kk),dtype=dt); a['k']=kk; a['w']=nxt; a['u']=prev
u=np.unique(a); same=np.empty(len(u),dtype=bool); same[0]=False
same[1:]=(u['k'][1:]==u['k'][:-1])&(u['w'][1:]==u['w'][:-1]); s=np.flatnonzero(~same)
uk=u['k'][s]; uw=u['w'][s]; un=np.diff(np.append(s,len(u))).astype(np.int32)
kchg=np.empty(len(uk),dtype=bool); kchg[0]=True; kchg[1:]=uk[1:]!=uk[:-1]
ks=np.flatnonzero(kchg); K=uk[ks]; tot=np.add.reduceat(un.astype(float),ks)
print("kn keys", len(K), "my keys(order1)", int((ent['k']==1).sum()))
# compare 5 keys
for i in [0, 100, 5000, 20000, 40000]:
    key=int(K[i]); j=int(np.searchsorted(U,np.uint64(key)))
    mine = ent[j] if (j<len(U) and int(U[j])==key) else None
    print("key",key,"kn tot",tot[i],"k",u['k'][s][i:k+1] if False else "", "| mine", None if mine is None else (int(mine['c']), int(mine['a']), int(mine['b'])))
