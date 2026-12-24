import sys; sys.path.insert(0,".")
import numpy as np
from lexicon.model import Lexicon
from lexicon import bond as B
from lexicon.store import read_entries
m=Lexicon.load("data/wt2.lex", cache=8192); V=m.V
stoi={m.word(i):i for i in range(1,V+1)}
va=np.array([stoi.get(w,0) for w in open("data/wt2_valid.txt").read().split()],dtype=np.int32)
ent=read_entries(m.pager,m.h["bond_root"]); U=ent["key"].astype(np.uint64)
nc=ent["b"].astype(np.int64); celloff=ent["a"].astype(np.int64)
raw=m.pager.span(m.h["bcells_off"]*4096, int((celloff+nc).max())*8); cells=np.frombuffer(raw,dtype=np.uint32)
cw=cells[0::2].astype(np.int64); cc=cells[1::2].astype(np.float64)
kidx=np.repeat(np.arange(len(U),dtype=np.int64), nc); coord=kidx*(1<<32)+cw
print("coord dtype",coord.dtype,"sorted?",bool(np.all(coord[1:]>=coord[:-1])))
print("monotone breaks:", int(np.sum(coord[1:]<coord[:-1])))
t=100; tgt=int(va[t+1]); kk,_=B.keys_for(va,1,m.marks); key=kk[t]
idx=int(np.searchsorted(U,np.uint64(key))); target=idx*(1<<32)+tgt
pos=int(np.searchsorted(coord,target))
print("idx",idx,"target",target,"pos",pos,"coord[pos]",coord[pos],"equal",coord[pos]==target)
print("coord around celloff:", coord[120435:120440])
print("celloff[idx]",celloff[idx], "kidx at that position", kidx[celloff[idx]])
