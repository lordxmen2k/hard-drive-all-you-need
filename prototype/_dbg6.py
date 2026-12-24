import sys; sys.path.insert(0,".")
import numpy as np
from lexicon.model import Lexicon, bond_of
from lexicon import bond as B
from lexicon.store import read_entries
m=Lexicon.load("data/wt2.lex", cache=8192)
V=m.V; stoi={m.word(i):i for i in range(1,V+1)}
va=np.array([stoi.get(w,0) for w in open("data/wt2_valid.txt").read().split()],dtype=np.int32)
ent=read_entries(m.pager,m.h["bond_root"]); U=ent["key"].astype(np.uint64)
nc=ent["b"].astype(np.int64); celloff=ent["a"].astype(np.int64)
tot=ent["c"].astype(float)
raw=m.pager.span(m.h["bcells_off"]*4096, int((celloff+nc).max())*8); cells=np.frombuffer(raw,dtype=np.uint32)
cw=cells[0::2].astype(np.int64); cc=cells[1::2].astype(float)
t=100; tgt=int(va[t+1])
kk,_=B.keys_for(va,1,m.marks); key=kk[t+1-1]  # target at t+1, k=1 -> j=t
idx=int(np.searchsorted(U,np.uint64(key)))
print("idx",idx,"key",key,"U[idx]",U[idx],"celloff",celloff[idx],"nc",nc[idx],"tot",tot[idx])
print("entries cumulative check: celloff[idx]+nc[idx]=",celloff[idx]+nc[idx],"celloff[idx+1]=",celloff[idx+1])
# locate via paged model
e=m.bond_entry(int(key)); print("paged entry:",e[:3])
w,c=m.bond_cells(int(e[0]),int(e[1]))
print("paged cells: n",len(w),"tgt index in cells:",np.flatnonzero(w==tgt))
print("raw cells slice:", cells[2*int(e[0]):2*int(e[0])+2*8])
print("cw slice from bulk:", cw[celloff[idx]:celloff[idx]+8], "cc", cc[celloff[idx]:celloff[idx]+8])
print("n keys", len(U), "sum nc", nc.sum(), "len cw", len(cw), "max end", (celloff+nc).max())
