import sys; sys.path.insert(0,".")
import numpy as np
from lexicon.model import Lexicon, bond_of
from lexicon import bond as B
from lexicon.store import read_entries
m=Lexicon.load("data/wt2.lex", cache=4096)
V=m.V
stoi={m.word(i):i for i in range(1,V+1)}
va=np.array([stoi.get(w,0) for w in open("data/wt2_valid.txt").read().split()],dtype=np.int32)
ent=read_entries(m.pager,m.h["bond_root"])
U=ent["key"].astype(np.uint64)
print("U sorted?", bool(np.all(U[1:]>U[:-1])), "n", len(U))
t=100
ctx=[int(x) for x in va[t-5:t+1]]
tgt=int(va[t+1])
print("ctx", [m.word(x) for x in ctx], "tgt", m.word(tgt))
for k in range(1,6):
    key=bond_of(ctx[-k:], m.marks)
    i=int(np.searchsorted(U, np.uint64(key)))
    ok = i<len(U) and int(U[i])==key
    e=m.bond_entry(key)
    print("k",k,"key",key,"bulk hit",ok,"paged entry",None if e is None else e[:8])
    if ok:
        row=ent[i]; print("   bulk:", row["a"], row["b"], row["c"], row["d"], row["e"], row["f"], row["g"], row["h"])
        # check target in cells
        a,nc,celloff=int(row["a"]),int(row["b"]),None
        w,c=m.bond_cells(int(row["a"]), int(row["b"]))
        print("   cells n", len(w), "tgt in cells?", int(tgt) in set(int(x) for x in w), "first", [m.word(int(x)) for x in w[:5]], list(c[:5]))
r=m.ladder(ctx)
print("ladder word", m.word(r["word"]), "share", r["share"], "rungs", r["rungs"], "p[tgt]", r["p"][tgt], "sum", r["p"].sum())
