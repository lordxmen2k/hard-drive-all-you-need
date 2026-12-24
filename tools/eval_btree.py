"""B-tree depth and page reads against the number of keys (synthetic trees in the model's own format)."""
import sys, os, tempfile, json
sys.path.insert(0, ".")
import numpy as np
from lexicon.store import (Pager, Writer, build_btree, btree_get, make_entries, tree_depth,
                           LEAF_CAP, NODE_CAP)

res = []
tmp = tempfile.mkdtemp()
for M in [1000, 10000, 100000, 1000000, 5000000]:
    path = os.path.join(tmp, "t%d.lex" % M)
    w = Writer(path)
    w.region(b"\0" * 4096)
    keys = np.arange(M, dtype=np.uint64) * np.uint64(7919)
    ent = make_entries(dict(key=keys, a=np.arange(M, dtype=np.uint32)))
    root = build_btree(w, ent)
    w.close()
    p = Pager(path, "rb", cache=64)
    depth = tree_depth(p, root)
    reads = []
    rng = np.random.default_rng(1)
    for k in rng.choice(keys, size=300, replace=False):
        p.reset_stats(); p.cache.clear()
        e = btree_get(p, root, int(k))
        assert e is not None
        reads.append(p.reads)
    res.append(dict(keys=M, depth=depth, reads_mean=float(np.mean(reads)), reads_max=int(np.max(reads)),
                    leaf_cap=LEAF_CAP, node_cap=NODE_CAP))
    os.remove(path)
json.dump(res, open("eval/btree_depth.json", "w"), indent=1)
for r in res:
    print(r)
