"""Measure the ladder decoder on WikiText-2 word level (valid), from the model file.

Reads the bond table of data/wt2.lex in bulk into arrays (the load path), evaluates
perplexity for the ladder truncated at each order, and measures page reads per word
on the paged path (cold cache).
"""
import sys, os, json, time
sys.path.insert(0, ".")
import numpy as np
from lexicon.model import Lexicon, bond_arrays
from lexicon import bond as B

t0 = time.time()
MODEL = sys.argv[1] if len(sys.argv) > 1 else "data/wt2.lex"
m = Lexicon.load(MODEL, cache=8192)
h = m.h
A = bond_arrays(m)
U = A["keys"]
coord = A["coord"]
cc = A["cvals"].astype(np.float64)
tot = A["tot"].astype(np.float64)
n1 = A["n1"].astype(np.float64); n2 = A["n2"].astype(np.float64)
n3p = A["n3p"].astype(np.float64)
ev1 = A["ev1"].astype(np.float64); ev2 = A["ev2"].astype(np.float64)
ev3 = A["ev3"].astype(np.float64); evc = A["evc"].astype(np.float64)
assert bool(np.all(coord[1:] > coord[:-1])), "cells not in key order"
print("bond table", len(U), "keys", len(cc), "cells (", int(h["n_bcells"]), "stored, ",
      int(h.get("n_single", 0)), "keys inline) %.1fs" % (time.time() - t0))

V = m.V
stoi = {m.word(i): i for i in range(1, V + 1)}
va_tok = open("data/wt2_valid.txt").read().split()
va = np.array([stoi.get(w, 0) for w in va_tok], dtype=np.int32)
K = h["K"]; P0 = m.p0()

def lookup(kk, ww):
    idx = np.searchsorted(U, kk).astype(np.int64)
    ok = idx < len(U)
    ok[ok] = U[idx[ok]] == kk[ok]
    target = idx * (1 << 32) + ww.astype(np.int64)
    pos = np.clip(np.searchsorted(coord, target), 0, len(coord) - 1)
    hit = ok & (coord[pos] == target)
    idxc = np.clip(idx, 0, len(U) - 1)
    return ok, idxc, np.where(hit, cc[pos], 0.0)

res = {}
L = len(va) - 1 - K
tgt = va[K + 1:K + 1 + L]
alpha = h.get("alpha")                     # the fitted mixing weights, when the loss was run
pmix = np.zeros(L, dtype=np.float64)
for Kuse in range(1, K + 1):
    p = P0[tgt].copy()
    for k in range(1, Kuse + 1):
        kk, ww = B.keys_for(va, k, m.marks)
        ok, idxc, c = lookup(kk, ww)
        off = K - (k - 1)
        sl = slice(off, off + L)
        c = c[sl]; ok = ok[sl]; idxc = idxc[sl]
        t = np.where(ok, tot[idxc], 0.0)
        nz = t > 0
        D1, D2, D3 = h["D"][k - 1]
        D = np.where(c == 1, D1, np.where(c == 2, D2, D3))
        gamma = (D1 * n1[idxc] + D2 * n2[idxc] + D3 * n3p[idxc] + ev1[idxc] * (1 - D1)
                 + ev2[idxc] * (2 - D2) - ev3[idxc] * D3 + evc[idxc]) / np.where(nz, t, 1.0)
        term = np.where(c > 0, np.maximum(c - D, 0.0) / np.where(nz, t, 1.0), 0.0)
        p = np.where(nz, term + gamma * p, p)
    ppl = float(np.exp(-np.log(np.clip(p, 1e-300, None)).mean()))
    res[Kuse] = round(ppl, 1)
    print("ladder K=%d ppl %.1f (%.0fs)" % (Kuse, ppl, time.time() - t0))
    if alpha is not None:
        pmix += alpha[Kuse - 1] * p
if alpha is not None:
    ppl = float(np.exp(-np.log(np.clip(pmix, 1e-300, None)).mean()))
    res["mixture"] = round(ppl, 1)
    res["alpha"] = [round(float(x), 4) for x in alpha]
    print("mixture over the rungs (fitted alpha) ppl %.1f (%.0fs)" % (ppl, time.time() - t0))

# page reads per predicted word on the paged ladder (cold cache), sampled positions
m2 = Lexicon.load(MODEL, cache=256)
rng = np.random.default_rng(7)
pos = rng.choice(np.arange(K + 1, len(va) - 1), size=400, replace=False)
reads = []
for t in pos:
    ctx = [int(x) for x in va[t - K:t]]
    m2.pager.reset_stats()
    r = m2.ladder(ctx)
    reads.append(r["reads"])
res["reads_per_word_cold"] = dict(mean=round(float(np.mean(reads)), 1), p50=float(np.median(reads)), max=int(np.max(reads)))
print("page reads per word cold: %.1f (p50 %.0f, max %d)" % (np.mean(reads), np.median(reads), np.max(reads)))
res["file_mb"] = round(os.path.getsize(MODEL) / 1e6, 1)
res["train_tokens"] = int(h["n_tokens"])
res["bytes_per_token"] = round(os.path.getsize(MODEL) / h["n_tokens"], 2)
res["keys"] = int(len(U)); res["cells"] = int(len(cc)); res["V"] = int(V)
res["single_keys"] = int(h.get("n_single", 0)); res["stored_cells"] = int(h["n_bcells"])
res["K"] = int(K); res["build_seconds"] = h["build_seconds"]
res["cap"] = int(h["cap"])
outname = "eval/" + os.path.splitext(os.path.basename(MODEL))[0] + "_results.json"
json.dump(res, open(outname, "w"), indent=1)
print(json.dumps(res, indent=1))
