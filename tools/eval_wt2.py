"""Measure the ladder decoder on WikiText-2 word level (valid), from the model file.

Reads the bond table of data/wt2.lex in bulk into arrays (the load path), evaluates
perplexity for the ladder truncated at each order, and measures page reads per word
on the paged path (cold cache).
"""
import sys, os, json, time
sys.path.insert(0, ".")
import numpy as np
from lexicon.model import Lexicon
from lexicon import bond as B
from lexicon.store import read_entries

t0 = time.time()
MODEL = sys.argv[1] if len(sys.argv) > 1 else "data/wt2.lex"
m = Lexicon.load(MODEL, cache=8192)
h = m.h
ent = read_entries(m.pager, h["bond_root"])
U = ent["key"].astype(np.uint64)
nc = ent["b"].astype(np.int64)
celloff = ent["a"].astype(np.int64)
tot = ent["c"].astype(np.float64)
n1 = ent["d"].astype(np.float64); n2 = ent["e"].astype(np.float64)
n3p = ent["f"].astype(np.float64)
ev1 = ent["g"].astype(np.float64); ev2 = ent["h"].astype(np.float64)
ev3 = ent["i"].astype(np.float64); evc = ent["j"].astype(np.float64)
raw = m.pager.span(h["bcells_off"] * 4096, int(h["n_bcells"]) * 8)
cells = np.frombuffer(raw, dtype=np.uint32)
cw = cells[0::2].astype(np.int64); cc = cells[1::2].astype(np.float64)
assert np.all(celloff + nc <= h["n_bcells"])
kidx = np.repeat(np.arange(len(U), dtype=np.int64), nc)
coord = kidx * (1 << 32) + cw
assert bool(np.all(coord[1:] > coord[:-1])), "cells not in key order"
print("bond table", len(U), "keys", len(cw), "cells %.1fs" % (time.time() - t0))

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
res["keys"] = int(len(U)); res["cells"] = int(len(cw)); res["V"] = int(V)
res["K"] = int(K); res["build_seconds"] = h["build_seconds"]
res["cap"] = int(h["cap"])
outname = "eval/" + os.path.splitext(os.path.basename(MODEL))[0] + "_results.json"
json.dump(res, open(outname, "w"), indent=1)
print(json.dumps(res, indent=1))
