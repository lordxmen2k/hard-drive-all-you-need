"""Perplexity against the vocabulary size, and the decoder cache on top of each.

The output space of the model is the V most frequent words of its corpus; every other
token is <unk>.  The same 2 051 910 tokens of WT2 train are modelled at several V and
each model is scored on the same validation stream (all 213 880 predicted positions).

    python3 prototype/vocab_sweep.py
"""
import sys, os, json, time, gc
sys.path.insert(0, ".")
import numpy as np
from lexicon.model import Lexicon, build, rung_probs

T0 = time.time()
CORPUS = "data/wt2_train.txt"
VALID = "data/wt2_valid.txt"
VS = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else
                       "1000,2000,4000,8000,12000,20000,33000".split(","))]
K = 5


def window_counts(tgt, L):
    n = len(tgt)
    key = (tgt.astype(np.int64) << 32) + np.arange(n, dtype=np.int64)
    order = np.argsort(key)
    sk = key[order]
    pos = order.astype(np.int64)
    grp = tgt[order].astype(np.int64)
    gstart = np.searchsorted(sk, grp << 32)
    tgtkey = (grp << 32) + np.maximum(pos - L, 0)
    q = np.maximum(np.searchsorted(sk, tgtkey), gstart)
    cnt = np.arange(n, dtype=np.int64) - q
    out = np.empty(n, dtype=np.float64)
    out[pos] = cnt
    return out / float(L)


out = {}
for V in VS:
    path = "data/wt2_v%d.lex" % V
    if not os.path.exists(path):
        build(corpus=CORPUS, out=path, vocab=V, orders=(1, 2, 3, 4, 5), cap=100000,
              mode="stream", sentences=False, postings=False, dev_frac=0.0, log=lambda m: None)
    m = Lexicon.load(path, cache=8192)
    stoi = {m.word(i): i for i in range(1, m.V + 1)}
    va = np.array([stoi.get(w, 0) for w in open(VALID).read().split()], dtype=np.int32)
    P = rung_probs(m, va)
    Kk = m.h["K"]
    p = np.clip(P[-1], 1e-300, None)
    tgt = va[Kk + 1:Kk + 1 + len(p)]
    nll = -np.log(p)
    unk = tgt == 0
    row = dict(V=V, ppl=round(float(np.exp(nll.mean())), 1), nll=round(float(nll.mean()), 4),
               unk_rate=round(float(unk.mean()), 4),
               ppl_known=round(float(np.exp(nll[~unk].mean())), 1),
               ppl_unk=round(float(np.exp(nll[unk].mean())), 1),
               file_mb=round(os.path.getsize(path) / 1e6, 1))
    best = (None, 1e9, None)
    for L in (250, 1000, 4000):
        c = window_counts(tgt, L)
        for lam in (0.02, 0.05, 0.10, 0.20, 0.30):
            q = float(np.exp(-np.log(np.clip((1 - lam) * p + lam * c, 1e-300, None)).mean()))
            if q < best[1]:
                best = ((L, lam), q, None)
    row["cache"] = dict(L=best[0][0], lam=best[0][1], ppl=round(best[1], 1))
    out[str(V)] = row
    print("%6d  base %6.1f  unk %5.2f%%  known %6.1f  cache %6.1f (L=%d lam=%.2f)  %5.1f MB  %.0fs"
          % (V, row["ppl"], 100 * row["unk_rate"], row["ppl_known"], row["cache"]["ppl"],
             row["cache"]["L"], row["cache"]["lam"], row["file_mb"], time.time() - T0), flush=True)
    json.dump(out, open("eval/vocab_sweep.json", "w"), indent=1)
    del m, P, p
    gc.collect()
print("total %.0fs" % (time.time() - T0))
