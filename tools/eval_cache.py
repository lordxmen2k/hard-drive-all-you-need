"""Perplexity with a word cache: the ladder mixed with words seen recently.

The file does not change.  The decoder keeps the last L predicted tokens (and the
history before them) in RAM and mixes their histogram with the ladder:
p = (1 - lam) * p_ladder + lam * count_in_window / L.  lam and L are chosen on the
held-out tenth of the training text (a model built with --dev-frac), then applied
to the validation set of the model of record.

    python3 tools/eval_cache.py data/wt2_fit.lex data/wt2_dev10.txt data/wt2.lex
"""
import sys, os, json, time
sys.path.insert(0, ".")
import numpy as np
from lexicon.model import Lexicon, rung_probs

t0 = time.time()
DEV_MODEL = sys.argv[1] if len(sys.argv) > 1 else "data/wt2_fit.lex"
DEV_FILE = sys.argv[2] if len(sys.argv) > 2 else "data/wt2_dev10.txt"
TEST_MODEL = sys.argv[3] if len(sys.argv) > 3 else "data/wt2.lex"
TEST_FILE = sys.argv[4] if len(sys.argv) > 4 else "data/wt2_valid.txt"


def probs(model, path):
    """The model's per-position probability of the realised word."""
    V = model.V
    stoi = {model.word(i): i for i in range(1, V + 1)}
    toks = open(path).read().split()
    va = np.array([stoi.get(w, 0) for w in toks], dtype=np.int32)
    P = rung_probs(model, va)
    alpha = model.h.get("alpha")
    if alpha is not None:
        p = np.clip(np.asarray(alpha) @ P, 1e-300, None)
    else:
        p = np.clip(P[-1], 1e-300, None)
    K = model.h["K"]
    return p, va[K + 1:K + 1 + len(p)]


def ppl(p):
    return float(np.exp(-np.log(np.clip(p, 1e-300, None)).mean()))


def window_counts(tgt, L):
    """count of the target word in the L tokens before it (targets are aligned)."""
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


def cached(p, tgt, lam, L):
    c = window_counts(tgt, L)
    return np.clip((1 - lam) * p + lam * c, 1e-300, None)


m_dev = Lexicon.load(DEV_MODEL, cache=8192)
p_dev, t_dev = probs(m_dev, DEV_FILE)
print("dev %d tokens, ladder ppl %.2f (%.0fs)" % (len(p_dev), ppl(p_dev), time.time() - t0), flush=True)
best = (None, None, ppl(p_dev))
for L in (250, 1000, 4000):
    for lam in (0.02, 0.05, 0.10, 0.20, 0.30):
        q = ppl(cached(p_dev, t_dev, lam, L))
        print("  dev L=%5d lam=%.2f ppl %.2f" % (L, lam, q), flush=True)
        if q < best[2]:
            best = (L, lam, q)
L, lam, dev_ppl = best
print("chosen on dev: L=%d lam=%.2f dev ppl %.2f (from %.2f)" % (L, lam, dev_ppl, ppl(p_dev)), flush=True)

m_te = Lexicon.load(TEST_MODEL, cache=8192)
p_te, t_te = probs(m_te, TEST_FILE)
base = ppl(p_te)
with_cache = ppl(cached(p_te, t_te, lam, L))
print("valid: ladder %.2f -> with the cache %.2f (L=%d lam=%.2f)" % (base, with_cache, L, lam), flush=True)
json.dump(dict(L=L, lam=lam, dev_ppl=round(dev_ppl, 2), dev_base=round(ppl(p_dev), 2),
               valid_base=round(base, 2), valid_cache=round(with_cache, 2),
               ram_kb=round(4 * L / 1024.0, 1)),
          open("eval/cache.json", "w"), indent=1)
print("wrote eval/cache.json in %.0fs" % (time.time() - t0), flush=True)
