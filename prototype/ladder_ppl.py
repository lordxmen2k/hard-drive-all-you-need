import time, math, sys
import numpy as np
from lexicon.bond import keys_for

t0 = time.time()

def load(p):
    with open(p) as f:
        return f.read().split()

train = load("data/wt2_train.txt")
valid = load("data/wt2_valid.txt")

# vocabulary: top V, rest <unk> (id 0)
from collections import Counter
cnt = Counter(train)
V = 20000
vocab = ["<unk>"] + [w for w, _ in cnt.most_common(V)]
stoi = {w: i for i, w in enumerate(vocab)}
V = len(vocab)
tr = np.array([stoi.get(w, 0) for w in train], dtype=np.int32)
va = np.array([stoi.get(w, 0) for w in valid], dtype=np.int32)
N = len(tr)
print("V", V, "train", N, "valid", len(va), "%.0fs" % (time.time() - t0))

rng = np.random.default_rng(20261224)
marks = rng.integers(0, 2**63, size=V, dtype=np.uint64) * np.uint64(2) + rng.integers(0, 2, size=V, dtype=np.uint64)

K = 5
allk = []; allw = []
for k in range(1, K + 1):
    kk, ww = keys_for(tr, k, marks)
    allk.append(kk); allw.append(ww)
allk = np.concatenate(allk); allw = np.concatenate(allw).astype(np.int32)
print("pairs", len(allk), "%.0fs" % (time.time() - t0))

order = np.lexsort((allw, allk))
sk = allk[order]; sw = allw[order]
chg = np.empty(len(sk), dtype=bool); chg[0] = True
chg[1:] = (sk[1:] != sk[:-1]) | (sw[1:] != sw[:-1])
starts = np.flatnonzero(chg)
uk = sk[starts]; uw = sw[starts]; un = np.diff(np.append(starts, len(sk))).astype(np.int32)
kchg = np.empty(len(uk), dtype=bool); kchg[0] = True
kchg[1:] = uk[1:] != uk[:-1]
kstart = np.flatnonzero(kchg)
U = uk[kstart]
kidx = np.repeat(np.arange(len(U)), np.diff(np.append(kstart, len(uk))))
coord = kidx.astype(np.int64) * (1 << 32) + uw.astype(np.int64)
totals = np.add.reduceat(un.astype(np.int64), kstart)
print("unique keys", len(U), "unique pairs", len(uk), "%.0fs" % (time.time() - t0))

uni = np.bincount(tr, minlength=V).astype(np.float64) + 1.0
P0 = uni / uni.sum()

def counts_at(seq, k):
    """(c of true next word, total of the context) for every position with >= k context."""
    kk, ww = keys_for(seq, k, marks)
    idx = np.searchsorted(U, kk).astype(np.int64)
    ok = (idx < len(U))
    ok[ok] = U[idx[ok]] == kk[ok]
    target = idx * (1 << 32) + ww.astype(np.int64)
    pos = np.searchsorted(coord, target)
    posc = np.clip(pos, 0, len(coord) - 1)
    hit = ok & (coord[posc] == target)
    c = np.where(hit, un[posc].astype(np.float64), 0.0)
    n = np.where(ok, totals[np.clip(idx, 0, len(U) - 1)].astype(np.float64), 0.0)
    return c, n

# evaluation over positions t = K..len-1
def evaluate(seq, alphas):
    # arrays c_k, n_k aligned over positions t = K .. len(seq)-2 (predicting seq[t+1])
    L = len(seq) - 1 - K
    c = [np.zeros(L) for _ in range(K + 1)]
    n = [np.zeros(L) for _ in range(K + 1)]
    for k in range(1, K + 1):
        ck, nk = counts_at(seq, k)
        # positions t=k-1..len-2 for order k; we want t=K..len-2 -> offset k-1
        off = K - (k - 1)
        c[k] = ck[off:off + L]; n[k] = nk[off:off + L]
    tgt = seq[K + 1: K + 1 + L]
    p = P0[tgt]
    for k in range(1, K + 1):
        a = alphas[k]
        p = (c[k] + a * p) / (n[k] + a)
    return p

def ppl(seq, alphas):
    p = evaluate(seq, alphas)
    return float(np.exp(-np.log(np.clip(p, 1e-300, None)).mean()))

alphas = [0.0] + [1.0] * K
print("start ppl", ppl(va, alphas), "%.0fs" % (time.time() - t0))
# greedy tuning
for k in range(1, K + 1):
    best = (1e9, None)
    for a in [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0]:
        alphas[k] = a
        v = ppl(va, alphas)
        if v < best[0]: best = (v, a)
    alphas[k] = best[1]
    print("k=%d alpha=%.2f ppl=%.1f" % (k, best[1], best[0]), "%.0fs" % (time.time() - t0))
print("alphas", alphas)
print("final ppl %.1f" % ppl(va, alphas), "%.0fs" % (time.time() - t0))
