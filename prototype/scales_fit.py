"""Fit a per-order discount scale (and the mixing weights) on a held-out tenth.

The published model takes its Kneser-Ney discounts from closed-form moment
estimates (Eq. 3).  Here they are multiplied by one fitted number per order
s_k, and the ladder mixing weights alpha are refitted with them, by coordinate
search on the cross-entropy of the held-out tenth.  Writes eval/scales.json.

    python3 prototype/scales_fit.py data/wt2_fit.lex data/wt2_dev10.txt
"""
import sys, json, time
sys.path.insert(0, ".")
import numpy as np
from lexicon.model import Lexicon, bond_arrays, fit_mixture
from lexicon import bond as B

MODEL = sys.argv[1] if len(sys.argv) > 1 else "data/wt2_fit.lex"
DEV = sys.argv[2] if len(sys.argv) > 2 else "data/wt2_dev10.txt"
GRID = [0.8, 0.9, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.5, 1.6, 1.75]

t0 = time.time()
m = Lexicon.load(MODEL, cache=8192)
h = m.h
K = h["K"]
A = bond_arrays(m)
U = A["keys"]
coord = A["coord"]
cc = A["cvals"].astype(np.float64)
tot = A["tot"].astype(np.float64)
n1 = A["n1"].astype(np.float64)
n2 = A["n2"].astype(np.float64)
n3p = A["n3p"].astype(np.float64)
ev1 = A["ev1"].astype(np.float64)
ev2 = A["ev2"].astype(np.float64)
ev3 = A["ev3"].astype(np.float64)
evc = A["evc"].astype(np.float64)
P0 = m.p0()
stoi = {m.word(i): i for i in range(1, m.V + 1)}
va = np.array([stoi.get(w, 0) for w in open(DEV).read().split()], dtype=np.int32)
L = len(va) - 1 - K
tgt = va[K + 1:K + 1 + L]
rows = {}
for k in range(1, K + 1):
    kk, ww = B.keys_for(va, k, m.marks)
    idx = np.searchsorted(U, kk).astype(np.int64)
    ok = idx < len(U)
    ok[ok] = U[idx[ok]] == kk[ok]
    target = idx * (1 << 32) + ww.astype(np.int64)
    pos = np.clip(np.searchsorted(coord, target), 0, len(coord) - 1)
    hit = ok & (coord[pos] == target)
    idxc = np.clip(idx, 0, len(U) - 1)
    c = np.where(hit, cc[pos], 0.0)
    off = K - (k - 1)
    sl = slice(off, off + L)
    rows[k] = (c[sl], ok[sl], idxc[sl])
print("loaded in %.0fs, %d held-out positions" % (time.time() - t0, L), flush=True)


def probs(scales):
    out = []
    for Kuse in range(1, K + 1):
        p = P0[tgt].copy()
        for k in range(1, Kuse + 1):
            c, ok, idx = rows[k]
            t = np.where(ok, tot[idx], 0.0)
            nz = t > 0
            D1, D2, D3 = h["D"][k - 1]
            s = scales[k - 1]
            D1, D2, D3 = D1 * s, D2 * s, D3 * s
            D = np.where(c == 1, D1, np.where(c == 2, D2, D3))
            gamma = (D1 * n1[idx] + D2 * n2[idx] + D3 * n3p[idx] + ev1[idx] * (1 - D1)
                     + ev2[idx] * (2 - D2) - ev3[idx] * D3 + evc[idx]) / np.where(nz, t, 1.0)
            term = np.where(c > 0, np.maximum(c - D, 0.0) / np.where(nz, t, 1.0), 0.0)
            p = np.where(nz, term + gamma * p, p)
        out.append(p)
    return np.array(out)


# a discount above the count it discounts would make the ladder a signed measure
# rather than a distribution: D_1 <= 1, D_2 <= 2, D_3 <= 3
LIMIT = [min([1.0 / d if i == 0 else (i + 1) / d for i, d in enumerate(row) if d > 0])
         for row in h["D"]]
print("validity limits per order:", [round(x, 3) for x in LIMIT], flush=True)
GRID = [g for g in GRID]


UNCON = "--unconstrained" in sys.argv


def valid(scales):
    if UNCON:
        return True
    return all(scales[k] <= LIMIT[k] * (1 - 1e-9) for k in range(K))


def score(scales):
    P = probs(scales)
    a, _ = fit_mixture(P, iters=40, log=lambda *x: None)
    nll = float(-np.log(np.clip(a @ P, 1e-300, None)).mean())
    return a, nll, float(np.exp(nll))


scales = [1.0] * K
a, nll, ppl = score(scales)
best = dict(scales=list(scales), alpha=[float(x) for x in a], nll=nll, ppl=ppl)
print("start: ppl %.2f alpha %s" % (ppl, np.array2string(a, precision=4)), flush=True)
trace = [(0, best["ppl"])]
step = 0
for sweep in range(2):
    for k in range(K):
        cur = scales[k]
        for v in sorted(set(GRID + [round(LIMIT[k], 4)])):
            if v == cur:
                continue
            trial = list(scales)
            trial[k] = v
            if not valid(trial):
                continue
            a, nll, ppl = score(trial)
            step += 1
            if ppl < best["ppl"] - 1e-6:
                scales, best = trial, dict(scales=list(trial), alpha=[float(x) for x in a], nll=nll, ppl=ppl)
            trace.append((step, round(ppl, 2)))
        print("sweep %d order %d: scales %s ppl %.2f" % (sweep + 1, k + 1,
              np.array2string(np.array(scales), precision=2), best["ppl"]), flush=True)
    # alpha polish at the current scales
    a, nll, ppl = score(scales)
    if ppl < best["ppl"]:
        best = dict(scales=list(scales), alpha=[float(x) for x in a], nll=nll, ppl=ppl)
    print("sweep %d done: ppl %.2f alpha %s (%.0fs)" % (sweep + 1, best["ppl"],
          np.array2string(np.array(best["alpha"]), precision=4), time.time() - t0), flush=True)

json.dump(dict(model=MODEL, dev=DEV, tokens=int(L), best=best, grid=GRID, limits=LIMIT,
               unconstrained=bool(UNCON), seconds=round(time.time() - t0, 1), trace=trace),
          open("eval/scales_unconstrained.json" if UNCON else "eval/scales.json", "w"), indent=1)
print("best ppl %.2f scales %s alpha %s" % (best["ppl"], best["scales"], np.round(best["alpha"], 4)), flush=True)
