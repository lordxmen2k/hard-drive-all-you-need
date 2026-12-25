"""Sweep the adaptive stream decoder's settings on the held-out tenth, then confirm on valid.

Settings: the stream orders, the discount, the mixture weight lam, and whether the
recency window of words is mixed in on top of it.

    python3 prototype/adaptive2.py
"""
import sys, json, time
sys.path.insert(0, ".")
import numpy as np
from lexicon.model import Lexicon, rung_probs

T0 = time.time()


def model_probs(model_path, text_path):
    m = Lexicon.load(model_path, cache=8192)
    stoi = {m.word(i): i for i in range(1, m.V + 1)}
    va = np.array([stoi.get(w, 0) for w in open(text_path).read().split()], dtype=np.int32)
    P = rung_probs(m, va)
    K = m.h["K"]
    alpha = m.h.get("alpha")
    p = np.clip(np.asarray(alpha) @ P if alpha is not None else P[-1], 1e-300, None)
    tgt = va[K + 1:K + 1 + len(p)]
    return p, tgt, m.V, K


def stream_probs(tgt, V, Kmax, Kctx, D, half_life=None):
    """Causal KN over the stream, orders 1..Kmax; half_life decays old counts if given."""
    n = len(tgt)
    out = np.empty(n)
    cnt = [None] + [dict() for _ in range(Kmax)]
    tot = [None] + [dict() for _ in range(Kmax)]
    nd = [None] + [dict() for _ in range(Kmax)]
    uni = {}
    seen = 0
    hist = [0] * Kctx
    for t in range(n):
        w = int(tgt[t])
        p = (uni.get(w, 0) + 1.0) / (seen + V)
        for k in range(1, Kmax + 1):
            if k > seen:
                break
            key = tuple(hist[Kctx - k:])
            d = cnt[k].get(key)
            if not d:
                continue
            c = d.get(w, 0)
            tt = tot[k][key]
            if tt:
                p = (max(c - D, 0.0) + (D * nd[k][key]) * p) / tt
        out[t] = max(p, 1e-300)
        uni[w] = uni.get(w, 0) + 1
        seen += 1
        for k in range(1, Kmax + 1):
            key = tuple(hist[Kctx - k:])
            d = cnt[k].get(key)
            if d is None:
                cnt[k][key] = {w: 1}
                tot[k][key] = 1
                nd[k][key] = 1
            else:
                if w in d:
                    d[w] += 1
                else:
                    d[w] = 1
                    nd[k][key] += 1
                tot[k][key] += 1
        hist = hist[1:] + [w] if Kctx > 1 else [w]
    return out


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


def ppl(p):
    return float(np.exp(-np.log(np.clip(p, 1e-300, None)).mean()))


def main():
    p_dev, t_dev, V, K = model_probs("data/wt2_fit.lex", "data/wt2_dev10.txt")
    p_val, t_val, _, _ = model_probs("data/wt2.lex", "data/wt2_valid.txt")
    print("dev base %.2f valid base %.2f (%.0fs)" % (ppl(p_dev), ppl(p_val), time.time() - T0), flush=True)
    out = dict(dev_base=round(ppl(p_dev), 2), valid_base=round(ppl(p_val), 2), configs={})
    best = None
    for Kmax, Kctx in ((5, 5), (8, 8)):
        for D in (0.5, 0.75, 1.0):
            tag = "o%d_D%.2f" % (Kmax, D)
            s_dev = stream_probs(t_dev, V, Kmax, Kctx, D)
            s_val = stream_probs(t_val, V, Kmax, Kctx, D)
            for lam in (0.10, 0.20, 0.25, 0.30, 0.35, 0.40):
                t2 = ppl((1 - lam) * p_dev + lam * s_dev)
                print("  %s lam %.2f dev %.2f  (stream alone %.1f)" % (tag, lam, t2, ppl(s_dev)), flush=True)
                if best is None or t2 < best[0]:
                    best = (t2, tag, lam, Kmax, Kctx, D, s_dev, s_val)
    q_dev, tag, lam, Kmax, Kctx, D, s_dev, s_val = best
    print("best on dev: %s lam %.2f dev %.2f" % (tag, lam, q_dev), flush=True)
    pv = (1 - lam) * p_val + lam * s_val
    print("valid with the adaptive decoder: %.2f (from %.2f)" % (ppl(pv), ppl(p_val)), flush=True)
    out["best"] = dict(tag=tag, lam=lam, Kmax=Kmax, Kctx=Kctx, D=D, dev=round(q_dev, 2),
                       valid=round(ppl(pv), 2))
    # the recency window on top of it
    best2 = None
    for L in (250, 1000, 4000):
        cd = window_counts(t_dev, L)
        cv = window_counts(t_val, L)
        for mu in (0.02, 0.05, 0.10, 0.15, 0.20):
            t3 = ppl((1 - mu) * ((1 - lam) * p_dev + lam * s_dev) + mu * cd)
            print("  + window L=%5d mu %.2f dev %.2f" % (L, mu, t3), flush=True)
            if best2 is None or t3 < best2[0]:
                best2 = (t3, L, mu)
    t3, L, mu = best2
    v3 = ppl((1 - mu) * pv + mu * window_counts(t_val, L))
    print("best with the window too: L=%d mu=%.2f dev %.2f valid %.2f" % (L, mu, t3, v3), flush=True)
    out["with_window"] = dict(L=L, mu=mu, dev=round(t3, 2), valid=round(v3, 2))
    json.dump(out, open("eval/adaptive.json", "w"), indent=1)
    print("total %.0fs" % (time.time() - T0))


if __name__ == "__main__":
    main()
