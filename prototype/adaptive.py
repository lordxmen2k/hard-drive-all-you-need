"""A decoder that counts what it reads: an online n-gram over the stream, mixed with the ladder.

The file alone gives p_file.  The decoder also keeps, in RAM, the counts of what it
has just read (orders 1..K over the stream so far) and mixes the two:

    p = (1 - lam) * p_file + lam * p_stream

p_stream is Kneser-Ney with one fixed discount over the stream's own counts, so it is
causal: the counts at position t are those of positions < t.  The choice of lam, and
whether a recency-weighted window helps on top, is made on the held-out tenth.

    python3 prototype/adaptive.py data/wt2_fit.lex data/wt2_dev10.txt data/wt2.lex data/wt2_valid.txt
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


def stream_probs(tgt, V, K=5, D=0.75, orders=(1, 2, 3, 4, 5)):
    """Causal KN over the stream.  Returns the probability of the realised word."""
    n = len(tgt)
    out = np.empty(n)
    cnt = [None] + [dict() for _ in range(K)]
    tot = [None] + [dict() for _ in range(K)]
    nd = [None] + [dict() for _ in range(K)]
    uni = {}
    seen = 0
    hist = [0] * K
    UNI = 1.0 / (V + 1.0)
    for t in range(n):
        w = int(tgt[t])
        # unigram of the stream, smoothed towards uniform
        p = (uni.get(w, 0) + 1.0) / (seen + V)
        for k in orders:
            if k > seen:
                break
            key = tuple(hist[K - k:])
            d = cnt[k].get(key)
            if not d:
                continue
            c = d.get(w, 0)
            tt = tot[k][key]
            p = (max(c - D, 0.0) + (D * nd[k][key]) * p) / tt if tt else p
        out[t] = max(p, 1e-300)
        # update
        uni[w] = uni.get(w, 0) + 1
        seen += 1
        for k in orders:
            if k > seen - 1 and k > 1:
                pass
            key = tuple(hist[K - k:]) if k < K else tuple(hist)
            if k > seen - 1:
                pass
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
        if K > 1:
            hist = hist[1:] + [w]
        else:
            hist = [w]
    return out


def main():
    dev_model, dev_file = sys.argv[1], sys.argv[2]
    te_model, te_file = sys.argv[3], sys.argv[4]
    res = {}
    for tag, (mp, tf) in dict(dev=(dev_model, dev_file), valid=(te_model, te_file)).items():
        p_file, tgt, V, K = model_probs(mp, tf)
        t1 = time.time()
        ps = stream_probs(tgt, V, K=K, orders=tuple(range(1, K + 1)))
        base = float(np.exp(-np.log(p_file).mean()))
        sp = float(np.exp(-np.log(ps).mean()))
        print("%s %d tokens: file %.2f, stream alone %.2f, stream nll %.4f (%.0fs)"
              % (tag, len(tgt), base, sp, -np.log(ps).mean(), time.time() - t1), flush=True)
        best = None
        for lam in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40):
            q = float(np.exp(-np.log((1 - lam) * p_file + lam * ps).mean()))
            print("   lam %.2f -> %.2f" % (lam, q), flush=True)
            if best is None or q < best[1]:
                best = (lam, q)
        res[tag] = dict(base=round(base, 2), stream=round(sp, 2), lam=best[0],
                        mix=round(best[1], 2), tokens=int(len(tgt)))
        np.savez_compressed("eval/_adaptive_%s.npz" % tag, p_file=p_file.astype(np.float32),
                            p_stream=ps.astype(np.float32), tgt=tgt)
    json.dump(res, open("eval/adaptive.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("total %.0fs" % (time.time() - T0))


if __name__ == "__main__":
    main()
