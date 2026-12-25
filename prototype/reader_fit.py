"""Fit the reader's settings on the held-out tenth and confirm on valid, for any model pair.

    python3 prototype/reader_fit.py DEV_MODEL DEV_TEXT VALID_MODEL VALID_TEXT OUT_JSON CACHE_NPZ
"""
import sys, os, json, time
sys.path.insert(0, ".")
import numpy as np
from lexicon.model import Lexicon, rung_probs
from lexicon.reader import Reader

T0 = time.time()


def file_probs(model_path, text_path):
    m = Lexicon.load(model_path, cache=8192)
    stoi = {m.word(i): i for i in range(1, m.V + 1)}
    va = np.array([stoi.get(w, 0) for w in open(text_path).read().split()], dtype=np.int32)
    P = rung_probs(m, va)
    K = m.h["K"]
    alpha = m.h.get("alpha")
    p = np.clip(np.asarray(alpha) @ P if alpha is not None else P[-1], 1e-300, None)
    tgt = va[K + 1:K + 1 + len(p)]
    return p, tgt


def stream_pass(tgt, orders=8, discount=0.75):
    rd = Reader(orders=orders, discount=discount, lam=0.0, mu=0.0)
    A = np.empty(len(tgt)); G = np.empty(len(tgt))
    for t, w in enumerate(tgt):
        a, g = rd.stack(int(w))
        A[t] = a; G[t] = g
        rd.update(int(w))
    return A, G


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
    cnt = (np.arange(n, dtype=np.int64) - q).astype(np.float64)
    out = np.empty(n)
    out[pos] = cnt
    return out / np.minimum(np.arange(1, n + 1), L)


def ppl(p):
    return float(np.exp(-np.log(np.clip(p, 1e-300, None)).mean()))


def main():
    a = sys.argv[1:]
    dev_model, dev_text, val_model, val_text = a[0], a[1], a[2], a[3]
    out_json = a[4] if len(a) > 4 else "eval/reader_fit.json"
    cache = a[5] if len(a) > 5 else "eval/_reader_arrays.npz"
    data = {}
    store = {}
    for tag, mp, tf in (("dev", dev_model, dev_text), ("valid", val_model, val_text)):
        p_file, tgt = file_probs(mp, tf)
        data[tag] = dict(p_file=p_file, tgt=tgt)
        store[tag + "_p"] = p_file.astype(np.float32)
        store[tag + "_t"] = tgt
        print("%s: %d tokens, p_file %.2f" % (tag, len(tgt), ppl(p_file)), flush=True)
    np.savez_compressed(cache, **store)
    res = {}
    best = None
    streams = {}
    for orders in (5, 8):
        for discount in (0.6, 0.75, 0.9):
            for tag in ("dev", "valid"):
                streams[(tag, orders, discount)] = stream_pass(data[tag]["tgt"], orders, discount)
    for orders in (5, 8):
        for discount in (0.6, 0.75, 0.9):
            win = {}
            for L in (250, 1000, 4000, 8000):
                win[("dev", L)] = window_counts(data["dev"]["tgt"], L)
                win[("valid", L)] = window_counts(data["valid"]["tgt"], L)
            for lam in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
                for mu in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
                    for L in (250, 1000, 4000, 8000):
                        q = {}
                        for tag in ("dev", "valid"):
                            d = data[tag]
                            A, G = streams[(tag, orders, discount)]
                            ps = A + G * d["p_file"]
                            p = (1 - lam) * d["p_file"] + lam * ps
                            p = (1 - mu) * p + mu * win[(tag, L)]
                            q[tag] = ppl(p)
                        key = "o%d_d%.2f_lam%.2f_mu%.2f_L%d" % (orders, discount, lam, mu, L)
                        res[key] = dict(dev=round(q["dev"], 2), valid=round(q["valid"], 2))
                        if best is None or q["dev"] < best[0]:
                            best = (q["dev"], q["valid"], orders, discount, lam, mu, L)
    qd, qv, orders, discount, lam, mu, L = best
    print("best on dev: orders %d discount %.2f lam %.2f mu %.2f L %d -> dev %.2f valid %.2f"
          % (orders, discount, lam, mu, L, qd, qv), flush=True)
    json.dump(dict(base=dict(dev=round(ppl(data["dev"]["p_file"]), 2), valid=round(ppl(data["valid"]["p_file"]), 2)),
                   best=dict(orders=orders, discount=discount, lam=lam, mu=mu, L=L,
                             dev=round(qd, 2), valid=round(qv, 2)), grid=res),
              open(out_json, "w"), indent=1)
    print("total %.0fs" % (time.time() - T0))


if __name__ == "__main__":
    main()
