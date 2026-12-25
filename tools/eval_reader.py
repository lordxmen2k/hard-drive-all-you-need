"""Perplexity of the file with the decoder's reader: the ladder plus what it has read.

    python3 tools/eval_reader.py data/wt2.lex data/wt2_valid.txt --lam 0.30 --mu 0.10
    python3 tools/eval_reader.py data/wt2.lex data/wt2_valid.txt --sweep

The file contributes p_file through the paged ladder (one decode per position); the
reader's settings are fitted on a held-out slice by --sweep, and the caller reports the
chosen ones on the stream it was tuned on.
"""
import sys, os, json, time
sys.path.insert(0, ".")
import numpy as np
from lexicon.model import Lexicon
from lexicon.reader import Reader


def _rss_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 1024.0
    return 0.0


def run(m, va, opts, limit=None, stride=None):
    K = m.h["K"]
    pos = list(range(K + 1, len(va) - 1))
    if stride and stride > 1:
        pos = pos[::stride]
    if limit:
        pos = pos[:limit]
    rd = Reader(**opts)
    nll = []
    for t in pos:
        ctx = [int(x) for x in va[t - K:t]]
        r = m.ladder(ctx)
        p_file = float(r["p"][va[t]])
        p = rd.mixture(int(va[t]), p_file)
        nll.append(-np.log(max(p, 1e-300)))
        rd.update(int(va[t]))
    nll = np.array(nll)
    return float(np.exp(nll.mean())), float(nll.mean()), rd


def main():
    args = sys.argv[1:]
    model = args[0]
    text = args[1] if len(args) > 1 and not args[1].startswith("--") else "data/wt2_valid.txt"
    limit = stride = None
    sweep = False
    lam = mu = orders = discount = window = None
    i = 2
    while i < len(args):
        if args[i] == "--limit":
            limit = int(args[i + 1]); i += 2
        elif args[i] == "--stride":
            stride = int(args[i + 1]); i += 2
        elif args[i] == "--lam":
            lam = float(args[i + 1]); i += 2
        elif args[i] == "--mu":
            mu = float(args[i + 1]); i += 2
        elif args[i] == "--orders":
            orders = int(args[i + 1]); i += 2
        elif args[i] == "--discount":
            discount = float(args[i + 1]); i += 2
        elif args[i] == "--window":
            window = int(args[i + 1]); i += 2
        elif args[i] == "--sweep":
            sweep = True; i += 1
        else:
            i += 1
    t0 = time.time()
    m = Lexicon.load(model, cache=8192)
    stoi = {m.word(i): i for i in range(1, m.V + 1)}
    va = np.array([stoi.get(w, 0) for w in open(text).read().split()], dtype=np.int32)
    if sweep:
        best = None
        for la in (0.15, 0.20, 0.25, 0.30, 0.35):
            for mu_ in (0.0, 0.05, 0.10, 0.15):
                q, n, _ = run(m, va, dict(lam=la, mu=mu_), limit=limit, stride=stride)
                print("lam %.2f mu %.2f -> ppl %.2f" % (la, mu_, q), flush=True)
                if best is None or q < best[0]:
                    best = (q, la, mu_)
        print("best: lam %.2f mu %.2f ppl %.2f" % (best[1], best[2], best[0]), flush=True)
        lam, mu = best[1], best[2]
    opts = dict(lam=0.30 if lam is None else lam, mu=0.10 if mu is None else mu,
                orders=8 if orders is None else orders, discount=0.75 if discount is None else discount,
                window=250 if window is None else window)
    q, n, rd = run(m, va, opts, limit=limit, stride=stride)
    res = dict(model=model, text=text, tokens=rd.words_read, ppl=round(q, 2), nll=round(n, 5),
               orders=opts["orders"], discount=opts["discount"], lam=opts["lam"], mu=opts["mu"],
               window=opts["window"], seconds=round(time.time() - t0, 1),
               ram_mb=round(_rss_mb(), 1))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
