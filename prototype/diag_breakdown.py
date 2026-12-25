import sys, time, json
sys.path.insert(0, ".")
import numpy as np
from lexicon.model import Lexicon, rung_probs

m = Lexicon.load("data/wt2.lex", cache=8192)
V = m.V
stoi = {m.word(i): i for i in range(1, V + 1)}
toks = open("data/wt2_valid.txt").read().split()
va = np.array([stoi.get(w, 0) for w in toks], dtype=np.int32)
K = m.h["K"]
P = rung_probs(m, va)
alpha = m.h.get("alpha")
p = np.clip(np.asarray(alpha) @ P, 1e-300, None)
p5 = np.clip(P[-1], 1e-300, None)
tgt = va[K + 1:K + 1 + len(p)]
nll = -np.log(p); nll5 = -np.log(p5)
unk = tgt == 0
print("tokens %d  unk %d (%.2f%%)" % (len(tgt), unk.sum(), 100 * unk.mean()))
print("overall  ppl %.2f (nll %.4f)   K=5 rung ppl %.2f" % (np.exp(nll.mean()), nll.mean(), np.exp(nll5.mean())))
print("unk      n %.0f%%  mean nll %.3f  ppl %.1f" % (100*unk.mean(), nll[unk].mean(), np.exp(nll[unk].mean())))
print("known    n %.1f%%  mean nll %.4f  ppl %.1f" % (100*(~unk).mean(), nll[~unk].mean(), np.exp(nll[~unk].mean())))
cnt = np.bincount(tgt[~unk], minlength=V+1).astype(np.float64)
# training-frequency buckets from the model? use p0 proxy: bucket by rung-prob
for lo, hi in [(0.0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.0)]:
    sel = (p >= lo) & (p < hi)
    print("p in [%.2f,%.2f)  share %.1f%%  acc %.3f" % (lo, hi, 100*sel.mean(), 1.0))
# top-k accuracy and mass
order = np.argsort(-p)
# how much of the probability mass sits on the top 1000 words overall
P0 = m.p0()
print("p0 entropy %.3f (ppl %.1f), unk p0 %.5f" % (-(P0*np.log(P0+1e-300)).sum(), np.exp(-(P0*np.log(P0+1e-300)).sum()), P0[0]))
# per rung breakdown
for k in range(K):
    print("rung %d alone ppl %.1f" % (k+1, np.exp(-np.log(np.clip(P[k],1e-300,None)).mean())))
# calibration: bucket by predicted p decile -> observed frequency
ps = p
edges = np.quantile(ps, np.linspace(0,1,11))
print("calibration: predicted vs mean -log p per decile")
for i in range(10):
    sel = (ps >= edges[i]) & (ps <= edges[i+1])
    print("  decile %d: pred p mean %.4f  nll %.3f" % (i, ps[sel].mean(), nll[sel].mean()))
# distribution of where loss comes from: top positions by nll
idx = np.argsort(-nll)[:40]
print("worst 40 positions (ppl %.0f total)" % np.exp(nll.mean()))
words = {i: w for w, i in stoi.items()}
for j in idx[:40]:
    t = int(tgt[j])
    ctx = [int(x) for x in va[j:K+1+j]] if False else [int(x) for x in va[j:j+K]]
    print("  nll %6.2f  p %7.2e  tgt %-14s ctx %s" % (nll[j], p[j], m.word(t) if t else "<unk>", " ".join(m.word(c) if c else "<unk>" for c in va[j:j+K])))
json.dump(dict(tokens=int(len(tgt)), unk_rate=round(float(unk.mean()),5),
               ppl=round(float(np.exp(nll.mean())),2), ppl_unk=round(float(np.exp(nll[unk].mean())),2),
               ppl_known=round(float(np.exp(nll[~unk].mean())),2)),
          open("eval/diag_breakdown.json","w"), indent=1)
