"""Cross-fit the mixing weights of the ladder: ten folds, each holding out a tenth.

For each fold the builder counts the other nine tenths and fits the weights on the
tenth held out; the mean of the fold weights is written into the model file named
on the command line, and every fold's loss is logged to eval/loss_cv.json.

    python3 tools/fit_loss_folds.py data/wt2_train.txt data/wt2.lex
"""
import json, os, sys, time
sys.path.insert(0, ".")
import numpy as np
from lexicon.model import Lexicon, build
from lexicon.store import PAGE

CORPUS = sys.argv[1] if len(sys.argv) > 1 else "data/wt2_train.txt"
TARGET = sys.argv[2] if len(sys.argv) > 2 else "data/wt2.lex"
FOLDS = 10
TMP = "data/_fold.lex"

t0 = time.time()
alphas, losses = [], []
for i in range(FOLDS):
    h = build(CORPUS, TMP, vocab=20000, mode="stream", orders=(1, 2, 3, 4, 5), cap=100000,
              bonds=True, sentences=False, postings=False, dev_fold=(i, FOLDS),
              loss_iters=80, log=lambda *a: None)
    alphas.append([float(x) for x in h["alpha"]])
    losses.append(dict(h["loss"]))
    print("fold %d of %d: dev ppl %.2f -> %.2f (%.0fs) alpha %s"
          % (i + 1, FOLDS, h["loss"]["ppl0"], h["loss"]["ppl"], time.time() - t0,
             np.array2string(np.array(h["alpha"]), precision=4)), flush=True)
    os.remove(TMP)

A = np.array(alphas)
mean = A.mean(axis=0)
print("mean alpha", np.array2string(mean, precision=4), flush=True)
print("per-fold ppl0 %.2f ppl %.2f" % (np.mean([l["ppl0"] for l in losses]),
                                      np.mean([l["ppl"] for l in losses])), flush=True)

m = Lexicon.load(TARGET, cache=16)
h = m.h
h["alpha"] = [float(x) for x in mean]
h["loss"] = dict(split="cross_fitted", folds=FOLDS,
                 dev_tokens=int(sum(l["dev_tokens"] for l in losses)),
                 nll0=round(float(np.mean([l["nll0"] for l in losses])), 5),
                 nll=round(float(np.mean([l["nll"] for l in losses])), 5),
                 ppl0=round(float(np.mean([l["ppl0"] for l in losses])), 2),
                 ppl=round(float(np.mean([l["ppl"] for l in losses])), 2),
                 iters=80)
blob = json.dumps(h).encode("utf-8")
assert len(blob) < PAGE
with open(TARGET, "r+b") as f:
    f.seek(0)
    f.write(blob + b"\0" * (PAGE - len(blob)))
out = dict(folds=FOLDS, alpha=[float(x) for x in mean], alphas=alphas, losses=losses,
           mean_ppl0=float(np.mean([l["ppl0"] for l in losses])),
           mean_ppl=float(np.mean([l["ppl"] for l in losses])),
           target=TARGET, seconds=round(time.time() - t0, 1))
json.dump(out, open("eval/loss_cv.json", "w"), indent=1)
print("wrote alpha into %s in %.0fs" % (TARGET, time.time() - t0), flush=True)
