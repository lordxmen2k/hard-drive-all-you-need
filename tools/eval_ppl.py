"""Perplexity from the model file through the paged ladder (the path the package ships).

This is the memory-light evaluator: it reads the file page by page, so a model that
is larger than memory can still be scored, and it reports the page reads per word of
the same pass.

    python3 tools/eval_ppl.py data/wt2.lex data/wt2_valid.txt
    python3 tools/eval_ppl.py big.lex valid.txt --stride 4 --out eval/ppl_big.npz

Writes nothing unless --out is given, in which case a compressed .npz holds the
per-position probability of the realised word and the realised token ids, which
tools/eval_cache.py can sweep without touching the model again.
"""
import sys, os, json, time
sys.path.insert(0, ".")
import numpy as np
from lexicon.model import Lexicon


def load_ids(m, path):
    V = m.V
    stoi = {m.word(i): i for i in range(1, V + 1)}
    toks = open(path).read().split()
    return np.array([stoi.get(w, 0) for w in toks], dtype=np.int32)


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return 1
    model = args[0]
    text = args[1] if len(args) > 1 and not args[1].startswith("--") else "data/wt2_valid.txt"
    limit = stride = None
    out = None
    cache = 8192
    i = 2
    while i < len(args):
        a = args[i]
        if a == "--limit":
            limit = int(args[i + 1]); i += 2
        elif a == "--stride":
            stride = int(args[i + 1]); i += 2
        elif a == "--out":
            out = args[i + 1]; i += 2
        elif a == "--cache":
            cache = int(args[i + 1]); i += 2
        else:
            i += 1
    t0 = time.time()
    m = Lexicon.load(model, cache=cache)
    h = m.h
    va = load_ids(m, text)
    K = h["K"]
    alpha = h.get("alpha")
    hi = len(va) - 1
    positions = list(range(K + 1, hi))
    if stride and stride > 1:
        positions = positions[::stride]
    if limit:
        positions = positions[:limit]
    p = np.empty(len(positions), dtype=np.float32)
    tgt = np.empty(len(positions), dtype=np.int32)
    reads = 0
    t1 = time.time()
    for j, t in enumerate(positions):
        ctx = [int(x) for x in va[t - K:t]]
        r = m.ladder(ctx)
        p[j] = r["p"][va[t]]
        tgt[j] = va[t]
        reads += int(r["reads"])
    nll = -np.log(np.clip(p.astype(np.float64), 1e-300, None))
    unk = tgt == 0
    res = dict(model=model, text=text, tokens=int(len(positions)),
               ppl=round(float(np.exp(nll.mean())), 2),
               nll=round(float(nll.mean()), 5),
               unk_rate=round(float(unk.mean()), 5),
               ppl_known=round(float(np.exp(nll[~unk].mean())), 2) if (~unk).any() else None,
               ppl_unk=round(float(np.exp(nll[unk].mean())), 2) if unk.any() else None,
               reads_per_word=round(reads / max(len(positions), 1), 2),
               seconds=round(time.time() - t1, 1),
               file_mb=round(os.path.getsize(model) / 1e6, 1),
               train_tokens=int(h["n_tokens"]), V=int(m.V), K=int(K),
               alpha=[round(float(x), 4) for x in alpha] if alpha is not None else None,
               corpus=str(h.get("corpus")))
    print(json.dumps(res, indent=1), flush=True)
    if out:
        np.savez_compressed(out, p=p, tgt=tgt, positions=np.array(positions, dtype=np.int32))
        print("wrote", out, flush=True)
    print("total %.0fs" % (time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
