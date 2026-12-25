import json, sys, time
sys.path.insert(0, ".")
from lexicon.model import Lexicon
from lexicon import query
m = Lexicon.load("data/wiki.lex", cache=256)
qa = json.load(open("eval/qa_results.json"))
CAP = [(q["question"], q["expected"]) for q in qa["questions"]]
def txt(w):
    return None if w is None else m.word(w)
def score(tau=query.TAU, gapmax=query.GAPMAX, df_max=query.DF_MAX, func_cut=None):
    old = m.func_cut
    if func_cut is not None:
        m.func_cut = func_cut
    ex = ab = wr = 0
    for q, exp in CAP:
        r = query.ask(m, q, tau=tau, gapmax=gapmax, df_max=df_max)
        a = txt(r["word"] if not r.get("unk") else None)
        if a is None: ab += 1
        elif a == exp: ex += 1
        else: wr += 1
    m.func_cut = old
    return dict(exact=ex, abstain=ab, wrong=wr)
out = dict(tau={}, gapmax={}, df_max={}, func_cut={})
for t in (0.3, 0.5, 0.7, 0.9):
    out["tau"][str(t)] = score(tau=t)
for g in (0, 1, 2, 3, 5):
    out["gapmax"][str(g)] = score(gapmax=g)
for d in (1000, 5000, 20000, 60000):
    out["df_max"][str(d)] = score(df_max=d)
for c in (0, 50, 100, 200, 300):
    out["func_cut"][str(c)] = score(func_cut=c)
print(json.dumps(out, indent=1))
json.dump(out, open("eval/qa_bag_ablation.json", "w"), indent=1)
