"""Evaluate the frame read-out on the capital questions (trained on the plain corpus, no question lines)."""
import sys, os, json, time
sys.path.insert(0, ".")
import numpy as np
from lexicon.model import Lexicon
from lexicon.ask import ask_once
import lexicon.model as LM

MODEL = sys.argv[1] if len(sys.argv) > 1 else "data/wiki.lex"
m = Lexicon.load(MODEL, cache=256)
pairs = json.load(open("eval/qa_capital.json"))
res = dict(questions=[])

t0 = time.time()
ok = abs_ = 0
for e, a in pairs:
    r = ask_once(m, "What is the capital of %s?" % e.capitalize())
    good = r["answer"] == a
    ok += good
    abs_ += r["answer"] is None
    r["expected"] = a
    r["correct"] = bool(good)
    res["questions"].append(r)
print("exact %d/%d, abstained %d, mean reads %.1f, mean %.3fs" % (
    ok, len(pairs), abs_, np.mean([q["page_reads"] for q in res["questions"]]),
    np.mean([q["seconds"] for q in res["questions"]])))
res["exact"] = ok
res["n"] = len(pairs)
res["abstained"] = abs_
res["mean_reads"] = float(np.mean([q["page_reads"] for q in res["questions"]]))
res["mean_seconds"] = float(np.mean([q["seconds"] for q in res["questions"]]))
res["max_reads"] = int(np.max([q["page_reads"] for q in res["questions"]]))
res["mean_confidence"] = float(np.mean([q["confidence"] for q in res["questions"]]))

# controls: questions with no statement in the corpus must abstain
controls = ["What is the capital of Atlantis?", "What is the capital of Zorgland?",
            "What is the colour of France?", "What is the capital of the Moon?",
            "Who is the king of Norway?"]
res["controls"] = []
for q in controls:
    r = ask_once(m, q)
    res["controls"].append(r)
    print("control %-40s -> %s (conf %.2f, hits %d)" % (q, r["answer"], r["confidence"], r["hits"]))

# ablations
abl = {}
for tau in [0.3, 0.5, 0.7, 0.9]:
    n = 0
    for e, a in pairs:
        r = ask_once(m, "What is the capital of %s?" % e.capitalize(), tau=tau)
        n += r["answer"] == a
    abl["tau=%s" % tau] = n
for g in [0, 1, 2, 3, 5]:
    n = 0
    for e, a in pairs:
        r = ask_once(m, "What is the capital of %s?" % e.capitalize(), gapmax=g)
        n += r["answer"] == a
    abl["gapmax=%s" % g] = n
for dm in [200, 1000, 5000, 20000, 60000]:
    n = 0
    for e, a in pairs:
        r = ask_once(m, "What is the capital of %s?" % e.capitalize(), df_max=dm)
        n += r["answer"] == a
    abl["df_max=%s" % dm] = n
for cut in [0, 30, 100, 300]:
    LM.FUNC_CUT = cut
    n = 0
    for e, a in pairs:
        r = ask_once(m, "What is the capital of %s?" % e.capitalize())
        n += r["answer"] == a
    abl["func_cut=%s" % cut] = n
LM.FUNC_CUT = 100
res["ablations"] = abl
print(json.dumps(abl, indent=1))
outname = ("eval/qa_results.json" if MODEL == "data/wiki.lex"
           else "eval/%s_qa_results.json" % os.path.splitext(os.path.basename(MODEL))[0])
json.dump(res, open(outname, "w"), indent=1)
print("total %.1fs" % (time.time() - t0))
