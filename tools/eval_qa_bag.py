"""Measure the shipped read-out (lexicon/query.py) on data/wiki.lex.

Question sets:
  capitals    the 37 capitals of eval/qa_results.json, in the usual phrasing
  templates   the same 37 in eight phrasings
  shuffles    four fixed permutations of each of the 37 questions
  relations   three relations other than 'capital of' (eval/qa_relations.json) that
              were never used while the read-out's rules were chosen
  controls    the five questions of eval/qa_results.json that must not be answered

Every question runs with a fresh sentence cache, so the page reads it reports are the
pages the read-out actually asked for (the model's own page cache is shared, as it is
in the package).

    python3 tools/eval_qa_bag.py [data/wiki.lex]
"""
import sys, os, json, random, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lexicon.model import Lexicon
from lexicon import query

MODEL = sys.argv[1] if len(sys.argv) > 1 else "data/wiki.lex"
m = Lexicon.load(MODEL, cache=256)
qa = json.load(open("eval/qa_results.json"))
CAP = [(q["question"], q["expected"]) for q in qa["questions"]]
CTRL = [c["question"] for c in qa["controls"]]
REL = json.load(open("eval/qa_relations.json"))
TEMPLATES = [
    ("what", "What is the capital of {C}?"),
    ("which city", "Which city is the capital of {C}?"),
    ("name", "Name the capital of {C}."),
    ("is-apos", "{C}'s capital is what?"),
    ("what-pos", "What is {C}'s capital?"),
    ("which-pos", "Which city is {C}'s capital?"),
    ("capital-of", "What is the capital city of {C}?"),
    ("bare", "The capital of {C} is?"),
]


def one(q):
    t0 = time.time()
    r = m.ask(q)
    return r, round(time.time() - t0, 4)


def text(r):
    if r["word"] is None:
        return None
    return m.word(r["word"])


def score(pairs):
    rows = []
    n = dict(exact=0, abstain=0, wrong=0, unknown=0)
    reads, secs = [], []
    for q, exp in pairs:
        r, s = one(q)
        ans = text(r)
        if r.get("unk"):
            n["unknown"] += 1
        if ans is None:
            n["abstain"] += 1
        elif ans == exp:
            n["exact"] += 1
        else:
            n["wrong"] += 1
        reads.append(r["reads"]); secs.append(s)
        rows.append(dict(question=q, expected=exp, answer=ans, share=round(r["share"], 3),
                         hits=r["hits"], hole=r["hole"], cand=r["cand"], min_ins=r["min_ins"],
                         page_reads=r["reads"], seconds=s, unknown=bool(r.get("unk"))))
    n["n"] = len(pairs)
    n["mean_reads"] = round(sum(reads) / max(len(reads), 1), 1)
    n["max_reads"] = max(reads)
    n["mean_seconds"] = round(sum(secs) / max(len(secs), 1), 4)
    return n, rows


out = dict(readout="lexicon/query.py: the question is a bag; the frame is the bag minus a hole; "
                   "the most specific frame that matches is read; the answer is the content word on "
                   "the far side of the sentence's copula, or outside the span",
           model=MODEL, tau=query.TAU, gapmax=query.GAPMAX, df_max=query.DF_MAX,
           pair_cut="func_cut", tie="abstain on a tie")
out["capitals37"], out["capitals_detail"] = score(CAP)
print("capitals37", {k: out["capitals37"][k] for k in ("exact", "abstain", "wrong", "unknown", "mean_reads")}, flush=True)

tmpl_out = {}
for name, tmpl in TEMPLATES:
    pairs = []
    for q, exp in CAP:
        c = q.replace("What is the capital of ", "").rstrip("?").strip()
        pairs.append((tmpl.format(C=c), exp))
    n, rows = score(pairs)
    tmpl_out[name] = dict(n, template=tmpl,
                          wrong_examples=[(r["question"], r["answer"], r["expected"])
                                          for r in rows if r["answer"] not in (None, r["expected"])][:6])
    print("%-11s exact %2d abstain %2d wrong %2d" % (name, n["exact"], n["abstain"], n["wrong"]), flush=True)
out["templates"] = tmpl_out

rnd = random.Random(7)
diff = tot = 0
examples = []
for q, exp in CAP:
    base = text(one(q)[0])
    toks = q.rstrip("?").split()
    for _ in range(4):
        sh = toks[:]
        rnd.shuffle(sh)
        ans = text(one(" ".join(sh))[0])
        tot += 1
        if ans != base:
            diff += 1
            examples.append((q, " ".join(sh), base, ans))
print("shuffles: %d of %d differ" % (diff, tot), flush=True)
out["shuffles"] = dict(n=len(CAP), perms=4, total=tot, differing=diff, examples=examples[:6])

rel_out = {}
for rel, tmpl in (("currency", "What is the currency of {C}?"),
                  ("language", "What is the official language of {C}?"),
                  ("largest_city", "What is the largest city of {C}?")):
    pairs = [(tmpl.format(C=c), g) for c, g in REL[rel].items() if g]
    n, rows = score(pairs)
    rel_out[rel] = dict(n, template=tmpl, detail=rows)
    print("%-12s exact %2d abstain %2d wrong %2d unknown %2d of %d" %
          (rel, n["exact"], n["abstain"], n["wrong"], n["unknown"], n["n"]), flush=True)
out["relations"] = rel_out

ctl = []
for q in CTRL:
    r, _ = one(q)
    ctl.append(dict(question=q, answer=text(r), share=round(r["share"], 3), hits=r["hits"],
                    hole=r["hole"], page_reads=r["reads"]))
out["controls"] = ctl
print("controls", [(c["question"][:26], c["answer"]) for c in ctl], flush=True)
json.dump(out, open("eval/qa_bag.json", "w"), indent=1)
print("wrote eval/qa_bag.json")
