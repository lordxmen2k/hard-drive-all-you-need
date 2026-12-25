"""Does letting the frame's function words differ buy coverage, or only errors?"""
import sys, json
sys.path.insert(0, ".")
from lexicon.model import Lexicon
from lexicon import query

m = Lexicon.load("data/wiki.lex", cache=256)
qa = json.load(open("eval/qa_results.json"))
CAP = [(q["question"], q["expected"]) for q in qa["questions"]]
REL = json.load(open("eval/qa_relations.json"))
TEMPLATES = [
    ("what", "What is the capital of {C}?"), ("which city", "Which city is the capital of {C}?"),
    ("name", "Name the capital of {C}."), ("is-apos", "{C}'s capital is what?"),
    ("what-pos", "What is {C}'s capital?"), ("which-pos", "Which city is {C}'s capital?"),
    ("capital-of", "What is the capital city of {C}?"), ("bare", "The capital of {C} is?"),
]
RELQ = [("currency", "What is the currency of {C}?"),
        ("language", "What is the official language of {C}?"),
        ("largest_city", "What is the largest city of {C}?")]
out = []
for soft in (False, True):
    tot = dict(exact=0, abstain=0, wrong=0)
    rows = {}
    for name, tmpl in TEMPLATES:
        e = a_ = w = 0
        for q, exp in CAP:
            c = q.replace("What is the capital of ", "").rstrip("?").strip()
            r = m.ask(tmpl.format(C=c), soft=soft)
            ans = None if r["word"] is None else m.word(r["word"])
            if ans is None: a_ += 1
            elif ans == exp: e += 1
            else: w += 1
        rows[name] = (e, a_, w)
        tot["exact"] += e; tot["abstain"] += a_; tot["wrong"] += w
    rel = {}
    for name, tmpl in RELQ:
        e = a_ = w = u = 0
        for c, g in REL[name].items():
            if not g: continue
            r = m.ask(tmpl.format(C=c), soft=soft)
            ans = None if r["word"] is None else m.word(r["word"])
            if r.get("unk"): u += 1
            if ans is None: a_ += 1
            elif ans == g: e += 1
            else: w += 1
        rel[name] = (e, a_, w, u)
    print(json.dumps(dict(soft=soft, templates=tot, rows=rows, relations=rel)), flush=True)
    out.append(dict(soft=soft, templates=tot, rows=rows, relations=rel))
json.dump(out, open("eval/_soft.json", "w"), indent=1)
