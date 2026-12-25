"""Does a two-word slot buy coverage, or only the wrong two words?"""
import sys, json
sys.path.insert(0, ".")
from lexicon.model import Lexicon
from lexicon import query

m = Lexicon.load("data/wiki.lex", cache=256)
qa = json.load(open("eval/qa_results.json"))
CAP = [(q["question"], q["expected"]) for q in qa["questions"]]
CTRL = [c["question"] for c in qa["controls"]]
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
for ph in (1, 2):
    def judge(q, gold):
        r = m.ask(q, ph=ph)
        t = query.answer_text(m, r)
        if r.get("unk"):
            return "unknown", t, r
        if t is None:
            return "abstain", t, r
        if t == gold:
            return "exact", t, r
        if gold in t.split():
            return "contains", t, r
        return "wrong", t, r
    tot = {}
    for name, tmpl in TEMPLATES:
        c_ = {}
        for q, exp in CAP:
            c = q.replace("What is the capital of ", "").rstrip("?").strip()
            k, t, r = judge(tmpl.format(C=c), exp)
            c_[k] = c_.get(k, 0) + 1
        tot[name] = c_
    rel = {}
    for name, tmpl in RELQ:
        c_ = {}
        for c, g in REL[name].items():
            if not g: continue
            k, t, r = judge(tmpl.format(C=c), g)
            c_[k] = c_.get(k, 0) + 1
        rel[name] = c_
    ctl = [(q, query.answer_text(m, m.ask(q, ph=ph))) for q in CTRL]
    print(json.dumps(dict(ph=ph, templates=tot, relations=rel, controls=ctl)), flush=True)
    out.append(dict(ph=ph, templates=tot, relations=rel, controls=ctl))
json.dump(out, open("eval/_ph.json", "w"), indent=1)
