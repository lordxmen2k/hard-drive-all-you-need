"""Capital questions in eight phrasings: how far does the read-out generalise?

The 37 capitals of eval/qa_results.json, asked in the phrasing the corpus uses
(What is the capital of X?) and in seven phrasings the corpus does not use.
Reports exact answers and abstentions per phrasing; an answer is exact when the
single word read out equals the capital, and an abstention is 'I don't know'.

    python3 tools/eval_qa_paraphrase.py data/wiki.lex
"""
import sys, json
sys.path.insert(0, ".")
from lexicon.model import Lexicon

MODEL = sys.argv[1] if len(sys.argv) > 1 else "data/wiki.lex"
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

qa = json.load(open("eval/qa_results.json"))
pairs = []
for q in qa["questions"]:
    c = q["question"].replace("What is the capital of ", "").rstrip("?").strip()
    pairs.append((c, q["expected"]))

m = Lexicon.load(MODEL, cache=256)
out = {}
for name, tmpl in TEMPLATES:
    exact = abst = wrong = 0
    examples = []
    for c, exp in pairs:
        q = tmpl.format(C=c)
        r = m.ask(q)
        ans = None if r["word"] is None else m.word(r["word"])
        if ans is None:
            abst += 1
        elif ans == exp:
            exact += 1
        else:
            wrong += 1
            if len(examples) < 3:
                examples.append((q, ans, exp))
    out[name] = dict(exact=exact, abstained=abst, wrong=wrong, n=len(pairs), template=tmpl,
                     wrong_examples=examples)
    print("%-12s exact %2d  abstain %2d  wrong %2d   of %d   %s" % (name, exact, abst, wrong, len(pairs), tmpl), flush=True)
    for e in examples:
        print("      wrong:", e, flush=True)
json.dump(out, open("eval/qa_paraphrase_results.json", "w"), indent=1)
