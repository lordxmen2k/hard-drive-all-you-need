"""The read-out with a phrase hole: the interrogative phrase, not one token, is the hole.

Prototype of the relaxed read-out: every single-token hole is tried in order, and
then a two-token hole at the start of the question (which city / what is ...).
Everything else - posting intersection, _match, _slot, the tally and tau - is the
package's own code.

    python3 prototype/ask_span.py data/wiki.lex
"""
import sys, re, json
sys.path.insert(0, ".")
from collections import Counter
from lexicon.model import Lexicon
from lexicon.text import normalise


def ask_span(m, question, tau=0.5, gapmax=5, df_max=60000):
    m.pager.reset_stats()
    toks = re.findall(r"[a-z]+(?:['\-][a-z]+)*|[0-9]+", normalise(question))
    qt = [m.word_id(t) for t in toks]
    out = dict(word=None, share=0.0, hits=0, hole=None, reads=0, evidence=[], candidates=[])
    if not qt:
        out["reads"] = m.pager.reads
        return out
    spans = [(i, i + 1) for i in range(len(qt))]
    if len(qt) > 2:
        spans.append((0, 2))
    for (a, b) in spans:
        frame = qt[:a] + qt[b:]
        if not frame:
            continue
        uniq = list(dict.fromkeys(frame))
        dfs = {w: m.postings_len(w) for w in uniq}
        if min(dfs.values()) == 0:
            continue
        cand = None
        for w in sorted(uniq, key=lambda x: dfs[x]):
            if cand is not None and dfs[w] > df_max:
                break
            pl = m.postings(w)
            cand = set(int(x) for x in pl) if cand is None else (cand & set(int(x) for x in pl))
            if not cand:
                break
        if not cand:
            continue
        fset = set(frame)
        hits = []
        for sid in sorted(cand):
            words = m.sentence(sid)
            pos = m._match(words, frame, gapmax)
            if pos is None:
                continue
            w = None
            if a == 0:
                w = m._slot(words, pos[0], fset)
            elif b == len(qt):
                p = pos[-1] + 1
                while p < len(words) and words[p] > m.V:
                    p += 1
                if p < len(words):
                    v = int(words[p])
                    if m.func_cut < v <= m.V and v not in fset:
                        w = v
            hits.append((sid, w))
            if len(hits) >= 400:
                break
        if not hits:
            continue
        # the first hole that matches sentences decides, as in the package's ask();
        # continuing past an empty tally was measured and rejected (the ablation log
        # eval/qa_paraphrase_span_skiptally.log: 'name' 17 abstentions -> 18 wrong)
        tally = Counter(w for _, w in hits if w)
        out.update(hole=a, hits=len(hits), evidence=hits[:8], candidates=tally.most_common(5))
        if tally:
            top, cnt = tally.most_common(1)[0]
            share = cnt / max(sum(tally.values()), 1)
            out.update(word=top, share=share)
            if share < tau:
                out.update(word=None)
        break
    out["reads"] = m.pager.reads
    return out


MODEL = sys.argv[1] if len(sys.argv) > 1 else "data/wiki.lex"
m = Lexicon.load(MODEL, cache=256)
qa = json.load(open("eval/qa_results.json"))
pairs = [(q["question"], q["expected"]) for q in qa["questions"]]
ctrl = [c["question"] for c in qa["controls"]]

n_exact = 0
for q, exp in pairs:
    r = ask_span(m, q)
    ans = None if r["word"] is None else m.word(r["word"])
    ok = ans == exp
    n_exact += ok
    if not ok:
        print("37 MISS", q, "exp", exp, "got", ans, "share", round(r["share"], 2))
print("37: exact %d/%d" % (n_exact, len(pairs)))
for q in ctrl:
    r = ask_span(m, q)
    ans = None if r["word"] is None else m.word(r["word"])
    print("control %-40s -> %-12s share %.2f hits %d" % (q, ans, r["share"], r["hits"]))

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
if "--paraphrase" in sys.argv:
    res = {}
    for name, tmpl in TEMPLATES:
        ex = ab = wr = 0
        for q, exp in pairs:
            c = q.replace("What is the capital of ", "").rstrip("?").strip()
            r = ask_span(m, tmpl.format(C=c))
            ans = None if r["word"] is None else m.word(r["word"])
            if ans is None:
                ab += 1
            elif ans == exp:
                ex += 1
            else:
                wr += 1
        res[name] = dict(exact=ex, abstained=ab, wrong=wr, n=len(pairs), template=tmpl)
        print("%-12s exact %2d  abstain %2d  wrong %2d   %s" % (name, ex, ab, wr, tmpl), flush=True)
    json.dump(res, open("eval/qa_paraphrase_span_results.json", "w"), indent=1)
