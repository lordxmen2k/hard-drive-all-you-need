"""The read-out: a question is a bag of words, not a frame in a fixed order.

The file stores sentences.  The read-out takes the question's words as a *bag*, drops
one unknown word (the hole: the empty hole, one word, or a pair of function words) to
form a frame, and looks for the tightest span of one sentence whose bag holds the
frame.  Punctuation breaks a span.  The sentence may hold up to gapmax other words
inside that span, and no content frame word may appear there more often than the frame
holds it.  The answer is the content word next to the span: if the span holds a copula
(or one sits just outside it) and every other frame word lies on one side of the
copula, the answer is read on the far side; otherwise it is read outward from the span.

Nothing in the rule names a relation, a country, a question word or a question shape.
The only word list is the five copulas.  The bag is a Counter of token ids, holes are
ordered by the bag alone, and candidate sentences are visited in sentence-id order, so
permuting the question's words cannot change the answer.

The hole whose frame is satisfied by the fewest sentences is read first: the most
specific frame the corpus can confirm.  A hole that is satisfied by nothing is not a
frame the corpus supports, and the read-out abstains.
"""
from collections import Counter
import re
from .text import normalise

COPULA_WORDS = ("is", "are", "was", "were", "be")
WORD_RE = re.compile(r"[a-z]+(?:['\-][a-z]+)*|[0-9]+")

TAU = 0.5           # the leading answer must hold at least this share of the tally
GAPMAX = 3          # other words allowed inside a frame's span
DF_MAX = 60000      # posting lists longer than this are not intersected (the window still checks them)
MAX_READ = 400      # sentences read per hole at most
SOFT = False        # the frame's function words may differ from the sentence's (measured: worse)
SOFT_PREP = False   # a preposition in the question may differ from the sentence's
PH = 1              # content words the answer slot may hold (2 = a two-word name)

# The closed class of prepositions, the only word list the read-out carries besides the
# copulas: a question says "the largest city of Canada" where the corpus says "in Canada".
PREPOSITIONS = ("of", "in", "at", "on", "from", "for", "by", "to", "with", "about", "into",
                "near", "under", "over", "between", "through", "without", "within", "against",
                "among", "during", "after", "before", "across", "along", "around", "behind",
                "beyond", "despite", "except", "inside", "outside", "since", "toward",
                "towards", "until", "upon", "via")


def bag_of(model, question):
    """The question as a bag: its token strings and their model ids.

    A possessive x's is read as x: the clitic is not part of the relation.
    """
    toks = WORD_RE.findall(normalise(question))
    toks = [t[:-2] if t.endswith("'s") and len(t) > 3 else t for t in toks]
    return toks, [model.word_id(t) for t in toks]


def holes_for(ids, df, pair_cut):
    """Hole candidates in an order that depends on the bag and nothing else.

    The empty hole, then every single word, then every pair of words in the model's
    function band (pair_cut).  Within a size the order is by decreasing document
    frequency of the removed word.
    """
    uniq = sorted(set(ids), key=lambda v: (-df.get(v, 0), v))
    holes = [()]
    holes += [(v,) for v in uniq]
    for i in range(len(uniq)):
        for j in range(i + 1, len(uniq)):
            if max(uniq[i], uniq[j]) <= pair_cut:
                holes.append((uniq[i], uniq[j]))
    return holes


def _window(words, need, V):
    """Tightest span of word tokens holding every id in need; None if there is none.

    Punctuation (any id above V) breaks a span, so a window never runs across a full
    stop, a comma or a bracket.
    """
    have = {}
    lo = 0
    best = None
    for hi in range(len(words)):
        v = int(words[hi])
        if v > V:
            have = {}
            lo = hi + 1
            continue
        if v in need:
            have[v] = have.get(v, 0) + 1
            while len(have) == len(need):
                if best is None or hi - lo < best[1] - best[0]:
                    best = (lo, hi)
                w = int(words[lo])
                if w in have:
                    have[w] -= 1
                    if have[w] == 0:
                        del have[w]
                lo += 1
    return best


def _consume(words, a, b, fcount, gapmax, func_cut):
    """Walk the span: take one occurrence of each frame word, count the rest.

    Returns the positions of the taken frame words and the number of other words, or
    None when the span holds more than gapmax other words, holds a content frame word
    more often than the frame does, or is missing a frame word.
    """
    need = Counter(fcount)
    taken = []
    extra = Counter()
    ins = 0
    for i in range(a, b + 1):
        v = int(words[i])
        if need[v] > 0:
            need[v] -= 1
            taken.append(i)
        else:
            if v in fcount:
                extra[v] += 1
            ins += 1
    if any(c > 0 for c in need.values()) or ins > gapmax:
        return None
    if any(v > func_cut for v in extra):
        return None
    return taken, ins


def _read_left(model, words, p, fset, ph=1, skip_frame=True):
    """Content words walking left from p, in reading order.

    Brackets and commas are walked through; the frame's own words and function words are
    passed over.  With ph > 1 the answer grows into the adjacent run of content words
    (a two-word name such as "Haakon VIII" or "Swedish krona").
    """
    V = model.V
    out = []
    depth = 0
    while p >= 0:
        v = int(words[p])
        if v > V:
            if v == model.punct[")"]:
                depth += 1
                p -= 1
                continue
            if v == model.punct["("] and depth > 0:
                depth -= 1
                p -= 1
                continue
            if depth > 0:
                p -= 1
                continue
            if v == model.punct[","]:
                p -= 1
                continue
            break
        if depth > 0:
            p -= 1
            continue
        if v == 0:                       # the file knows a word is there, not which
            out.append(0)
            break
        if v in fset or v <= model.func_cut:
            if out:
                break
            p -= 1
            continue
        out.append(v)
        if len(out) >= ph:
            break
        p -= 1
    return tuple(reversed(out)) if out else None


def _read_right(model, words, p, fset, ph=1, skip_frame=True):
    """Content words walking right from p."""
    V = model.V
    depth = 0
    n = len(words)
    out = []
    while p < n:
        v = int(words[p])
        if v > V:
            if v == model.punct["("]:
                depth += 1
                p += 1
                continue
            if depth > 0:
                if v == model.punct[")"]:
                    depth -= 1
                p += 1
                continue
            if v == model.punct[","]:
                p += 1
                continue
            break
        if depth > 0:
            p += 1
            continue
        if v == 0:
            out.append(0)
            break
        if v in fset or v <= model.func_cut:
            if out:
                break
            p += 1
            continue
        out.append(v)
        if len(out) >= ph:
            break
        p += 1
    return tuple(out) if out else None


def _slot(model, words, a, b, taken, fset, copula, ph=1):
    """The answer next to a matched span, or None.

    If the span holds a copula, or one sits just outside it, and every other frame word
    lies on one side of that copula, the answer is read on the far side.  Otherwise it
    is read from the outside of the span, left first.
    """
    c = None
    for i in taken:
        if int(words[i]) in copula:
            c = i
            break
    if c is None:
        for i in (a - 1, b + 1):
            if 0 <= i < len(words) and int(words[i]) in copula:
                c = i
                break
    if c is not None:
        others = [i for i in taken if i != c]
        if all(i < c for i in others):
            return _read_right(model, words, c + 1, fset, ph)
        if all(i > c for i in others):
            return _read_left(model, words, c - 1, fset, ph)
        return None
    w = _read_left(model, words, a - 1, fset, ph)
    if w is not None:
        return w
    return _read_right(model, words, b + 1, fset, ph)


def required_of(model, fcount, soft, soft_prep=False):
    """The frame words a sentence must hold.

    With soft, every function word (a word in the model's own function band) is optional.
    With soft_prep, only the frame's prepositions are optional, so "the largest city of
    Canada" may meet "the largest city in Canada" while the copula and the articles are
    still required.  A word outside the vocabulary is never optional.
    """
    if soft:
        req = Counter({v: c for v, c in fcount.items() if v > model.func_cut or v == 0})
        return req if req else Counter(fcount)
    if soft_prep:
        prep = model.__dict__.setdefault(
            "_prep_ids", set(model.word_id(w) for w in PREPOSITIONS if model.word_id(w)))
        req = Counter({v: c for v, c in fcount.items() if v not in prep or v == 0})
        if req:
            return req
    return Counter(fcount)


def slot_of(model, words, fcount, copula, gapmax=GAPMAX, soft=SOFT, ph=1, soft_prep=SOFT_PREP):
    """The answer one sentence gives for a frame bag, with the number of gaps."""
    req = required_of(model, fcount, soft, soft_prep)
    res = _window(words, set(req), model.V)
    if res is None:
        return None, 0
    a, b = res
    got = _consume(words, a, b, req, gapmax, model.func_cut)
    if got is None:
        return None, 0
    taken, ins = got
    return _slot(model, words, a, b, taken, set(fcount), copula, ph), ins


def answer_text(model, r):
    """The answer as text: one word, or the two-word name when the slot holds two."""
    if not r.get("phrase"):
        return None
    return " ".join(model.word(i) for i in r["phrase"])


def ask(model, question, tau=TAU, gapmax=GAPMAX, df_max=DF_MAX, max_read=MAX_READ,
        soft=SOFT, ph=PH, soft_prep=SOFT_PREP):
    """Read out the answer word for a question; None when the read-out abstains."""
    copula = model.__dict__.setdefault("_copula_ids",
                                       set(model.word_id(w) for w in COPULA_WORDS))
    model.pager.reset_stats()
    toks, ids = bag_of(model, question)
    out = dict(word=None, phrase=None, share=0.0, hits=0, hole=None, reads=0, cand=0,
               min_ins=None, evidence=[], candidates=[])
    if not ids:
        out["reads"] = model.pager.reads
        return out
    df = {v: model.postings_len(v) for v in set(ids)}
    counts = Counter(ids)
    post = {}
    plans = []
    for order, hole in enumerate(holes_for(ids, df, model.func_cut)):
        need = Counter(counts)
        for h in hole:
            need[h] -= 1
            if need[h] == 0:
                del need[h]
        if not need:
            continue
        uniq = list(required_of(model, need, soft, soft_prep))
        dfs = {v: df.get(v, model.postings_len(v)) for v in uniq}
        if min(dfs.values()) == 0:
            continue
        cand = None
        for v in sorted(uniq, key=lambda x: dfs[x]):
            if cand is not None and dfs[v] > df_max:
                break
            if v not in post:
                post[v] = set(int(x) for x in model.postings(v))
            cand = set(post[v]) if cand is None else (cand & post[v])
            if not cand:
                break
        if not cand:
            continue
        plans.append((len(cand), len(hole), order, hole, need, cand))
    plans.sort(key=lambda p: (p[0], p[1], p[2]))
    for ncand, hsize, order, hole, need, cand in plans:
        hits = []
        for sid in sorted(cand):
            words = model.sentence(sid)
            ph_, ins = slot_of(model, words, need, copula, gapmax, soft, ph, soft_prep)
            if ph_ is None:
                continue
            hits.append((sid, ph_, ins))
            if len(hits) >= max_read:
                break
        if not hits:
            continue
        ins0 = min(i for _, _, i in hits)
        kept = [h for h in hits if h[2] <= ins0 + 1]
        tally = Counter(ph for _, ph, _ in kept)
        top, cnt = tally.most_common(1)[0]
        share = cnt / max(sum(tally.values()), 1)
        out.update(cand=ncand, hole=list(hole), hits=len(kept), min_ins=ins0,
                   evidence=[(s, p) for s, p, _ in kept[:8]],
                   candidates=tally.most_common(5), share=share, phrase=top,
                   word=top[0] if len(top) == 1 else None)
        t = tally.most_common(2)
        if share < tau or (len(t) > 1 and t[1][1] >= t[0][1]):
            out.update(word=None, phrase=None)
        elif 0 in top or any(model.word(i) == "<unk>" for i in top):
            out.update(word=None, phrase=None, unk=True)
        break
    out["reads"] = model.pager.reads
    return out
