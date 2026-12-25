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


def _read_left(model, words, p, fset):
    """The content word walking left from p; brackets and commas are walked through."""
    V = model.V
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
            return None
        if depth > 0:
            p -= 1
            continue
        if v == 0:                       # the file knows a word is there, not which
            return 0
        if v in fset or v <= model.func_cut:
            p -= 1
            continue
        return v
    return None


def _read_right(model, words, p, fset):
    """The content word walking right from p."""
    V = model.V
    depth = 0
    n = len(words)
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
            return None
        if depth > 0:
            p += 1
            continue
        if v == 0:
            return 0
        if v in fset or v <= model.func_cut:
            p += 1
            continue
        return v
    return None


def _slot(model, words, a, b, taken, fset, copula):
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
            return _read_right(model, words, c + 1, fset)
        if all(i > c for i in others):
            return _read_left(model, words, c - 1, fset)
        return None
    w = _read_left(model, words, a - 1, fset)
    if w is not None:
        return w
    return _read_right(model, words, b + 1, fset)


def slot_of(model, words, fcount, copula, gapmax=GAPMAX):
    """The answer one sentence gives for a frame bag, with the number of gaps."""
    res = _window(words, set(fcount), model.V)
    if res is None:
        return None, 0
    a, b = res
    got = _consume(words, a, b, fcount, gapmax, model.func_cut)
    if got is None:
        return None, 0
    taken, ins = got
    return _slot(model, words, a, b, taken, set(fcount), copula), ins


def ask(model, question, tau=TAU, gapmax=GAPMAX, df_max=DF_MAX, max_read=MAX_READ):
    """Read out the answer word for a question; None when the read-out abstains."""
    copula = model.__dict__.setdefault("_copula_ids",
                                       set(model.word_id(w) for w in COPULA_WORDS))
    model.pager.reset_stats()
    toks, ids = bag_of(model, question)
    out = dict(word=None, share=0.0, hits=0, hole=None, reads=0, cand=0,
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
        uniq = list(need)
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
            ph, ins = slot_of(model, words, need, copula, gapmax)
            if ph is None:
                continue
            hits.append((sid, ph, ins))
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
                   candidates=tally.most_common(5), share=share, word=top)
        t = tally.most_common(2)
        if share < tau or (len(t) > 1 and t[1][1] >= t[0][1]):
            out["word"] = None
        elif top == 0 or (top is not None and model.word(top) == "<unk>"):
            out.update(word=None, unk=True)
        break
    out["reads"] = model.pager.reads
    return out
