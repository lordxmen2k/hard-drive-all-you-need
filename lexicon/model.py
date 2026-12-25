"""The Lexicon model file: one file, three association tables, one dictionary, one B-tree.

  dictionary   a compact trie on pages; a word is the address of its terminal node
  bond table   key = bond of a context, value = the cell chain of the words that follow it
  sentence table  key = sentence id, value = the token span of the sentence
  posting table   key = word id, value = the cell chain of the sentences that contain it

build() streams a corpus once and writes the file; load() opens it; ladder() decodes a
word with modified Kneser-Ney over the bond table; ask() decodes an answer with the
frame read-out over the sentence and posting tables.
"""
import json, struct, time, re
import numpy as np

from . import bond as B
from .store import (PAGE, Pager, Writer, build_btree, btree_get, walk_leaves, make_entries, tree_depth,
                    read_entries, NARROW_U2, NARROW_U4, SINGLE)
from .text import tokenize_stream, tokenize_sentence, normalise

MAGIC = "LEXX1"
PUNCT_ORDER = [".", ",", "!", "?", ";", ":", "(", ")", '"', "-"]
FUNC_CUT = 100          # the model's function words: the 100 most frequent words of its corpus


def bond_of(ids, marks):
    """Bond of the last k ids of a context (ids oldest first)."""
    k = len(ids)
    b = np.uint64(B.salt(k))
    for i in range(k):
        b ^= np.uint64(B.rotl(np.uint64(marks[ids[k - 1 - i]]), i))
    return int(b)


def _discounts(n):
    n1, n2, n3, n4 = n["n1"], n["n2"], n["n3"], n["n4"]
    ok = (n1 > 0) & (n2 > 0) & (n3 > 0) & (n4 > 0)
    Y = np.where(ok, n1 / np.maximum(n1 + 2 * n2, 1), 0.0)
    D1 = np.where(ok, 1 - 2 * Y * n2 / np.maximum(n1, 1), 0.5)
    D2 = np.where(ok, 2 - 3 * Y * n3 / np.maximum(n2, 1), 1.0)
    D3 = np.where(ok, 3 - 4 * Y * n4 / np.maximum(n3, 1), 1.5)
    return np.maximum(D1, 0.05), np.maximum(D2, 0.1), np.maximum(D3, 0.1)


def _counts(keys, words):
    """Unique (key, word) counts, sorted by (key, word)."""
    order = np.lexsort((words, keys))
    sk = keys[order].astype(np.uint64)
    sw = words[order].astype(np.int64)
    chg = np.empty(len(sk), dtype=bool)
    chg[0] = True
    chg[1:] = (sk[1:] != sk[:-1]) | (sw[1:] != sw[:-1])
    s = np.flatnonzero(chg)
    uk = sk[s]
    uw = sw[s]
    un = np.diff(np.append(s, len(sk))).astype(np.int64)
    return uk, uw, un


def _cap_table(uk, uw, un, cap):
    """Keep the top cap words of every key by count.  Returns cells and per-key statistics."""
    order = np.lexsort((-un, uk))
    k2 = uk[order]
    w2 = uw[order].astype(np.uint32, copy=False)
    c2 = un[order].astype(np.int32)
    same = np.r_[True, k2[1:] != k2[:-1]]
    starts = np.flatnonzero(same)
    lens = np.diff(np.append(starts, len(k2)))
    rank = np.arange(len(k2)) - np.repeat(starts, lens)
    keep = rank < cap
    ev = ~keep
    a = np.r_[0, np.cumsum(lens)[:-1]]
    tot = np.add.reduceat(c2, a).astype(np.int32)
    n1 = np.add.reduceat((c2 == 1).astype(np.int32), a)
    n2 = np.add.reduceat((c2 == 2).astype(np.int32), a)
    n3 = np.add.reduceat((c2 == 3).astype(np.int32), a)
    n4 = np.add.reduceat((c2 == 4).astype(np.int32), a)
    n3plus = np.add.reduceat((c2 >= 3).astype(np.int32), a)
    gstats = dict(n1=int(n1.sum()), n2=int(n2.sum()), n3=int(n3.sum()), n4=int(n4.sum()))
    ev1 = np.add.reduceat(((c2 == 1) & ev).astype(np.int32), a)
    ev2 = np.add.reduceat(((c2 == 2) & ev).astype(np.int32), a)
    ev3 = np.add.reduceat(((c2 >= 3) & ev).astype(np.int32), a)
    ev4 = np.add.reduceat(np.where(ev & (c2 >= 3), c2, 0), a).astype(np.int32)
    # cells grouped by key, ordered by word id inside the key (so the cells can be searched)
    keep_idx = np.flatnonzero(keep)
    ord2 = np.lexsort((w2[keep_idx], k2[keep_idx]))
    keep_idx = keep_idx[ord2]
    kk = k2[keep_idx]
    kchange = np.r_[True, kk[1:] != kk[:-1]]
    ks = np.flatnonzero(kchange)
    ks = np.r_[ks, len(kk)]
    ncells = np.diff(ks).astype(np.int32)
    cell_off = np.r_[0, np.cumsum(ncells, dtype=np.int64)[:-1]].astype(np.int32)
    cells_w = w2[keep_idx].astype(np.uint32)
    cells_c = c2[keep_idx].astype(np.uint32)
    return dict(keys=k2[starts], tot=tot, n1=n1, n2=n2, n3=n3, n4=n4, n3plus=n3plus,
                ev1=ev1, ev2=ev2, ev3=ev3, ev4=ev4, n_cells=ncells, gstats=gstats,
                cell_off=cell_off, cells_w=cells_w, cells_c=cells_c)


class Lexicon:
    # ---- loading -----------------------------------------------------------------
    def __init__(self, path, cache=256):
        self.path = path
        self.pager = Pager(path, "rb", cache)
        try:
            h = json.loads(self.pager.page(0).rstrip(b"\0").decode("utf-8"))
        except Exception as exc:
            raise ValueError("%s is not a Lexicon model file" % path) from exc
        if h.get("magic") != MAGIC:
            raise ValueError("%s is not a Lexicon model file (magic %r)" % (path, h.get("magic")))
        self.h = h
        self.V = h["n_words"]
        self.punct = {p: self.V + 1 + i for i, p in enumerate(h["punct_order"])}
        self.punct_id = {v: k for k, v in self.punct.items()}
        self.dtype = np.uint16 if h["token_dtype"] == "u2" else np.uint32
        self.marks = np.frombuffer(self.pager.span(h["marks_off"] * PAGE, h["n_marks"] * 8), dtype=np.uint64).copy()
        self._trie = None
        self._p0 = None
        self._word_cache = {}
        # the second bond tree: keys with one successor, the successor inline
        self.single_root = h.get("bond_single_root")
        self.single_dtype = NARROW_U2 if h.get("single_dtype") == "u2" else NARROW_U4
        # the model's function words: the 100 most frequent words of its corpus, or a quarter
        # of the vocabulary when the vocabulary is smaller than that
        self.func_cut = min(FUNC_CUT, max(1, self.V // 4))

    @classmethod
    def load(cls, path, cache=256):
        return cls(path, cache)

    # ---- dictionary ---------------------------------------------------------------
    def word(self, i):
        if i == 0:
            return "<unk>"
        if i in self._word_cache:
            return self._word_cache[i]
        o = np.frombuffer(self.pager.span(self.h["woff_off"] * PAGE + 4 * i, 8), dtype=np.uint32)
        s, e = int(o[0]), int(o[1])
        w = self.pager.span(self.h["wblob_off"] * PAGE + s, e - s).decode("utf-8")
        if len(self._word_cache) > 5000:
            self._word_cache.clear()
        self._word_cache[i] = w
        return w

    def word_id(self, w):
        """Walk the trie.  Returns 0 when the word is not a dictionary word.  Counts page reads."""
        h = self.h
        ch_off, ch, sib, term = h["trie_char_off"], h["trie_child_off"], h["trie_sib_off"], h["trie_term_off"]
        node = 0
        for c in w:
            code = ord(c)
            cur = int(np.frombuffer(self.pager.span(ch * PAGE + 4 * node, 4), dtype=np.uint32)[0])
            found = 0
            while cur:
                nc = int(np.frombuffer(self.pager.span(ch_off * PAGE + 4 * cur, 4), dtype=np.uint32)[0])
                if nc == code:
                    found = cur
                    break
                if nc > code:
                    break
                cur = int(np.frombuffer(self.pager.span(sib * PAGE + 4 * cur, 4), dtype=np.uint32)[0])
            if not found:
                return 0
            node = found
        t = int(np.frombuffer(self.pager.span(term * PAGE + 4 * node, 4), dtype=np.uint32)[0])
        return t

    # ---- sentences and postings ---------------------------------------------------
    def sentence(self, sid):
        e = btree_get(self.pager, self.h["sent_root"], int(sid))
        if e is None:
            return np.zeros(0, dtype=np.int32)
        off, n = e[0], e[1]
        raw = self.pager.span(self.h["tok_off"] * PAGE + off * self.dtype().itemsize, n * self.dtype().itemsize)
        return np.frombuffer(raw, dtype=self.dtype).astype(np.int32)

    def n_sentences(self):
        return self.h["n_sents"]

    def _post_entry(self, wid):
        return btree_get(self.pager, self.h["post_root"], int(wid))

    def postings_len(self, wid):
        e = self._post_entry(wid)
        return 0 if e is None else int(e[1])

    def postings(self, wid):
        e = self._post_entry(wid)
        if e is None:
            return np.zeros(0, dtype=np.int32)
        off, n = int(e[0]), int(e[1])
        raw = self.pager.span(self.h["pcells_off"] * PAGE + off * 4, n * 4)
        return np.frombuffer(raw, dtype=np.uint32).astype(np.int32)

    # ---- bonds --------------------------------------------------------------------
    def bond_entry(self, key):
        """The fields of a bond: its cell statistic, or a single successor inline."""
        e = btree_get(self.pager, self.h["bond_root"], int(key))
        if e is not None:
            return e
        if self.single_root is not None:
            r = btree_get(self.pager, self.single_root, int(key), dtype=self.single_dtype)
            if r is not None:
                word, count = int(r[0]), int(r[1])
                return (SINGLE, word, count, int(count == 1), int(count == 2),
                        int(count >= 3), 0, 0, 0, 0, 0, 0, 0)
        return None

    def bond_cells(self, off, n):
        if n == 0:
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
        raw = self.pager.span(self.h["bcells_off"] * PAGE + off * 8, n * 8)
        c = np.frombuffer(raw, dtype=np.uint32)
        return c[0::2].astype(np.int32), c[1::2].astype(np.int32)

    def p0(self):
        if self._p0 is None:
            c = np.frombuffer(self.pager.span(self.h["p0_off"] * PAGE, 4 * self.h["n_marks"]), dtype=np.uint32).astype(np.float64)
            self._p0 = c / c.sum()
        return self._p0

    # ---- the ladder decoder ---------------------------------------------------------
    def ladder(self, ctx, tau=None, max_rungs=None):
        """Modified Kneser-Ney over the rungs of the bond ladder.

        ctx: list of word ids (oldest first).  tau: stop early when the leader's
        share reaches tau.  Returns dict(word, share, p, rungs, reads).

        When the header carries fitted mixing weights (alpha, which build() writes
        when it was given a held-out slice), the decoder returns the fitted mixture
        over the rungs instead of the deepest rung alone, and stops early only when
        all the rungs of the context have been read.
        """
        self.pager.reset_stats()
        marks = self.marks
        K = min(len(ctx), self.h["K"])
        rungs = 0
        p = self.p0().copy()
        lead = None
        alpha = self.h.get("alpha")             # the fitted mixing weights, when the loss was run
        pm = np.zeros_like(p) if alpha is not None else None
        used = 0.0
        for k in range(1, K + 1):
            e = self.bond_entry(bond_of(ctx[-k:], marks))
            if e is not None and e[2] != 0:
                a, ncell, tot, n1, n2, n3plus, ev1, ev2, ev3, ev_c3 = e[:10]
                D1, D2, D3 = self.h["D"][k - 1]
                if a == SINGLE:
                    w = np.array([ncell], dtype=np.int32)
                    c = np.array([tot], dtype=np.int64)
                else:
                    w, c = self.bond_cells(a, ncell)
                D = np.where(c == 1, D1, np.where(c == 2, D2, D3))
                ev_mass = ev1 * (1 - D1) + ev2 * (2 - D2) + ev3 * (-D3) + ev_c3
                gamma = (D1 * n1 + D2 * n2 + D3 * n3plus + ev_mass) / tot
                p = gamma * p
                p[w] += np.maximum(c - D, 0) / tot
                rungs += 1
            if alpha is None:
                if rungs == 0:
                    continue
                lead = int(np.argmax(p))
                share = float(p[lead] / p.sum())
                if tau is not None and share >= tau:
                    break
            else:
                pm += alpha[k - 1] * p
                used += alpha[k - 1]
        if alpha is not None:
            p = pm / max(used, 1e-300)
        lead = int(np.argmax(p))
        share = float(p[lead] / max(p.sum(), 1e-300))
        return dict(word=lead, share=share, p=p, rungs=rungs, reads=self.pager.reads)

    # ---- the frame read-out ---------------------------------------------------------
    def _match(self, words, frame, gapmax=5):
        n = len(frame)
        m = len(words)
        if n == 0 or m < n:
            return None
        V = self.V
        for s0 in range(m):
            if words[s0] != frame[0]:
                continue
            pos = [s0]
            gstarted = False
            g = 0
            ok = True
            for k in range(1, n):
                p = pos[-1] + 1
                while p < m and words[p] != frame[k]:
                    if words[p] > V:
                        ok = False
                        break
                    p += 1
                if not ok or p >= m:
                    ok = False
                    break
                gap = p - pos[-1] - 1
                if gap:
                    if gstarted or gap > gapmax:
                        ok = False
                        break
                    gstarted = True
                    g += gap
                pos.append(p)
            if not ok:
                continue
            if n >= 2 and pos[-1] - pos[-2] > 1:
                seg = list(words[pos[-2] + 1:pos[-1]])
                if frame[-2] not in seg:
                    continue
            return pos
        return None

    def _slot(self, words, a, fset):
        V = self.V
        COMMA = self.punct[","]
        LP = self.punct["("]
        RP = self.punct[")"]
        p = a - 1
        depth = 0
        while p >= 0:
            v = int(words[p])
            if v == RP:
                depth += 1
                p -= 1
                continue
            if v == LP and depth > 0:
                depth -= 1
                p -= 1
                continue
            if v == COMMA:
                p -= 1
                continue
            if v <= V:
                if depth > 0:
                    p -= 1
                    continue
                if v > self.func_cut and v not in fset:
                    return v
                return None
            p -= 1
        return None

    def ask(self, question, tau=0.5, gapmax=None, df_max=60000, soft=None, ph=None,
            soft_prep=None):
        """Read out the answer word for a question, in any word order.

        The read-out itself lives in lexicon/query.py.
        """
        from . import query
        return query.ask(self, question, tau=tau,
                         gapmax=query.GAPMAX if gapmax is None else gapmax, df_max=df_max,
                         soft=query.SOFT if soft is None else soft,
                         ph=query.PH if ph is None else ph,
                         soft_prep=query.SOFT_PREP if soft_prep is None else soft_prep)

    def ask_ordered(self, question, tau=0.5, gapmax=5, df_max=60000):
        """The first read-out: the question is a frame whose words must appear in order.

        Kept for the record (it is the read-out the paraphrase table was measured with);
        ask() is the read-out the package ships.
        """
        self.pager.reset_stats()
        toks = re.findall(r"[a-z]+(?:['\-][a-z]+)*|[0-9]+", normalise(question))
        qt = [self.word_id(t) for t in toks]
        out = dict(word=None, share=0.0, hits=0, hole=None, reads=0, evidence=[], candidates=[])
        if not qt:
            out["reads"] = self.pager.reads
            return out
        for hole in range(len(qt)):
            frame = qt[:hole] + qt[hole + 1:]
            if not frame:
                continue
            uniq = list(dict.fromkeys(frame))
            dfs = {w: self.postings_len(w) for w in uniq}
            if min(dfs.values()) == 0:
                continue
            # intersect the posting lists of the frame's rare words, rarest first
            cand = None
            for w in sorted(uniq, key=lambda x: dfs[x]):
                if cand is not None and dfs[w] > df_max:
                    break
                pl = self.postings(w)
                cand = set(int(x) for x in pl) if cand is None else (cand & set(int(x) for x in pl))
                if not cand:
                    break
            if not cand:
                continue
            fset = set(frame)
            hits = []
            for sid in sorted(cand):
                words = self.sentence(sid)
                pos = self._match(words, frame, gapmax)
                if pos is None:
                    continue
                w = None
                if hole == 0:
                    w = self._slot(words, pos[0], fset)
                elif hole == len(qt) - 1:
                    p = pos[-1] + 1
                    while p < len(words) and words[p] > self.V:
                        p += 1
                    if p < len(words):
                        v = int(words[p])
                        if self.func_cut < v <= self.V and v not in fset:
                            w = v
                hits.append((sid, w))
                if len(hits) >= 400:
                    break
            if not hits:
                continue
            from collections import Counter
            tally = Counter(w for _, w in hits if w)
            out.update(hole=hole, hits=len(hits), evidence=hits[:8],
                       candidates=tally.most_common(5))
            if tally:
                top, cnt = tally.most_common(1)[0]
                share = cnt / max(sum(tally.values()), 1)
                out.update(word=top, share=share)
                if share < tau:
                    out.update(word=None)
            break
        out["reads"] = self.pager.reads
        return out


# ---- building -----------------------------------------------------------------------
def _trie(vocab_words):
    """Compact trie over words (sorted).  Returns chars, child, sib, term, root_child arrays."""
    chars = [0]
    child = [0]
    sib = [0]
    term = [0]
    root = 0

    def new_node(code):
        chars.append(code)
        child.append(0)
        sib.append(0)
        term.append(0)
        return len(chars) - 1

    for wid, w in enumerate(vocab_words, start=1):
        node = 0
        for i, c in enumerate(w):
            code = ord(c)
            # children of node are a sorted sibling chain
            ch = child[node]
            prev = 0
            cur = ch
            while cur and chars[cur] < code:
                prev = cur
                cur = sib[cur]
            if cur and chars[cur] == code:
                node = cur
                continue
            nd = new_node(code)
            if prev:
                sib[prev] = nd
            else:
                child[node] = nd
            sib[nd] = cur
            node = nd
        term[node] = wid
    return (np.array(chars, dtype=np.uint32), np.array(child, dtype=np.uint32),
            np.array(sib, dtype=np.uint32), np.array(term, dtype=np.uint32))


def _encode(sents, stoi, V):
    """Token ids for a list of sentences, with 0 for a word outside the dictionary."""
    codes, starts, lens = [], [], []
    pos = 0
    for s in sents:
        starts.append(pos)
        n = 0
        for w in s:
            if w in stoi:
                codes.append(stoi[w])
                n += 1
            elif w in PUNCT_ORDER:
                if n:
                    codes.append(V + 1 + PUNCT_ORDER.index(w))
                    n += 1
            else:
                codes.append(0)
                n += 1
        lens.append(n)
        pos += n
    return codes, starts, lens


def bond_arrays(model):
    """The whole bond table in memory: both kinds of entry, merged in key order.

    Returns keys (sorted), the per-key statistics, and the cells as a sorted
    coordinate array (key index << 32 | word) with their counts.
    """
    h = model.h
    P = model.pager
    ent = read_entries(P, h["bond_root"])
    raw = P.span(h["bcells_off"] * PAGE, int(h["n_bcells"]) * 8)
    cell = np.frombuffer(raw, dtype=np.uint32)
    cw = cell[0::2].astype(np.int64)
    cc = cell[1::2].astype(np.int64)
    wk = ent["key"].astype(np.uint64)
    wn = ent["b"].astype(np.int64)
    wtot = ent["c"].astype(np.int64)
    wn1 = ent["d"].astype(np.int64)
    wn2 = ent["e"].astype(np.int64)
    wn3 = ent["f"].astype(np.int64)
    we1 = ent["g"].astype(np.int64)
    we2 = ent["h"].astype(np.int64)
    we3 = ent["i"].astype(np.int64)
    wec = ent["j"].astype(np.int64)
    if h.get("bond_single_root") is None:
        keys = wk
        ncs, tot, n1, n2, n3p = wn, wtot, wn1, wn2, wn3
        ev1, ev2, ev3, evc = we1, we2, we3, wec
        coord = np.repeat(np.arange(len(wk), dtype=np.int64), wn) * (1 << 32) + cw
        cvals = cc
    else:
        dt = NARROW_U2 if h.get("single_dtype") == "u2" else NARROW_U4
        s = read_entries(P, h["bond_single_root"], dtype=dt)
        sk = s["key"].astype(np.uint64)
        sw = s["word"].astype(np.int64)
        sc = s["count"].astype(np.int64)
        nw, ns = len(wk), len(sk)
        allk = np.concatenate([wk, sk])
        order = np.argsort(allk, kind="stable")
        mpos = np.empty(len(order), dtype=np.int64)
        mpos[order] = np.arange(len(order))
        keys = allk[order]
        ncs = np.concatenate([wn, np.ones(ns, dtype=np.int64)])[order]
        tot = np.concatenate([wtot, sc])[order]
        n1 = np.concatenate([wn1, (sc == 1).astype(np.int64)])[order]
        n2 = np.concatenate([wn2, (sc == 2).astype(np.int64)])[order]
        n3p = np.concatenate([wn3, (sc >= 3).astype(np.int64)])[order]
        z = np.zeros(ns, dtype=np.int64)
        ev1 = np.concatenate([we1, z])[order]
        ev2 = np.concatenate([we2, z])[order]
        ev3 = np.concatenate([we3, z])[order]
        evc = np.concatenate([wec, z])[order]
        coord = np.concatenate([np.repeat(mpos[:nw], wn) * (1 << 32) + cw,
                                mpos[nw:] * (1 << 32) + sw])
        cvals = np.concatenate([cc, sc])
        prm = np.argsort(coord, kind="stable")
        coord = coord[prm]
        cvals = cvals[prm]
    return dict(keys=keys, ncs=ncs, tot=tot, n1=n1, n2=n2, n3p=n3p,
                ev1=ev1, ev2=ev2, ev3=ev3, evc=evc, coord=coord, cvals=cvals)


def rung_probs(model, va):
    """The ladder decoded at every order: K x L probabilities of the realised word.

    Row k-1 is the distribution after the rungs 1..k; column j is position K+1+j of va.
    """
    h = model.h
    K = h["K"]
    A = bond_arrays(model)
    U = A["keys"]
    tot = A["tot"].astype(np.float64)
    n1 = A["n1"].astype(np.float64)
    n2 = A["n2"].astype(np.float64)
    n3p = A["n3p"].astype(np.float64)
    ev1 = A["ev1"].astype(np.float64)
    ev2 = A["ev2"].astype(np.float64)
    ev3 = A["ev3"].astype(np.float64)
    evc = A["evc"].astype(np.float64)
    coord = A["coord"]
    cc = A["cvals"].astype(np.float64)
    P0 = model.p0()
    L = len(va) - 1 - K
    tgt = va[K + 1:K + 1 + L]
    out = np.empty((K, L), dtype=np.float64)
    for Kuse in range(1, K + 1):
        p = P0[tgt].copy()
        for k in range(1, Kuse + 1):
            kk, ww = B.keys_for(va, k, model.marks)
            idx = np.searchsorted(U, kk).astype(np.int64)
            ok = idx < len(U)
            ok[ok] = U[idx[ok]] == kk[ok]
            target = idx * (1 << 32) + ww.astype(np.int64)
            pos = np.clip(np.searchsorted(coord, target), 0, len(coord) - 1)
            hit = ok & (coord[pos] == target)
            idxc = np.clip(idx, 0, len(U) - 1)
            c = np.where(hit, cc[pos], 0.0)
            off = K - (k - 1)
            sl = slice(off, off + L)
            c = c[sl]
            ok = ok[sl]
            idxc = idxc[sl]
            t = np.where(ok, tot[idxc], 0.0)
            nz = t > 0
            D1, D2, D3 = h["D"][k - 1]
            D = np.where(c == 1, D1, np.where(c == 2, D2, D3))
            gamma = (D1 * n1[idxc] + D2 * n2[idxc] + D3 * n3p[idxc] + ev1[idxc] * (1 - D1)
                     + ev2[idxc] * (2 - D2) - ev3[idxc] * D3 + evc[idxc]) / np.where(nz, t, 1.0)
            term = np.where(c > 0, np.maximum(c - D, 0.0) / np.where(nz, t, 1.0), 0.0)
            p = np.where(nz, term + gamma * p, p)
        out[Kuse - 1] = p
    return out


def _simplex(x):
    """Euclidean projection of x onto the probability simplex (Duchi et al.)."""
    u = np.sort(x)[::-1]
    css = np.cumsum(u)
    idx = np.arange(1, len(x) + 1)
    cond = u - (css - 1.0) / idx > 0
    rho = idx[cond][-1]
    theta = (css - 1.0)[cond][-1] / rho
    return np.maximum(x - theta, 0.0)


def fit_mixture(P, iters=60, log=print):
    """Fit the mixing weights over the rungs by cross-entropy on held-out tokens.

    P is the K x L matrix of rung probabilities from rung_probs().  The weights
    alpha lie on the simplex and minimise -mean(log sum_k alpha_k P_k) by
    projected gradient descent with a backtracking step.  Returns (alpha, trace),
    trace being the (iteration, nll) pairs of the loss.
    """
    K, L = P.shape
    a = np.zeros(K)
    a[-1] = 1.0                              # the ladder as built: the deepest rung alone

    def obj(v):
        pm = np.clip(v @ P, 1e-300, None)
        return float(-np.log(pm).mean()), pm

    f, pm = obj(a)
    trace = [(0, f)]
    log("loss 0 nll %.5f ppl %.2f alpha %s" % (f, np.exp(f), np.array2string(a, precision=3)))
    step = 0.5
    for it in range(1, iters + 1):
        g = -(P / pm).mean(axis=1)
        while True:
            an = _simplex(a - step * g)
            fn, pmn = obj(an)
            if fn <= f - 1e-12 or step < 1e-10:
                break
            step *= 0.5
        if fn > f:
            break
        a, f, pm = an, fn, pmn
        trace.append((it, f))
        log("loss %d nll %.5f ppl %.2f step %.2g alpha %s"
            % (it, f, np.exp(f), step, np.array2string(a, precision=4)))
        step *= 1.5
    return a, trace


def build(corpus, out, vocab=20000, mode="stream", orders=(1, 2, 3, 4, 5), cap=64,
          seed=20261224, bonds=True, sentences=True, postings=True, dev_frac=0.0,
          loss_iters=60, dev_fold=None, log=print):
    t0 = time.time()
    text = open(corpus, encoding="utf-8").read()
    dev_words = []
    if mode == "stream":
        toks = tokenize_stream(text)
        if dev_fold is not None:
            i, n = dev_fold
            a = int(len(toks) * i / n)
            b = int(len(toks) * (i + 1) / n)
            sents, dev_words = [toks[:a] + toks[b:]], toks[a:b]
        elif dev_frac > 0.0:
            cut = max(1, int(len(toks) * (1.0 - dev_frac)))
            sents, dev_words = [toks[:cut]], toks[cut:]
        else:
            sents = [toks]
    else:
        sents = tokenize_sentence(text)
        if dev_frac > 0.0:
            n = sum(len(s) for s in sents)
            cut = max(1, int(n * (1.0 - dev_frac)))
            acc, i = 0, 0
            while i < len(sents) - 1 and acc + len(sents[i]) <= cut:
                acc += len(sents[i])
                i += 1
            dev_words = [w for s in sents[i:] for w in s]
            sents = sents[:max(i, 1)]
    log("tokenised %.1fs" % (time.time() - t0))

    from collections import Counter
    if mode == "stream":
        cnt = Counter(w for s in sents for w in s)
    else:
        cnt = Counter(w for s in sents for w in s if w not in PUNCT_ORDER and not (len(w) == 1 and not w.isalnum()))
    vocab_words = [w for w, _ in cnt.most_common(vocab + 1) if w != "<unk>"][:vocab]
    stoi = {w: i + 1 for i, w in enumerate(vocab_words)}
    V = len(vocab_words)
    log("vocabulary %d of %d types" % (V, len(cnt)))

    # encode
    codes, starts, lens = _encode(sents, stoi, V)
    ids = np.array(codes, dtype=np.int32)
    n_sents = len(sents)
    del codes, sents, text               # the token strings are the bulk of the peak: free them now
    if mode == "stream":
        del toks
    starts = np.array(starts, dtype=np.int64)
    lens = np.array(lens, dtype=np.int32)
    dev_ids = (np.array(_encode([dev_words], stoi, V)[0], dtype=np.int32)
               if dev_words else np.zeros(0, dtype=np.int32))
    N = len(ids)
    if N == 0 or V == 0:
        raise ValueError("corpus %s is empty: nothing to train on" % corpus)
    log("encoded %d tokens in %d sentences %.1fs" % (N, n_sents, time.time() - t0))
    if len(dev_ids):
        log("held out the last %d of %d tokens for the loss" % (len(dev_ids), N + len(dev_ids)))

    rng = np.random.default_rng(seed)
    n_marks = V + 1 + len(PUNCT_ORDER)
    marks = (rng.integers(0, 2 ** 63, size=n_marks, dtype=np.uint64) * np.uint64(2)
             + rng.integers(0, 2, size=n_marks, dtype=np.uint64))
    marks_u64 = marks

    w = Writer(out)
    w.region(b"\0" * PAGE)                    # page 0: header, written last
    h = dict(magic=MAGIC, page_size=PAGE, n_words=V, n_marks=n_marks, punct_order=PUNCT_ORDER, K=0,
             token_dtype="u2" if V + 20 < 65535 else "u4", cap=cap, seed=seed, mode=mode,
             corpus=str(corpus), n_tokens=N, n_sents=n_sents, orders=[])

    # marks
    h["marks_off"] = w.region(marks_u64.tobytes())
    # word strings
    blob = b""
    offs = np.zeros(V + 2, dtype=np.uint32)
    for i, wd in enumerate(vocab_words, start=1):
        offs[i] = len(blob)
        blob += wd.encode("utf-8")
    offs[V + 1] = len(blob)
    h["wblob_off"] = w.region(blob)
    h["wblob_len"] = len(blob)
    h["woff_off"] = w.region(offs.tobytes())
    # trie
    ch, cd, sb, tm = _trie(vocab_words)
    h["trie_char_off"] = w.region(ch.tobytes())
    h["trie_child_off"] = w.region(cd.tobytes())
    h["trie_sib_off"] = w.region(sb.tobytes())
    h["trie_term_off"] = w.region(tm.tobytes())
    log("dictionary written %.1fs" % (time.time() - t0))

    # sentences
    tok_dtype = np.uint16 if h["token_dtype"] == "u2" else np.uint32
    h["tok_off"] = w.region(ids.astype(tok_dtype).tobytes())
    if sentences and n_sents > 1:
        ent = make_entries(dict(key=np.arange(n_sents, dtype=np.uint64),
                                a=starts.astype(np.uint32), b=lens.astype(np.uint32)))
    else:
        ent = make_entries(dict(key=np.array([0], dtype=np.uint64), a=np.array([0], dtype=np.uint32),
                                b=np.array([0], dtype=np.uint32)))
    h["sent_root"] = build_btree(w, ent)
    log("sentences written %.1fs" % (time.time() - t0))

    # postings
    if postings:
        sid_of = np.repeat(np.arange(n_sents, dtype=np.int32), lens)
        keep = (ids > 0) & (ids <= V)
        wi = ids[keep]
        si = sid_of[keep]
        order = np.lexsort((si, wi))
        wi = wi[order]
        si = si[order]
        chg = np.r_[True, (wi[1:] != wi[:-1]) | (si[1:] != si[:-1])]
        s = np.flatnonzero(chg)
        uw = wi[s]
        us = si[s]
        wchg = np.r_[True, uw[1:] != uw[:-1]]
        wstart = np.flatnonzero(wchg)
        wn = np.diff(np.append(wstart, len(uw)))
        woff = np.r_[0, np.cumsum(wn)[:-1]]
        h["pcells_off"] = w.region(us.astype(np.uint32).tobytes())
        ent = make_entries(dict(key=uw[wstart].astype(np.uint64), a=woff.astype(np.uint32), b=wn.astype(np.uint32)))
        h["post_root"] = build_btree(w, ent)
        h["n_pcells"] = int(len(us))
        log("postings written %d cells %.1fs" % (len(us), time.time() - t0))
    else:
        h["pcells_off"] = w.region(b"\0" * PAGE)
        h["post_root"] = build_btree(w, make_entries(dict(key=np.array([0], dtype=np.uint64))))
        h["n_pcells"] = 0

    # p0: the backing distribution of the ladder: unigram continuation counts
    # (the number of distinct words that precede each word), punctuation included
    prev = ids[:-1].astype(np.int64)
    nxt = ids[1:].astype(np.int64)
    if n_sents > 1:
        sid_all = np.repeat(np.arange(n_sents, dtype=np.int32), lens)
        same = sid_all[:-1] == sid_all[1:]
        prev, nxt = prev[same], nxt[same]
    pair = np.unique(prev * n_marks + nxt)
    p0 = np.bincount(pair % n_marks, minlength=n_marks)[:n_marks].astype(np.uint32)
    h["p0_off"] = w.region(p0.tobytes())

    # bonds
    if bonds:
        sid_of = np.repeat(np.arange(n_sents, dtype=np.int32), lens)
        order = sorted(orders)
        K = max(order)
        tabs = []
        for k in order:
            kk, ww = B.keys_for(ids, k, marks_u64)
            if n_sents > 1:
                m_valid = sid_of[:len(kk)] == sid_of[k:]
                kk = kk[m_valid]
                ww = ww[m_valid]
            if k == K:
                uk, uw, un = _counts(kk, ww)
                kind = 0
            else:
                # continuation counts: distinct predecessors of (context, next)
                kk_all, _ = B.keys_for(ids, k, marks_u64)
                kc = kk_all[1:]
                nxt = ids[k + 1:]
                prv = ids[:len(ids) - k - 1]
                if n_sents > 1:
                    mv = sid_of[1:len(kc) + 1] == sid_of[k + 1:k + 1 + len(kc)]
                    kc, nxt, prv = kc[mv], nxt[mv], prv[mv]
                dt = np.dtype([("k", np.uint64), ("w", np.int32), ("u", np.int32)])
                a = np.empty(len(kc), dtype=dt)
                a["k"] = kc
                a["w"] = nxt
                a["u"] = prv
                u = np.unique(a)
                same = np.empty(len(u), dtype=bool)
                same[0] = False
                same[1:] = (u["k"][1:] == u["k"][:-1]) & (u["w"][1:] == u["w"][:-1])
                sx = np.flatnonzero(~same)
                uk = u["k"][sx]
                uw = u["w"][sx]
                un = np.diff(np.append(sx, len(u))).astype(np.int64)
                kind = 1
            if len(uk) == 0:
                continue
            t = _cap_table(uk, uw, un, cap)
            t["kind"] = np.full(len(t["keys"]), kind, dtype=np.uint32)
            tabs.append(t)
            log("bonds k=%d: %d keys %.1fs" % (k, len(uk), time.time() - t0))
        # one key order over all orders; cells laid out in that order
        allk = np.concatenate([t["keys"] for t in tabs]).astype(np.uint64)
        nk = [len(t["keys"]) for t in tabs]
        bounds = np.r_[0, np.cumsum(nk)]
        gorder = np.argsort(allk, kind="stable")
        grank = np.empty(len(allk), dtype=np.int64)
        grank[gorder] = np.arange(len(allk))
        cell_rank = np.concatenate([np.repeat(grank[bounds[i]:bounds[i + 1]], tabs[i]["n_cells"]) for i in range(len(tabs))])
        cw = np.concatenate([t["cells_w"] for t in tabs]).astype(np.uint32)
        cc = np.concatenate([t["cells_c"] for t in tabs]).astype(np.uint32)
        perm = np.argsort(cell_rank, kind="stable")
        cw = cw[perm]
        cc = cc[perm]
        ncs = np.concatenate([t["n_cells"] for t in tabs])[gorder]
        offs = np.r_[0, np.cumsum(ncs)[:-1]].astype(np.uint32)
        ent = make_entries(dict(
            key=allk[gorder],
            a=offs, b=ncs.astype(np.uint32),
            c=np.concatenate([t["tot"] for t in tabs])[gorder].astype(np.uint32),
            d=np.concatenate([t["n1"] for t in tabs])[gorder].astype(np.uint32),
            e=np.concatenate([t["n2"] for t in tabs])[gorder].astype(np.uint32),
            f=np.concatenate([t["n3plus"] for t in tabs])[gorder].astype(np.uint32),
            g=np.concatenate([t["ev1"] for t in tabs])[gorder].astype(np.uint32),
            h=np.concatenate([t["ev2"] for t in tabs])[gorder].astype(np.uint32),
            i=np.concatenate([t["ev3"] for t in tabs])[gorder].astype(np.uint32),
            j=np.concatenate([t["ev4"] for t in tabs])[gorder].astype(np.uint32),
            k=np.concatenate([t["kind"] for t in tabs])[gorder].astype(np.uint32)))
        # a key with one successor and no evicted mass keeps the successor inline
        first_c = cc[offs.astype(np.int64)]
        single = ((ncs == 1) & (ent["g"] == 0) & (ent["h"] == 0) & (ent["i"] == 0)
                  & (ent["j"] == 0) & (first_c < 65535))
        nd = NARROW_U2 if V + 20 < 65535 else NARROW_U4
        sidx = np.flatnonzero(single)
        narr = np.zeros(len(sidx), dtype=nd)
        narr["key"] = ent["key"][sidx]
        narr["word"] = cw[offs[sidx].astype(np.int64)]
        narr["count"] = first_c[sidx]
        # the wide tree keeps the keys with several successors (and any with evicted mass)
        wmask = ~single
        owner = np.repeat(np.arange(len(ent), dtype=np.int64), ncs)
        keepc = wmask[owner]
        cw2 = cw[keepc]
        cc2 = cc[keepc]
        entw = ent[wmask].copy()
        ncw = entw["b"].astype(np.int64)
        entw["a"] = np.r_[0, np.cumsum(ncw)[:-1]].astype(np.uint32)
        cells = np.empty(2 * len(cw2), dtype=np.uint32)
        cells[0::2] = cw2
        cells[1::2] = cc2
        h["bcells_off"] = w.region(cells.tobytes())
        if len(entw):
            h["bond_root"] = build_btree(w, entw)
        else:
            h["bond_root"] = build_btree(w, make_entries(dict(key=np.array([0], dtype=np.uint64))))
        h["n_bcells"] = int(len(cw2))
        h["n_single"] = int(len(narr))
        if len(narr):
            h["bond_single_root"] = build_btree(w, narr, dtype=nd)
            h["single_dtype"] = "u2" if nd is NARROW_U2 else "u4"
        h["K"] = K
        h["orders"] = order
        h["D"] = []
        for t in tabs:
            g = t["gstats"]
            D = _discounts(dict(n1=np.float64(g["n1"]), n2=np.float64(g["n2"]),
                                n3=np.float64(g["n3"]), n4=np.float64(g["n4"])))
            h["D"].append([round(float(D[0]), 6), round(float(D[1]), 6), round(float(D[2]), 6)])
        log("bonds written %d keys (%d single inline, %d wide), %d cells stored in the cell region %.1fs"
            % (len(ent), len(narr), len(entw), len(cw2), time.time() - t0))
    else:
        h["bcells_off"] = w.region(b"\0" * PAGE)
        h["bond_root"] = build_btree(w, make_entries(dict(key=np.array([0], dtype=np.uint64))))
        h["n_bcells"] = 0
        h["n_single"] = 0
        h["K"] = 0

    h["n_pages"] = w.n_pages
    h["build_seconds"] = round(time.time() - t0, 1)
    w.close()

    def _write_header():
        blob = json.dumps(h).encode("utf-8")
        assert len(blob) < PAGE
        with open(out, "r+b") as f:
            f.seek(0)
            f.write(blob + b"\0" * (PAGE - len(blob)))

    _write_header()
    # the loss: fit the mixing weights over the rungs on the held-out tokens
    if len(dev_ids) > 0 and h.get("K", 0) > 0:
        tf = time.time()
        m = Lexicon.load(out, cache=8192)
        P = rung_probs(m, dev_ids)
        alpha, trace = fit_mixture(P, iters=loss_iters, log=log)
        h["alpha"] = [float(x) for x in alpha]
        h["loss"] = dict(split="held_out_fold" if dev_fold is not None else "held_out_tail",
                         dev_tokens=int(len(dev_ids)),
                         iters=int(len(trace) - 1),
                         nll0=round(float(trace[0][1]), 5), nll=round(float(trace[-1][1]), 5),
                         ppl0=round(float(np.exp(trace[0][1])), 2),
                         ppl=round(float(np.exp(trace[-1][1])), 2))
        h["loss"]["seconds"] = round(time.time() - tf, 1)
        if dev_fold is not None:
            h["loss"]["fold"] = "%d of %d" % (dev_fold[0] + 1, dev_fold[1])
        log("the loss fit %d held-out tokens: ppl %.2f -> %.2f in %.1fs, alpha %s"
            % (len(dev_ids), h["loss"]["ppl0"], h["loss"]["ppl"], h["loss"]["seconds"],
               np.array2string(alpha, precision=4)))
        h["build_seconds"] = round(time.time() - t0, 1)
        _write_header()
    log("wrote %s: %.1f MB in %.1fs" % (out, (h["n_pages"] * PAGE) / 1e6, time.time() - t0))
    return h
