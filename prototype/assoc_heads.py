import sys, re, time, json, collections
import numpy as np
sys.path.insert(0, '.')
from lexicon.text import tokenize_sentence

t0 = time.time()
sents = tokenize_sentence(open('data/simplewiki_lead.txt').read())
print('sentences', len(sents), '%.0fs' % (time.time() - t0), flush=True)
cnt = collections.Counter(w for s in sents for w in s)
V = 80000; F = 100
vocab = [w for w, _ in cnt.most_common(V)]
stoi = {w: i + 1 for i, w in enumerate(vocab)}
funcset = set(w for w, _ in cnt.most_common(F))

keys = []; vals = []
for s in sents:
    c = [stoi[w] for w in s if w in stoi and w not in funcset]
    if len(c) < 3:
        continue
    head = c[0]; rest = c[1:]
    r = np.array(rest, dtype=np.int64)
    iu = np.triu_indices(len(r), 1)
    lo = np.minimum(r[iu[0]], r[iu[1]]); hi = np.maximum(r[iu[0]], r[iu[1]])
    pk = np.unique((lo << 20) | hi)
    keys.append(pk); vals.append(np.full(len(pk), head, dtype=np.int64))
keys = np.concatenate(keys); vals = np.concatenate(vals)
print('rows', len(keys), '%.0fs' % (time.time() - t0), flush=True)
order = np.lexsort((vals, keys)); keys = keys[order]; vals = vals[order]
chg = np.empty(len(keys), dtype=bool); chg[0] = True
chg[1:] = (keys[1:] != keys[:-1]) | (vals[1:] != vals[:-1])
sx = np.flatnonzero(chg)
U = keys[sx]; H = vals[sx]; C = np.diff(np.append(sx, len(keys)))
kchg = np.empty(len(U), dtype=bool); kchg[0] = True; kchg[1:] = U[1:] != U[:-1]
ks = np.flatnonzero(kchg); K = U[ks]; KL = np.diff(np.append(ks, len(U)))
print('unique pairs', len(K), 'cells', len(U), '%.0fs' % (time.time() - t0), flush=True)

def lookup(k):
    i = int(np.searchsorted(K, k))
    if i >= len(K) or K[i] != k:
        return None
    a = int(ks[i]); b = a + int(KL[i])
    return H[a:b], C[a:b]

WORD = re.compile(r"[a-z]+(?:['\-][a-z]+)*|[0-9]+")
def ask(q):
    toks = WORD.findall(q.lower())
    ids = []
    for t in toks:
        if t in funcset:
            continue
        if t not in stoi:
            return None, 0.0, 'oov:' + t
        ids.append(stoi[t])
    if len(ids) < 3:
        return None, 0.0, 'too few words'
    for h in range(len(ids)):
        rest = ids[:h] + ids[h + 1:]
        if len(rest) != 2:
            continue
        lo, hi = (rest[0], rest[1]) if rest[0] < rest[1] else (rest[1], rest[0])
        r = lookup((lo << 20) | hi)
        if r is None:
            continue
        hs, cs = r
        j = int(np.argmax(cs)); tot = float(cs.sum())
        return vocab[int(hs[j]) - 1], float(cs[j]) / tot, 'hit'
    return None, 0.0, 'no pair'

pairs = json.load(open('eval/qa_capital.json'))
ok = 0
for e, a in pairs:
    ans, conf, why = ask('What is the capital of %s?' % e.capitalize())
    good = (ans == a)
    ok += good
    if not good:
        print('FAIL %-12s exp %-12s got %-12s conf %.2f %s' % (e, a, str(ans), conf, why), flush=True)
print('capitals %d/%d' % (ok, len(pairs)), '%.0fs' % (time.time() - t0), flush=True)
for q in ['What is the capital of Atlantis?', 'What is the capital of Zorgland?',
          'What is the colour of France?', 'What is the capital of the Moon?',
          'Who is the king of Norway?']:
    print('CONTROL %-35s -> %s' % (q, ask(q)), flush=True)
