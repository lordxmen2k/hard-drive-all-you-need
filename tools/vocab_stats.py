"""The unknown rate of the validation set at two dictionary sizes; writes eval/vocab_stats.json."""
import collections, json

tr = open("data/wt2_train.txt").read().split()
va = open("data/wt2_valid.txt").read().split()
cnt = collections.Counter(tr)
out = {"valid_tokens": len(va), "train_tokens": len(tr),
       "literal_unk_valid": sum(1 for w in va if w == "<unk>")}
for V in (20000, 33000):
    vocab = set(w for w, _ in cnt.most_common(V))
    oov = [w for w in va if w not in vocab]
    out["V%d" % V] = dict(oov_tokens=len(oov), oov_types=len(set(oov)),
                          oov_pct=round(100.0 * len(oov) / len(va), 2))
json.dump(out, open("eval/vocab_stats.json", "w"), indent=1)
print(json.dumps(out, indent=1))
