"""Query a trained Lexicon model file.

    python -m lexicon.ask --model data/wiki.lex "What is the capital of France?" --evidence
"""
import argparse, json, time
from .model import Lexicon


def ask_once(model, question, tau=0.5, gapmax=None, df_max=60000, evidence=False):
    t0 = time.time()
    r = model.ask(question, tau=tau, gapmax=gapmax, df_max=df_max)
    out = dict(question=question,
               answer=None if r["word"] is None else model.word(r["word"]),
               confidence=round(r["share"], 3), hits=r["hits"], hole=r["hole"],
               page_reads=r["reads"], seconds=round(time.time() - t0, 4),
               candidates=[(model.word(w), c) for w, c in r["candidates"]])
    if evidence:
        out["evidence"] = []
        for sid, w in r["evidence"]:
            toks = model.sentence(sid)
            txt = " ".join(model.word(int(x)) if int(x) <= model.V else model.punct_id.get(int(x), "?") for x in toks)
            out["evidence"].append(dict(sentence=sid, slot=None if w is None else model.word(w), text=txt))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="lexicon.ask")
    p.add_argument("--model", required=True)
    p.add_argument("questions", nargs="+")
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--gapmax", type=int, default=None)
    p.add_argument("--df-max", type=int, default=60000)
    p.add_argument("--evidence", action="store_true")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    m = Lexicon.load(a.model)
    for q in a.questions:
        r = ask_once(m, q, a.tau, a.gapmax, a.df_max, a.evidence)
        if a.json:
            print(json.dumps(r, ensure_ascii=False))
        else:
            ans = r["answer"] if r["answer"] is not None else "I don't know"
            print("%s -> %s  (confidence %.2f, %d sentences read, %d page reads, %.3fs)"
                  % (q, ans, r["confidence"], r["hits"], r["page_reads"], r["seconds"]))
            for e in r.get("evidence", []):
                print("    [%d] %s" % (e["sentence"], e["text"][:150]))


if __name__ == "__main__":
    main()
