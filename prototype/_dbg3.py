import sys; sys.path.insert(0,".")
from lexicon.model import Lexicon
m=Lexicon.load("data/_small.lex")
for q in ["What is the capital of Norway?","What is the capital of Japan?"]:
    r=m.ask(q)
    print(q, "->", r["word"] and m.word(r["word"]), "share",r["share"],"hits",r["hits"],"hole",r["hole"],"reads",r["reads"])
    for sid,w in r["evidence"]:
        print("   ev", sid, w and m.word(w), "|", " ".join(m.word(x) if x<=m.V else m.punct_id[x] for x in m.sentence(sid)))
    qt=[m.word_id(t) for t in ["is","the","capital","of","norway"]]
    print("   frame postings:", [(m.word(x), m.postings_len(x)) for x in qt])
    sid=r["evidence"][0][0] if r["evidence"] else None
    if sid is not None:
        words=m.sentence(sid); print("   match:", m._match(words, qt), "slot:", m._slot(words, m._match(words,qt)[0], set(qt)) if m._match(words,qt) else None)
