import sys, time
sys.path.insert(0, ".")
from lexicon.model import Lexicon, build
open("data/_small.txt","w").write("\n".join(open("data/simplewiki_lead.txt").read().split("\n")[:4000]))
t0=time.time()
h=build("data/_small.txt","data/_small.lex",vocab=8000,mode="sentence",orders=(1,2),cap=32)
print("build", time.time()-t0)
m=Lexicon.load("data/_small.lex")
for w in ["the","capital","norway","oslo","british","kokos"]:
    i=m.word_id(w); print("word",w,i, m.word(i) if i else None)
print("sentence 0:", [m.word(x) if x<=m.V else m.punct_id[x] for x in m.sentence(0)][:30])
print("postings capital:", m.postings_len(m.word_id("capital")))
# ladder on a context
m.pager.reset_stats()
ctx=[m.word_id(w) for w in "the capital of norway".split()]
r=m.ladder(ctx)
print("ladder ->", m.word(r["word"]), r["share"], r["rungs"], r["reads"])
r=m.ladder([m.word_id(w) for w in "the capital of france".split()])
print("ladder france ->", m.word(r["word"]), r["share"], r["rungs"], r["reads"])
r=m.ask("What is the capital of Norway?")
print("ask:", r["word"] and m.word(r["word"]), r["share"], r["hits"], r["reads"], r["candidates"][:3])
