import sys; sys.path.insert(0,".")
from lexicon.model import Lexicon
m=Lexicon.load("data/_small.lex")
print("V",m.V)
for i in [1,2,3,4,5,485]: print(i, m.word(i))
for w in ["the","e","the","april","capital"]:
    print(w, m.word_id(w), "->", m.word(m.word_id(w)) if m.word_id(w) else "")
h=m.h
import numpy as np
print("hdr", {k:h[k] for k in ["trie_char_off","trie_child_off","trie_sib_off","trie_term_off","wblob_off","woff_off"]})
print("child[0]", np.frombuffer(m.pager.span(h["trie_child_off"]*4096,4),dtype=np.uint32))
print("chars 0..20", np.frombuffer(m.pager.span(h["trie_char_off"]*4096,20),dtype=np.uint8))
