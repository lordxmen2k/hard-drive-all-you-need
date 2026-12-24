"""Word-level tokenisation for the Lexicon.

Two modes.  "stream" is whitespace splitting with case preserved, the
tokenisation of the WikiText-2 word benchmark.  "sentence" is the word-level
encyclopaedic tokenisation: lowercase words (letters, digits, internal
apostrophes and hyphens), punctuation kept as separate tokens, and a sentence
ending at . ! ?
"""
import re

WORD = re.compile(r"[a-z]+(?:['\-][a-z]+)*|[0-9]+")
TOKEN = re.compile(r"[a-z]+(?:['\-][a-z]+)*|[0-9]+|[.,!?;:()\"\-]")
END = ".!?"
PUNCT = set(".,!?;:()\"­")

def normalise(s):
    return s.lower().replace("\u2019", "'").replace("\u2013", "-")

def tokenize_stream(text):
    """Whitespace split, case preserved.  Returns one list of tokens."""
    return text.split()

def tokenize_sentence(text):
    """Returns a list of sentences; each sentence is a list of tokens (words and punctuation)."""
    sents = []
    cur = []
    for m in TOKEN.finditer(normalise(text)):
        w = m.group(0)
        if w in END:
            if cur:
                cur.append(w)
                sents.append(cur)
                cur = []
        else:
            cur.append(w)
    if cur:
        sents.append(cur)
    return sents
