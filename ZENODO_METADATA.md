# Zenodo metadata

**Title**  
A Hard Drive Is All You Need; a CPU Is All It Takes: A Word-Level Language Model Built from a Dictionary, Its Associations, and a B-Tree in 16 Seconds on Two CPU Cores

**Author**  
Gerald Enrique Nelson Mc Kenzie

**Affiliation / imprint**  
Tico Internet LLC

**Publication date**  
2026-12-24

**Resource type**  
Publication / Preprint; the repository also holds software (the `lexicon` package), tests and the measurement logs

**DOI**  
10.5281/zenodo.25613414

**Licence**  
Apache License 2.0

**Language**  
English (British spelling)

**Keywords (generic, 10)**  
language models; n-gram language modelling; smoothing; information retrieval; storage systems;
B-trees; data structures; memory hierarchy; model compression; open source software

**Keywords (specific, 10)**  
Lexicon; bond table; bag read-out; decoder reader; Kneser--Ney ladder; WikiText-2; Simple Wikipedia;
page reads; word-level perplexity; hard-drive-resident model; Tico Internet

**Description**

A language model that is a file. A corpus is streamed once in a single pass; one file is
written; the file is queried by reading 4 KiB pages. The model is a dictionary held as a
compact trie on pages, a **bond** --- a 64-bit rolling address of a context of k words ---
with a capped list of the words that follow it, a posting list from each word to the
sentences that contain it, and one B-tree that indexes all of it. Words are decoded by a
modified Kneser-Ney ladder over the rungs of the bond table. A question is read out as a
bag of words: a hole is removed, the most specific frame a sentence of the corpus can
confirm is matched, and the content word the sentence places beside it is the answer. No
question lines occur in the training text and no question template occurs in the code.

Measured: trained on WikiText-2 in 16.4 s on two CPU cores, the model file is 115.7 MB
(compact layout; the all-wide build was 405.1 MB for the same probabilities) and reaches
194.8 word-level perplexity at a 20 000-word vocabulary (raw bigram over the same data:
237.5), or 193.4 with five fitted mixing weights; the ladder costs 14.8 page reads per
predicted word on a cold cache (median 13, maximum 40). Perplexity below 100 is reached by
an 8 000-word output vocabulary (13.40% of validation tokens unknown, base ladder 110.7 at
108.0 MB) and by a decoder's **reader** --- a causal n-gram memory of the stream just read,
nothing written to the file --- which takes the same file from 110.75 to 83.24 on
validation while keeping 634.4 MB of state in RAM; at 20 000 words the reader gives
193.44 -> 131.80. At the 33 000-word vocabulary the ladder scores 248.8, matching the
published modified Kneser-Ney 5-gram at 248.7 (Chiu & Rush, EMNLP 2020): the fall to 194.8
is 2.1% more tokens lumped into a cheap unknown token, not a sharper estimator. A corpus
lever of 1.0 / 2.05 / 4.0 million tokens gives 232.3 / 194.8 / 167.0 (ppl ~ N^-0.24).

A 184.7 MB model of Simple Wikipedia answers 35 of 37 capital questions exactly, abstains
on 2 and never answers wrongly, from the plain lead-paragraph corpus, in 0.0151 s and 72.5
page reads per question (maximum 192); four permutations of every question change no
answer (0 of 148); eight phrasings score 238 exact / 40 abstained / 18 wrong of 296; three
relations not used to design the rule (currency, official language, largest city) give 3,
3 and 9 exact (of 37, 36 and 37). An earlier ordered read-out, kept as ask_ordered,
answered 37/37 in the corpus's phrasing.

Reported negatives: a question outside the corpus's frame family is answered wrongly with
confidence 1.00 (king of Norway -> viii); the ladder alone on a question-augmented corpus
answers 29 of 29 training frames and 0 of 8 held-out; soft function words take 238 exact to
136; a soft preposition takes mean page reads from 47.5 to 5 829.7 per query; a two-word
slot buys no coverage; a Hilbert-space (Born-rule) reading of the same counts reaches 58 080
perplexity alone and 348.2 trained at rank 64, against 194.8 for the table; a 50 000-word
build abstains on Botswana because its capital is the 50 631st most frequent type. The
paper states the storage-energy counter-case against itself (Kyung et al., arXiv:2508.06978)
and does not claim quality parity with neural models, nor any quantum hardware.

The title has two claims: the drive holds every table, and the CPU does every arithmetic
(one pass over plain text on two CPU cores, 16.4 s; no GPU). The form of the paper follows
Vaswani et al. (2017); the title follows the "… is all you need" meme counted by Alyakin
(arXiv:2512.19700). An earlier book by the same author, KIANU, established the
ledger-and-status method used here. A public source ledger (`research/source_ledger.md`,
survey date 2026-12-24) records every external claim with its status; the build gates every
number in the manuscript against the `eval/` file it was measured into.

**Related identifiers**  
- Is supplement to / is part of: https://github.com/lordxmen2k/hard-drive-all-you-need (package, tests, measurements, paper source)
- References: the rows of `research/source_ledger.md` (A1--A7, B1--B6, C1--C2, D1--D10, E1--E26, F1--F3)

**Files**  
- `hard-drive-all-you-need.pdf` --- the paper, US letter, two columns
- repository archive --- `lexicon/` (the model), `tools/` + `eval/` (the measurements), `tests/`, `figures/`, `paper/` (LaTeX source and build gates)
