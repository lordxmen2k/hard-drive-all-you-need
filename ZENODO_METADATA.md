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
Lexicon; bond table; frame read-out; Kneser--Ney ladder; WikiText-2; Simple Wikipedia;
page reads; word-level perplexity; hard-drive-resident model; Tico Internet

**Description**

A language model that is a file. A corpus is streamed once in a single pass; one file is
written; the file is queried by reading 4 KiB pages. The model is a dictionary held as a
compact trie on pages, a **bond** --- a 64-bit rolling address of a context of k words ---
with a capped list of the words that follow it, a posting list from each word to the
sentences that contain it, and one B-tree that indexes all of it. Words are decoded by a
modified Kneser-Ney ladder over the rungs of the bond table; a question is answered by
fitting its remaining tokens as a frame onto the model's own sentences and reading out the
word in the hole. No question lines occur in the training text and no question template
occurs in the code.

Measured: trained on WikiText-2 in 16.4 s on two CPU cores, the model file is 115.7 MB
(compact layout; the all-wide build was 405.1 MB for the same probabilities) and reaches
194.8 word-level perplexity at a 20 000-word vocabulary (raw bigram over the same data:
237.5), or 193.4 with five fitted mixing weights; the ladder costs 14.8 page reads per
predicted word on a cold cache (median 13, maximum 40), and a 3.9 KB word cache in the
decoder takes the same validation set to 158.31 with the file unchanged. A 184.7 MB model of Simple Wikipedia answers 37 of 37 capital questions
from the plain lead-paragraph corpus, in 0.046 s and 51.7 page reads per question (maximum
158); asked in eight phrasings of the same question, a relaxed read-out that also allows a
two-token phrase as the hole holds 37 of 37 in the corpus's phrasing and reaches 36 of 37
when only the interrogative phrase changes. Every table is the same B-tree of 4 KiB pages (68 entries per leaf, 341 children per
node), depth 3 at 5.6 million keys, measured.

Reported negatives, with the authors' own design as the subject: a question outside the
corpus's frame family is answered wrongly with confidence 1.00; the ladder alone, trained
on a question-augmented corpus, answers 29 of 29 frames present in its training text and
0 of 8 held-out ones; a Hilbert-space (Born-rule) reading of the same counts reaches
58 080 perplexity alone and 348.2 when trained at rank 64, against 194.8 for the table; a
50 000-word build abstains on Botswana because its capital is the 50 631st most frequent
type. The paper states the storage-energy counter-case against itself (Kyung et al.,
arXiv:2508.06978) and does not claim quality parity with neural models, nor any quantum
hardware.

The form of the paper follows Vaswani et al. (2017); the title follows the "… is all you
need" meme counted by Alyakin (arXiv:2512.19700). An earlier book by the same author,
KIANU, established the ledger-and-status method used here. A public source ledger
(`research/source_ledger.md`, survey date 2026-12-24) records every external claim with its
status; the build gates every number in the manuscript against the `eval/` file it was
measured into.

**Related identifiers**  
- Is supplement to / is part of: https://github.com/lordxmen2k/hard-drive-all-you-need (package, tests, measurements, paper source)
- References: the rows of `research/source_ledger.md` (A1--A6, B1--B6, C1--C2, D1--D10, E1--E13, F1--F2)

**Files**  
- `hard-drive-all-you-need.pdf` --- the paper, US letter, two columns
- repository archive --- `lexicon/` (the model), `tools/` + `eval/` (the measurements), `tests/`, `figures/`, `paper/` (LaTeX source and build gates)
