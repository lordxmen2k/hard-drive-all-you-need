# A Hard Drive Is All You Need; a CPU Is All It Takes

**A Word-Level Language Model Built from a Dictionary, Its Associations, and a B-Tree in 16 Seconds on Two CPU Cores**

Gerald Enrique Nelson Mc Kenzie · Tico Internet LLC · 2026 · Apache License 2.0 ·
DOI [10.5281/zenodo.25613414](https://doi.org/10.5281/zenodo.25613414)

One repository, four things: the **paper** (`paper/`, built to
`output/hard-drive-all-you-need.pdf`), the **model** (`lexicon/`), the **measurements**
(`tools/`, `eval/`), and the **tests** (`tests/`).

## What it is

A language model that is a file.  A corpus is streamed once; one file is written; the file
answers questions and predicts words by reading pages.

- the **dictionary** is a compact trie on pages; a word is the address of its terminal node;
- a word has a 64-bit **mark**; a context of k words is a **bond** (rotated marks XORed with
  an order salt) that is rolling and nested, so every shorter context is derived, not looked up;
- the **associations** are cell chains: for each bond, the capped list of words that follow it
  (the bond table); for each word, the sorted list of sentences that contain it (the posting
  table); for each sentence, its token span (the sentence table);
- one **B-tree** indexes them all: 68 entries per 4 KiB leaf, 341 children per node, so a
  lookup is `1 + ceil(log_341(M/68))` page reads (3 at 5.6 million keys), and the pager counts
  every page it reads;
- the **ladder decoder** is modified Kneser–Ney run down the rungs of the bond ladder;
- the **loss** is one parameter set that is fitted rather than counted: five mixing weights over
  the rungs. With `--dev-frac 0.1` the builder holds out the last tenth of the corpus, fits the
  weights by projected gradient descent on its cross-entropy, prints the loss at every step and
  writes the weights into the header; `ladder()` returns the mixture when they are there
  (194.8 to 193.4 on WikiText-2 validation with the weights cross-fitted over ten folds);
- the **query decode** is a bag read-out: the question is a bag of words, one word (or a
  pair of function words, or nothing) is the hole, the rest is a frame matched as the tightest
  span of one sentence of the model's own, and the answer is the content word the sentence
  places beside it (or on the far side of its copula).  The only word list is the five
  copulas; no question template is in the code and the training file is plain text;
  permuting a question's words cannot change its answer;
- the **reader** is a decoder property, not the file: `lexicon/reader.py` keeps a causal
  n-gram memory of the stream just read (up to 8 words, one absolute discount, bottom rung the
  file's own ladder) plus a recency window, mixed at `--lam` and `--mu`, nothing written to
  the file.  At the 8 000-word vocabulary it takes validation from 110.75 to 83.24; at
  20 000 words from 193.44 to 131.80.

## Quick start

```sh
# 1. train a model on a text file (one streaming pass, no GPU)
python3 -m lexicon.train --corpus data/simplewiki_lead.txt --out data/wiki.lex \
       --mode sentence --vocab 80000 --orders 1 --cap 64

# 2. ask the model file
python3 -m lexicon.ask --model data/wiki.lex "What is the capital of France?" --evidence
#   What is the capital of France? -> paris  (confidence 1.00, 1 sentences read, 227 page reads, 0.034s)
#       [4905] paris ( nicknamed the " city of light " ) is the capital city of france , ...

# 3. word-level perplexity on WikiText-2
python3 -m lexicon.train --corpus data/wt2_train.txt --out data/wt2.lex \
       --mode stream --vocab 20000 --orders 1,2,3,4,5 --cap 100000
python3 tools/eval_wt2.py data/wt2.lex

# 3b. the same with the loss: hold out a tenth, fit the mixing weights, write them into the file
python3 -m lexicon.train --corpus data/wt2_train.txt --out data/wt2_fit.lex \
       --mode stream --vocab 20000 --orders 1,2,3,4,5 --cap 100000 \
       --no-sentences --no-postings --dev-frac 0.1 --loss-iters 80
#   the ten-fold cross-fit that writes the mean weights into data/wt2.lex
python3 tools/fit_loss_folds.py data/wt2_train.txt data/wt2.lex

# 4. the measurements, the tests
python3 tools/eval_qa.py
python3 -m pytest tests/ -q

# 5. the paper (gates the manuscript against eval/, builds the PDF, verifies it)
sh build/build.sh          # or: make paper
```

## Measured

| what | number | file |
| --- | --- | --- |
| WikiText-2 word-level ppl, 20k vocabulary | raw bigram 237.5; ladder K=1 271.3, K=2 205.9, K=3 197.5, K=4 195.9, **K=5 194.8** | `eval/wt2_results.json` |
| the loss, held-out tenth, 5 mixing weights | dev 201.21 → 199.22, valid 201.3 → 199.9 (tables on 90%); ten-fold mean weights: dev 195.45 → 193.88, valid 194.8 → **193.4** | `eval/loss_cv.json`, `eval/wt2_fit_results.json` |
| WT2 model file (compact layout) | **115.7 MB**, 5 610 041 keys (5 134 984 inline, 475 057 wide), 2 455 308 stored cells, 56.4 bytes/token, built in 16.4 s; the all-wide build was 405.1 MB for the same probabilities | `eval/wt2_results.json`, `eval/wt2_wide_results.json` |
| page reads per predicted word (cold cache) | mean **14.8**, median 13, max 40 (all-wide 14.4; narrow-first probe 17.1) | `eval/wt2_results.json` |
| decoder word cache (L=1000, λ=0.20, 3.9 KB of RAM) | valid 193.44 → **158.31**, dev 199.22 → 163.44; file and page reads unchanged | `eval/cache.json` |
| cap sweep (cap 1024/256/64) | ppl 201.3/212.6/233.1, MB 114.9/114.0/112.7, reads 13.7/12.7/10.6 — cap is not the size lever | `eval/wt2_c*_results.json` |
| vocabulary 33 000 | 119.0 MB, ppl 248.8 against 194.8; unknown rate 2.15% → 0.02% — worse | `eval/wt2_v33_results.json` |
| per-order discount scales | unconstrained optimum 136.64 is not a probability measure; constrained best 198.45 from 199.22 — not shipped | `eval/scales.json` |
| eight phrasings, exact/abstained/wrong of 37 | base 37/0/0, 0/37/0, 18/17/2, 27/9/1, 0/36/1, 0/37/0, 1/36/0, 0/37/0; relaxed phrase-hole 37/0/0, 36/1/0, 18/17/2, 30/6/1, 3/33/1, 0/36/1, 1/36/0, 0/37/0 | `eval/qa_paraphrase_results.json`, `eval/qa_paraphrase_span_results.json` |
| raw bigram model | 11.0 MB, 6.6 s, 2.4 reads/word | `eval/wt2_bigram_results.json` |
| Simple Wikipedia model | 184.7 MB, 1 119 239 sentences, 13 742 136 tokens, 80 000 words, built in 31.5 s | `eval/wiki_build.log` |
| 37 capital questions, plain corpus, no question lines | **bag read-out: 35/37 exact, 2 abstain, 0 wrong**, mean 72.5 page reads, max 192, mean 0.0151 s; 0 of 148 permutations differ | `eval/qa_bag.json` |
| ordered read-out (kept as `ask_ordered`) | **37/37 exact**, mean confidence 0.977, mean 51.7 page reads, max 158, mean 0.046 s | `eval/qa_results.json` |
| eight phrasings, bag read-out | 238 exact / 40 abstained / 18 wrong of 296 | `eval/qa_bag.json` |
| three relations not used to design the rule | currency 3/33/1/4 of 37, language 3/32/1 of 36, largest city 9/24/4 of 37 | `eval/qa_bag.json` |
| vocabulary curve, 1k to 33k words | base ppl 23.7, 38.0, 66.5, 110.7, 145.7, 194.8, 248.8; unknown 33.17% to 5.50%; the 33k row matches published modified Kneser–Ney 5-gram 248.7 | `eval/vocab_sweep.json` |
| decoder's reader, nothing written to the file | 8k: dev 108.27 → 82.61, valid 110.75 → **83.24** (paged run 213 879 tokens, 297.1 s, 634.4 MB); 20k: dev 199.22 → 137.50, valid 193.44 → 131.80 | `eval/reader_fit.json`, `eval/reader_fit_v8000.json`, `eval/reader_v8000_paged.log` |
| corpus lever, V=20 000 | 1.0M / 2.05M / 4.0M tokens → 232.3 / 194.8 / 167.0 (ppl ∝ N^-0.24); base 100 needs ~34M tokens, or ~7M with the reader | `eval/wt103_1m_eval.log`, `eval/wt103_4m_eval.log` |
| coverage levers tried and rejected | soft function words 238/40/18 → 136/116/44; soft preposition reads 47.5 → 5 829.7 per query; two-word slot buys no coverage | `eval/_soft.json`, `eval/_prep.json`, `eval/_ph.json` |
| controls with no statement in the corpus | 4/4 abstain; a fifth ("king of Norway") answers "viii" with confidence 1.00 — wrong | `eval/qa_results.json` |
| 50k-vocabulary model of the same corpus | 36/37, Botswana abstains (Gaborone is type rank 50 631) | `eval/wiki50k_qa.log` |
| question-augmented ladder control | 29/29 frames seen in training, 0/8 held out | `eval/qa_augmented.log` |
| B-tree depth | 2 at 1k–10k keys, 3 at 100k–5M keys | `eval/btree_depth.json` |
| counted PPMI+SVD Born decode (30k words) | 58 080.1 vs bigram 443.2; trained rank-64 geometry 348.2 | `eval/geometry_sphere.log`, `prototype/learn_long.log` |
| prices, 24 Dec 2026 15:18 UTC | HDD $36.60/TB, SSD SATA $108.29/TB, SSD NVMe $129.49/TB; the 115.7 MB model is $0.0042 on HDD | `eval/prices.json` |

Honest negatives, reported in the paper: a question outside the corpus's frame family
("Who is the king of Norway?") is answered wrongly with confidence 1.0; the generative ladder
alone answers only questions of a frame seen verbatim in its training text (a control run on a
question-augmented corpus: 29/29 seen questions, 0/8 held-out questions); the Hilbert-space
geometry is a shadow of the count table, not a decoder (counted PPMI+SVD Born decode
58 080.1 ppl; trained rank-64 geometry 348.2 after 6000 steps); and a 50 000-word dictionary
abstains on Botswana because its capital is not in it.  Three levers that did not help
are measured too: the cap (cap 64: 112.7 MB, 233.1 ppl), a larger dictionary (V=33 000:
119.0 MB, 248.8 ppl) and per-order discount scales (constrained best 198.45 from 199.22).
The energy counter-case against
storage offload (Kyung et al., arXiv:2508.06978) stands against the title's wager and is
stated in the paper.

The number below 100 is new and comes with its own honesty: it is an 8 000-word output
vocabulary (13.40% of validation tokens unknown, base ladder 110.7) plus the decoder's
reader (110.75 → 83.24, 634.4 MB of RAM, nothing written to the file).  The ladder itself
is a faithful modified Kneser–Ney 5-gram: at 33 000 words it scores 248.8 against the
published 248.7.  Three levers on the read-out's coverage were tried and rejected: soft
function words (eight phrasings 238 exact → 136), a soft preposition (mean page reads per
query 47.5 → 5 829.7), and a two-word answer slot (no coverage gained).

## Layout

```
paper/        LaTeX source, two columns (main.tex, sec1..sec7, refs.tex, appendix.tex)
output/       hard-drive-all-you-need.pdf
build/        build.sh, check_manuscript.py (gates the numbers against eval/), verify.py
lexicon/      bond.py, text.py, store.py (pager, B-tree, cells), model.py (build, ladder, ask),
              reader.py (the decoder's reader), query.py (the bag read-out), train.py, ask.py
tools/        eval_wt2.py, eval_qa.py, eval_btree.py, make_figures.py, parse_simplewiki.py, make_qa_corpus.py
tests/        pytest: assertions and refusals
prototype/    the experiments behind the negative results (geometry, reranking, smoothing, came
              from the earlier question-template attempts)
research/     source_ledger.md (the dated record of every external claim)
eval/         measured results as JSON and logs; prices.json
data/         corpora and model files (not in git; see the fetch lines in the paper's appendix)
```

## Licence

Apache License 2.0.  See `LICENSE`.
