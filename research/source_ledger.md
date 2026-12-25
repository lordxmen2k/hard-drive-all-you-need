# Source ledger — A Hard Drive Is All You Need; a CPU Is All It Takes

Survey date: **2026-12-24**.  Every external number or claim in the paper has a row
here.  Status: `verified` = the identifier was fetched and read on the date shown;
`recorded` = carried in the project notes and not re-fetched on 2026-12-24.

## A. Prior art — n-gram language models, smoothing, indices

| id | source | identifier | what it says (as read) | status |
|----|--------|-----------|------------------------|--------|
| A1 | Kneser, Ney (1995), *Improved backing-off for m-gram language modeling*, ICASSP | doi:10.1109/ICASSP.1995.479394 | absolute discounting with continuation counts | recorded |
| A2 | Chen, Goodman (1998), *An empirical study of smoothing techniques for language modeling*, Computer Speech & Language 13(4) | doi:10.1006/csla.1999.0128 | modified Kneser–Ney: three discounts D1,D2,D3 estimated from N1..N4, backoff weight with N3+ | recorded |
| A3 | Heafield (2011), *KenLM: faster and smaller language model queries*, WMT | aclanthology.org/W11-2123 | n-gram models queried from disk; a reference point for word-level n-gram systems | recorded |
| A4 | Liu et al. (2024), *Infini-gram: scaling unbounded n-gram language models to a trillion tokens* | arXiv:2401.17377 | suffix-array n-gram LM over trillion-token corpora; sparse count queries | verified (title, authors) |
| A5 | Merity et al. (2016), *Pointer sentinel mixture models* (WikiText-2 benchmark) | arXiv:1609.07843 | the WikiText-2 word-level train/valid/test split used here | recorded |
| A6 | Chelba et al. (2013), *One Billion Word Benchmark* | arXiv:1312.3005 | word-level perplexity convention (word vocabulary, unknown token) | recorded |
| A7 | Chiu, Rush (2020), *Scaling hidden Markov language models*, EMNLP | arXiv:2011.04700 | Table 1: modified Kneser--Ney 5-gram on WikiText-2, 248.7 validation (234.3 test); AWD-LSTM 68.6 / 65.8 | verified (title, venue and Table 1, 2026-12-25) |

## B. Prior art — associative and vector memory

| id | source | identifier | what it says | status |
|----|--------|-----------|--------------|--------|
| B1 | Kanerva (1993), *Sparse distributed memory and related models*, IEEE TNN 4(2) | doi:10.1109/72.207608 | addresses as bit patterns; reading by Hamming distance; a memory of associations | recorded |
| B2 | Plate (1995), *Holographic reduced representations*, IEEE TNN 6(3) | doi:10.1109/72.377968 | binding by circular convolution, superposition by addition | recorded |
| B3 | Schlegel et al. (2021), *A comparison of vector symbolic architectures* | arXiv:2001.11797 | binding/superposition trade-offs across VSA families | recorded |
| B4 | Khandelwal et al. (2020), *Generalization through memorization: nearest neighbour language models* | arXiv:1911.00172 | a datastore of context→next-word pairs read at query time (kNN-LM) | recorded |
| B5 | Lample et al. (2019), *Large memory layers with product keys* | arXiv:1907.05242 | keys as a product of sub-keys; memory lookup as a two-stage search | recorded |
| B6 | van Rijsbergen (2004), *The geometry of information retrieval* | CUP, ISBN 9780521836966 | the Hilbert-space formalism for retrieval; probability as squared projection | recorded |

## C. The paper whose form this one follows

| id | source | identifier | what it says | status |
|----|--------|-----------|--------------|--------|
| C1 | Vaswani et al. (2017), *Attention is all you need*, NeurIPS | arXiv:1706.03762 | the transformer; also the form and section order this paper follows | verified (structure read) |
| C2 | Alyakin (2025), *"All You Need" is not all you need for a paper title* | arXiv:2512.19700 | the "… is all you need" title meme, counted | verified (title, author, date) |

## D. Storage offload — the 2025–2026 record and its energy counter-case

| id | source | identifier | what it says | status |
|----|--------|-----------|--------------|--------|
| D1 | Alizadeh et al. (2023), *LLM in a flash: efficient LLM inference with limited memory* | arXiv:2312.11514 | weights streamed from flash; windowing and row-column bundling to cut flash reads | verified (title) |
| D2 | *FlexInfer: breaking memory constraint via flexible and efficient offloading for on-device LLM inference* | arXiv:2503.03777 | layer-level offload scheduling with prefetch | verified (title, date 4 Mar 2025) |
| D3 | *Dual-Blade: dual-path NVMe-direct KV-cache offloading for edge LLM inference* | arXiv:2604.26557 | KV cache offloaded to NVMe | verified (title, date 29 Apr 2026) |
| D4 | *LoomKV: lossless KV cache compression from GPU memory to SSD for LLM serving* | arXiv:2611.32954 | KV cache compressed to SSD | verified (title, date 24 Nov 2026) |
| D5 | Kyung et al. (2025), *SSD offloading for LLM mixture-of-experts weights considered harmful in energy efficiency* | arXiv:2508.06978 | per-token energy of SSD offload is about an order of magnitude worse than memory residency; flash energy per bit would need roughly an order of magnitude improvement to close it | verified (title, author, date 9 Aug 2025) |
| D6 | *KVNAND: efficient on-device LLM inference using DRAM-free in-flash computing* | arXiv:2512.03608 | NAND read energy ≈ 4.9 pJ/bit against LPDDR5X ≈ 7 pJ/bit in their table; compute in flash | verified (title) |
| D7 | Chowdhury (2026), *I/O for LLM inference: a survey of storage and memory bottlenecks*, Artificial Intelligence Review 59:231 | doi:10.1007/s10462-026-11651-1 (published 24 Jul 2026) | the survey of the field this paper sits beside; single author (Rajarshi Chowdhury, seen on the publisher page in search) | verified (title, date, DOI, author) |
| D8 | TrendForce press release, 19 Nov 2026, *NAND Flash prices set to decline in 2027…* | trendforce.com/presscenter/news/20261119-13314.html | 1Q27 NAND contract prices −0–5% QoQ; 2027 bit supply +25–30% | verified (title, date) |
| D9 | Singapore EDB, *The AI boom has made memory chips the star of the show* (updated 23 Dec 2026) | edb.gov.sg news-and-insights | memory prices up sharply as capacity is stretched and inventories run low | verified (page, date) |
| D10 | ratiodb.com/ssd, prices as of 24 Dec 2026 15:18 UTC | ratiodb.com/ssd | HDD 3.5" internal $36.60/TB; SSD NVMe $129.49/TB; SSD SATA $108.29/TB; SSD external $119.72/TB | verified (page) |

## E. What was measured in this repository (the numbers the paper quotes)

| id | result | file | date |
|----|--------|------|------|
| E1 | WT2 word-level ppl, 20k vocabulary: raw bigram 237.5; ladder K=1 271.3, K=2 205.9, K=3 197.5, K=4 195.9, K=5 194.8 | eval/wt2_results.json, eval/wt2_bigram_results.json | 2026-12-24 |
| E2 | WT2 model file, compact layout: 115.7 MB, 5 610 041 keys (5 134 984 single-successor keys inline at 12 bytes in a second B-tree, 475 057 wide), 2 455 308 stored cells, 56.4 bytes per training token, built in 16.4 s; the all-wide build was 405.1 MB / 197.4 bytes per token / 7 590 292 cells with the same probabilities | eval/wt2_results.json, eval/wt2_wide_results.json | 2026-12-24 |
| E3 | Cold-cache page reads per predicted word: mean 14.8, median 13, max 40 (400 sampled positions); all-wide build 14.4; narrow-first probe order 17.1 (wide-first shipped) | eval/wt2_results.json | 2026-12-24 |
| E4 | Simple Wikipedia lead corpus: 1 119 239 sentences, 13 742 136 tokens, 80 000-word dictionary | data/_wiki_build.log | 2026-12-24 |
| E5 | Query read-out on 37 capital questions with the plain corpus (no question lines): 37/37 exact; mean 51.7 page reads, max 158; mean 0.046 s per query | eval/qa_results.json | 2026-12-24 |
| E6 | Controls: 4 questions with no statement in the corpus all abstain; one question outside the corpus's frame family ("Who is the king of Norway?") answers wrongly with confidence 1.0 — reported, not hidden | eval/qa_results.json | 2026-12-24 |
| E7 | Ablations: tau 0.3/0.5→37, 0.7/0.9→35; gapmax 0→10, 1→29, 3→36, 5→37; df_max 200…60000→37; function-word cut 0…300→37 | eval/qa_results.json | 2026-12-24 |
| E8 | B-tree depth: 2 at 1k–10k keys, 3 at 100k–5M keys (68 entries per leaf, 341 children per node); cold reads = depth | eval/btree_depth.json | 2026-12-24 |
| E9 | Geometry negative result: rerank top-1 0.188→0.063 as the cosine weight rises; cosine top-50 recall 0.159 | prototype/rerank_check.py | 2026-12-24 |
| E10 | Trained rank-64 geometry (bigram log-bilinear): 626.4 → 348.2 ppl over 6000 steps; the table's 5-gram ladder is 194.8 | prototype/learn_long.log | 2026-12-24 |
| E11 | Counted PPMI+SVD geometry (k=128, 30k vocabulary): smoothed bigram 443.2; Born-only 58 080.1; mixed λ 0.30 820.9, 0.50 597.9, 0.70 492.8, 0.85 450.0, 0.95 437.2 | eval/geometry_sphere.log | 2026-12-24 |
| E12 | Question-augmented ladder control: 29/29 frames seen in its training text, 0/8 held out | eval/qa_augmented.log | 2026-12-24 |
| E13 | V=50 000 model of the same corpus: 149.9 MB, build 30.2 s, 36/37 with Botswana abstaining; Gaborone is type rank 50 631 | eval/wiki50k_build.log, eval/wiki50k_qa.log | 2026-12-24 |
| E14 | Ruled, role-free head-word association table (opening word given any unordered pair of non-function words): 20 971 390 rows, 9 630 521 keys, 19 076 233 cells; 17/37 capitals; Zorgland abstains (out of vocabulary), Norway's king abstains, Atlantis→named; worse than the read-out, not shipped | eval/_assoc_heads.log | 2026-12-24 |
| E15 | The loss (paper Eq. 8): tables on nine tenths (compact 104.9 MB; the all-wide build was 367.8 MB), weights fitted on the held-out tenth and dev 201.21 → 199.22, valid 201.3 → 199.9; ten-fold cross-fit mean dev 195.45 → 193.88, mean weights (0.1571, 0.0168, 0, 0, 0.8261) written into wt2.lex, valid 194.8 → 193.4; fit 6–9 s per fold | eval/loss_cv.json, eval/loss_cv.log, eval/loss_fit.log, eval/wt2_fit_results.json | 2026-12-24 |
| E16 | Decoder word cache: ring buffer of the last L predicted tokens, p = (1−λ) ladder + λ count/L; L=1000, λ=0.20 chosen on the held-out tenth (dev 199.22 → 163.44); valid 193.44 → 158.31; 3.9 KB of RAM; file and page reads unchanged; online measure (the cache is filled as the stream is decoded) | eval/cache.json, eval/cache.log, tools/eval_cache.py | 2026-12-24 |
| E17 | Cap sweep on the compact model (cap 100 000 → 194.8 ppl, 115.7 MB, 14.8 reads; 1 024 → 201.3, 114.9, 13.7; 256 → 212.6, 114.0, 12.7; 64 → 233.1, 112.7, 10.6): the padding of the wide region is ~112 MB whatever the cap, so the cap is a quality knob at fixed size, not a size lever | eval/wt2_c1024_results.json, eval/wt2_c256_results.json, eval/wt2_c64_results.json | 2026-12-24 |
| E18 | Vocabulary V=33 000 on the same corpus: 119.0 MB, 5 823 975 keys, ladder K=5 248.8 against 194.8; unknown rate on valid 2.15% (4 602 tokens, 2 218 types) → 0.02% (44 tokens, 15 types); a larger dictionary is worse by this measure | eval/wt2_v33_results.json | 2026-12-24 |
| E19 | Per-order discount scales: unconstrained coordinate search gives 136.64 at scales (1.0, 1.75, 1.75, 1.75, 1.75) with alpha one-hot on the last rung, invalid (the top rung's D1×1.75 = 1.71, a signed not a probability measure); constrained to s ≤ min(1/D1, 2/D2, 3/D3) = (1.392, 1.165, 1.068, 1.027, 1.026) the best scales (1.05, 1.10, 1, 1, 1) reach 198.45 from 199.22 on the held-out tenth; not shipped | eval/scales.json, eval/scales.log, prototype/scales_fit.py | 2026-12-24 |
| E20 | Eight phrasings of the 37 capitals (exact/abstained/wrong): base read-out 37/0/0, 0/37/0, 18/17/2, 27/9/1, 0/36/1, 0/37/0, 1/36/0, 0/37/0; relaxed phrase-hole read-out 37/0/0, 36/1/0, 18/17/2, 30/6/1, 3/33/1, 0/36/1, 1/36/0, 0/37/0; controls unchanged (4 abstain, Norway → viii share 1.00); the variant that continues past an empty tally (name 18 wrong, bare 13 wrong) rejected | eval/qa_paraphrase_results.json, eval/qa_paraphrase_span_results.json, eval/qa_paraphrase_span_skiptally.log, prototype/ask_span.py | 2026-12-24 |
| E21 | Read-out as a bag (lexicon/query.py): the question's words are a bag; the frame is the bag minus a hole (empty, one word, or a pair of function-band words); the tightest punctuation-free span of one sentence holding the frame decides, with at most 3 other words inside and no content frame word repeated; the answer is the content word outside the span or on the far side of the copula; the most specific frame that matches is read; a tie or a share below one half abstains; no relation, country, question word or question shape in the rule. On data/wiki.lex: 37 capitals 35 exact / 2 abstain / 0 wrong (72.5 page reads, 0.015 s); the eight phrasings 238 / 40 / 18 of 296; four fixed permutations of every question changed no answer (0 of 148); the ordered read-out kept as Lexicon.ask_ordered | eval/qa_bag.json, eval/qa_bag_eval.log, tools/eval_qa_bag.py | 2026-12-24 |
| E22 | Three relations other than capital-of on the same 37 countries, gold written from the facts and never used while the rules were chosen (eval/qa_relations.json): currency 3 exact / 33 abstain / 1 wrong / 4 unknown (gold forint, metical, krone, krona: the file holds the sentence but not the word), official language 3 / 32 / 1 of 36 (Greece → indo-european, read from "an Indo-European language that is the official language of Greece"), largest city 9 / 24 / 4 (Bosnia → tuzla, Cuba → habana, Denmark → inhabitants, Nepal → pokhara); controls 4 of 5 abstain, "Who is the king of Norway?" answers viii from "haakon viii ... is the king of norway" because the slot returns one word, not a two-word name | eval/qa_bag.json | 2026-12-24 |
| E23 | Perplexity against the output vocabulary, same 2 051 910 training tokens, ladder K=5, all 213 880 predicted positions of WT2 valid (base / unknown rate / known-token ppl / with the decoder word cache L=1000 lam=0.20): V=1 000 23.7, 33.17%, 65.4, 22.3; 2 000 38.0, 26.53%, 87.2, 35.3; 4 000 66.5, 19.37%, 122.8, 59.6; 8 000 110.7, 13.40%, 167.1, 95.5; 12 000 145.7, 10.47%, 198.5, 121.7; 20 000 194.8, 7.63%, 239.6, 157.4; 33 000 248.8, 5.50%, 282.5, 192.6 (files 71.3–119.0 MB). The 33 000-word row is the native WikiText-2 vocabulary and matches the published modified Kneser-Ney 5-gram at 248.7 (Chiu & Rush, EMNLP 2020, Table 1), so the 248.8→194.8 fall is 2.1% more tokens lumped into a cheap <unk> (2.8 nats), not a sharper model; that table's KN-5 on the 103M-token WikiText-103, 267 000-word vocabulary, is 145.2 | eval/vocab_sweep.json, eval/vocab_sweep.log, prototype/vocab_sweep.py | 2026-12-25 |
| E24 | The decoder's reader (lexicon/reader.py): a causal n-gram memory of the stream just read (contexts up to 8 words, one absolute discount) whose bottom rung is the file's own ladder, mixed at lam, plus a window of the last L words at mu; nothing is written to the file. Settings fitted on the held-out tenth of the training text. 20 000-word model: dev 199.22→137.50, valid 193.44→131.80 at orders 8, discount 0.75, lam 0.40, mu 0.15, L 1000. 8 000-word model: dev 108.27→82.61, valid 110.75→83.24 at orders 8, discount 0.90, lam 0.45, mu 0.10, L 250 — the under-100 row of E23. Verified end to end through the paged ladder by tools/eval_reader.py | eval/reader_fit.json, eval/reader_fit_v8000.json, eval/reader_v8000_paged.log, prototype/reader_fit.py, tools/eval_reader.py | 2026-12-25 |
| E25 | The corpus lever, V=20 000, K=5, WT2 valid: a ladder on 1.0M / 2.05M / 4.0M tokens of WT103 train scores 232.3 / 194.8 / 167.0, i.e. ppl ~ N^-0.24 (1.0M and 4.0M are prefixes of wikitext-103 wiki.train.tokens, the 2.05M point is WT2 train itself); the build peak is 2.1 GB at 2.05M and 4.0M already needs ~4 GB, so the shipped builder stops there; extrapolating the fit, base 100 at V=20 000 needs ~34M tokens (~1.5 GB file), or ~7M tokens with the reader (E24). The 33 000-word row of E23 does not move: a count model on 2M tokens has no way to a lower number at a fixed vocabulary | eval/wt103_1m_eval.log, eval/wt103_4m_eval.log, tools/eval_ppl.py | 2026-12-25 |
| E26 | Three levers tried against the bag read-out's coverage and rejected (options stay in lexicon/query.py, off by default): soft function words, where any word of the function band may sit in the hole, take the eight phrasings from 238 exact / 40 abstain / 18 wrong to 136 / 116 / 44 and largest city from 9 / 24 / 4 to 0 / 23 / 14; a preposition in the hole raises currency 3→7 exact (wrong 1→3) and largest city 9→5 exact (wrong 4→8) and the mean page reads per query from 47.5 to 5 829.7; a two-word slot (ph=2) leaves coverage where it was and moves three answers into 'contains' (haakon viii for the king of Norway, venezuelan bolivar) | eval/_soft.json, eval/_prep.json, eval/_ph.json, eval/_soft.log, eval/_prep.log, eval/_ph.log, prototype/soft_probe.py, prototype/prep_probe.py, prototype/ph_probe.py | 2026-12-25 |

## F. Data and corpus construction

| id | what | source / file | status |
|----|------|---------------|--------|
| F1 | WikiText-2 word-level train/valid/test | raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/ | recorded |
| F2 | Simple Wikipedia dump (lead paragraphs; 286 687 lines, 69.6 MB, 1 119 239 sentences, 13 742 136 tokens) | dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2, parsed by tools/parse_simplewiki.py into data/simplewiki.txt; the lead file was extracted from it (each line a prefix of the parsed article, capped at 800 characters) by an unscripted step on 2026-12-24; raw dump (362 MB) deleted after parsing | recorded |
| F3 | WikiText-103 train tokens (101 425 658 tokens, 539 MB) | huggingface.co/datasets/recorderlegend1/wikitext103 wikitext-103.tar.zip (the original wikitext-103 archive, 190 MB); extracted wiki.train.tokens only; WT2 train is a subset of this file and its valid/test are WikiText-103's, so no validation article is in it; the two prefix files data/wt103_1m.txt and data/wt103_4m.txt (1 001 830 and 4 003 980 tokens) are byte prefixes of it; the archive was deleted after extraction | recorded |

Notes on the survey (2026-12-24): (i) arXiv:2603.16428 was re-read and is
"An Efficient Heterogeneous Co-Design for Fine-Tuning on a Single GPU" (17 Mar 2026),
not a KV-cache placement memo as earlier noted; it is not cited. (ii) For D2, D3, D4
and D6 the author list was not recorded in the ledger; the paper's bibliography
gives title and date only. (iii) D9 (Singapore EDB) is quoted qualitatively only;
its percentage figures were not re-read.
