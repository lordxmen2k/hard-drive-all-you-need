# A Hard Drive Is All You Need; a CPU Is All It Takes — design note

Date: 2026-12-24. Status: approved (title locked by the owner; direction set across this session).

**Title** · A Hard Drive Is All You Need; a CPU Is All It Takes — A Word-Level Language Model Built from a
Dictionary, Its Associations, and a B-Tree

**Author** Gerald Enrique Nelson Mc Kenzie, Tico Internet LLC · 2026 · Apache-2.0
**DOI** 10.5281/zenodo.25613414
**Repo** https://github.com/lordxmen2k/hard-drive-all-you-need

## 1. What the paper claims

A language model can be a data structure stored in a file: a dictionary of words, a
table of associations, and one B-tree. Every emitted word costs a bounded number of
page reads; the number of pages in the file can grow to the size of the drive without
the cost of a word growing. The claim is tested on word-level prediction (perplexity,
against n-gram baselines), on factual questions drawn from the model's own corpus
(exact match, with abstention), and on measured page reads, bytes and seconds per word.

## 2. The model — the Lexicon

### 2.1 The dictionary is a trie

Word forms are entries in a compact trie on pages: a word is the address of its terminal
node; its spelling is never emitted as a token piece. Each entry carries an integer id and
a 64-bit mark.

### 2.2 The mark and the bond (the encoding)

Every word has a mark. A context is coded as a bond: the marks of the last k words, each
rotated by its position and XORed (with an order salt per length). Two properties:
rolling (three bit ops per word) and nested — every shorter context is the same bond with
one term XORed out, so the backoff ladder is derived, not looked up.

### 2.3 Associations are lists; the index is a B-tree

For each bond the store keeps a quorum: a threaded linked list of (word id, weight) cells
across pages, sorted, capped at m, evicted by weight. Bonds are keys of a B-tree on disk,
one node per page, branching factor B; a lookup is ceil(log_B M) page reads. The tree's
key order keeps neighbours one leaf-scan away.

### 2.4 The ladder (the decoding)

Decoding does not score the vocabulary. It descends the B-tree for the longest bond, reads
the quorum, and if the leader's share clears a threshold the word is emitted after one
descent. Otherwise the oldest term is XORed out and the next rung is read; rungs are fused
by an interpolated count rule with weights derived so the whole thing is a proper
distribution. If no rung is decisive the decoder abstains.

### 2.5 The query decode

Questions are not continuations. A question is normalised into the frame it asks —
"What is the capital of France?" → "the capital of France is" — the ladder is run on that
frame, and the answer word is read from the quorum. Below the confidence threshold the
model answers "I don't know". The counterfactual question ("What is the capital of
Spain?") must be answered by the same rule or abstained.

### 2.6 Training — one streaming pass, no GPU

Stream the corpus: for each position, form the bond ladder, increment cells, thread lists
through pages, split B-tree leaves when full, evict the tail past the cap. Integer counts
and quantised weights only. The artefact is one file.

## 3. What is measured

1. Word-level perplexity on WikiText-2 (word vocabulary 20k/30k) against Kneser–Ney
   n-gram baselines built in the same code, and a hash-table model with the same counts.
2. Factoid QA on Simple Wikipedia: a fixed question set, each answer verified present in
   the corpus, scored exact match with an abstention category.
3. Page reads per word, bytes per word, words per second, resident memory.
4. Ablations: bond length k, cap m, threshold tau, ladder depth, order salt.
5. The Hilbert geometry as a negative result: the counted geometry cannot decode (58 061
   ppl) and cannot rerank (0.188 → 0.063); a trained rank-64 geometry reaches 549 against
   the table's 336. The Schmidt spectrum and the residual bound are the geometry's
   legitimate use.

## 4. Prior art to state (survey date 2026-12-24)

N-gram LMs and Kneser–Ney; PPM; KenLM; infini-gram (suffix arrays); kNN-LMs; product-key
memory; HRR/VSA (Plate, Kanerva) and rotary position encoding; quantum-probability IR
(van Rijsbergen); the 2025–26 storage-offload record (FlexInfer, LLM in a flash,
Dual-Blade, LoomKV, SlideFormer) and its energy counter-case (SSD offload energy, 12x).

## 5. What we do not claim

No state of the art in perplexity; no reasoning, paraphrase robustness or multi-hop; the
quantum-inspired formalism is over classical counts; the storage claim is about page reads
and bounded working set, measured on one machine and one class of drive.

## 6. Repository layout

  paper/      LaTeX source (two-column, original paper's look)
  lexicon/    the package: dictionary, marks, bond, store (B-tree, lists), decode, query
  tools/      corpus fetch and clean, eval scripts, figures
  research/   source_ledger.md, research_log.md
  tests/      pytest
  output/     paper PDF
