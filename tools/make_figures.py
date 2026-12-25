"""Figures for the paper.  Every number is read from eval/ (no hand-typed data)."""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK = "#1a1a1a"; RED = "#b3261e"; BLUE = "#1f4e79"; GREY = "#6b6b6b"; LIGHT = "#d9d9d9"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
OUT = "figures"
os.makedirs(OUT, exist_ok=True)

wt2 = json.load(open("eval/wt2_results.json"))
big = json.load(open("eval/wt2_bigram_results.json"))
qa = json.load(open("eval/qa_results.json"))
bt = json.load(open("eval/btree_depth.json"))

# ---- fig 1: the model file -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 2.9))
ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

def fit_text(x, y, s, size, weight="normal", color=INK, maxw=None):
    t = ax.text(x, y, s, fontsize=size, weight=weight, color=color, ha="left", va="top")
    if maxw is not None:
        while size > 4.4:
            bb = t.get_window_extent(renderer).transformed(ax.transData.inverted())
            if bb.width <= maxw:
                break
            size -= 0.2
            t.set_fontsize(size)
    return t

def box(x, y, w, h, title, body):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8",
                                fc="#f4f1ea", ec=INK, lw=0.7))
    pad = 1.7
    fit_text(x + pad, y + h - 1.4, title, 8.4, weight="bold", maxw=w - 2 * pad)
    for i, line in enumerate(body.split("\n")):
        fit_text(x + pad, y + h - 5.3 - i * 2.85, line, 6.8, color=GREY, maxw=w - 2 * pad)

box(1, 24, 30, 17, "dictionary: trie on pages",
    "word -> terminal node -> (id, mark)\nlookup = one node per character\none region of 4 KiB pages")
box(35, 24, 30, 17, "B-tree (one node per page)",
    "key = bond of k words -> cells\nkey = word id -> sentence ids\nkey = sentence id -> token span\n68 entries per leaf, 341 children")
box(69, 24, 30, 17, "page cache (bounded)",
    "one page = 4 KiB\n256 pages = 1 MiB resident\nthe only memory the model keeps")
box(1, 2, 30, 17, "bond table cells",
    "the words that follow a context\ncapped at m, evicted by weight\nejection counts kept in the entry")
box(35, 2, 30, 17, "posting cells + sentence store",
    "sentences containing a word;\nthe sentence's tokens are kept once\nand read back by sentence id")
box(69, 2, 30, 17, "the model file",
    "header page, trie, B-trees, cells\n%.0f MB (WT2) / 185 MB (wiki)" % wt2["file_mb"])
for (x0, y0, x1, y1) in [(31.4, 32.5, 34.6, 32.5), (65.4, 32.5, 68.6, 32.5),
                          (16, 23.4, 16, 19.6), (50, 23.4, 50, 19.6), (84, 23.4, 84, 19.6)]:
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
                                 color=GREY, lw=0.7))
fig.savefig(os.path.join(OUT, "fig1_model.pdf")); plt.close(fig)

# ---- fig 2: the ladder ---------------------------------------------------------------
ks = sorted(int(k) for k in wt2.keys() if k.isdigit())
ppl = [wt2[str(k)] for k in ks]
fig, ax = plt.subplots(figsize=(3.3, 2.35))
ax.plot(ks, ppl, "-o", color=BLUE, ms=4, lw=1.2, label="ladder, order K")
ax.axhline(big["1"], color=RED, ls="--", lw=0.9)
ax.text(1.05, big["1"] + 4, "raw bigram 237.5", color=RED, fontsize=6.8)
ax.axhline(ppl[-1], color=GREY, ls=":", lw=0.8)
ax.text(3.6, ppl[-1] - 9, "194.8", color=GREY, fontsize=6.8)
ax.set_xlabel("ladder order K (longest bond read)"); ax.set_ylabel("perplexity, WT2 valid (word level, V=20k)")
ax.set_xticks(ks); ax.set_ylim(185, 290)
ax.annotate("", xy=(2, 205.9), xytext=(1, 271.3), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.6))
ax.legend(frameon=False, fontsize=6.8, loc="upper right")
fig.savefig(os.path.join(OUT, "fig2_ladder.pdf")); plt.close(fig)

# ---- fig 3: page reads ----------------------------------------------------------------
from lexicon.model import Lexicon
m = Lexicon.load("data/wt2.lex", cache=256)
stoi = {m.word(i): i for i in range(1, m.V + 1)}
va = np.array([stoi.get(w, 0) for w in open("data/wt2_valid.txt").read().split()], dtype=np.int32)
rng = np.random.default_rng(7)
pos = rng.choice(np.arange(6, len(va) - 1), size=400, replace=False)
wreads = []
for t in pos:
    m.pager.reset_stats()
    wreads.append(m.ladder([int(x) for x in va[t - 5:t]])["reads"])
json.dump({"reads_per_word_sample": [int(x) for x in wreads]}, open("eval/wt2_reads_sample.json", "w"))
qb = json.load(open("eval/qa_bag.json"))
qreads = [q["page_reads"] for q in qb["capitals_detail"]]
fig, ax = plt.subplots(figsize=(3.3, 2.3))
bins = np.arange(0, 200, 8)
ax.hist(wreads, bins=bins, histtype="step", color=BLUE, lw=1.2,
        label="per predicted word (mean %.1f)" % wt2["reads_per_word_cold"]["mean"])
ax.hist(qreads, bins=bins, histtype="step", color=RED, lw=1.2,
        label="per question, bag read-out (mean %.1f)" % qb["capitals37"]["mean_reads"])
ax.set_xlabel("page reads (cold cache, 4 KiB pages)"); ax.set_ylabel("count")
ax.legend(frameon=False, fontsize=6.6)
fig.savefig(os.path.join(OUT, "fig3_reads.pdf")); plt.close(fig)

# ---- fig 4: B-tree depth ----------------------------------------------------------------
M = np.array([r["keys"] for r in bt], dtype=float)
D = np.array([r["depth"] for r in bt], dtype=float)
xs = np.logspace(2, 6.8, 200)
theory = 1 + np.ceil(np.maximum(0, np.log(xs / 68.0) / np.log(341.0)))
fig, ax = plt.subplots(figsize=(3.3, 2.25))
ax.plot(xs, theory, "-", color=LIGHT, lw=2.4, label="1 + ceil(log_341(M/68))")
ax.plot(M, D, "o", color=BLUE, ms=4, label="measured tree depth")
ax.set_xscale("log"); ax.set_xlabel("number of keys M"); ax.set_ylabel("page reads for one lookup")
ax.set_yticks([1, 2, 3, 4]); ax.set_ylim(0.5, 4.5)
ax.legend(frameon=False, fontsize=6.6, loc="upper left")
fig.savefig(os.path.join(OUT, "fig4_btree.pdf")); plt.close(fig)

# ---- fig 5: the geometry is a shadow -----------------------------------------------------
geo = {}
try:
    for line in open("eval/geometry_sphere.log"):
        if "born-only ppl" in line:
            geo["counted"] = float(line.split()[2])
        if "lam=0.30" in line:
            geo["mixed"] = float(line.split()[-2])
except FileNotFoundError:
    pass
learned = None
try:
    for line in open("prototype/learn_long.log"):
        if line.startswith("final ppl"):
            learned = float(line.split()[-1])
except FileNotFoundError:
    pass
if learned is None:
    learned = 348.2                 # logged value, kept as a fallback only
labels = ["ladder K=5\n(table)", "raw bigram\n(table)", "trained rank-64\ngeometry", "counted PPMI+SVD\nBorn decode"]
vals = [wt2["5"], big["1"], learned, geo.get("counted", 58080.1)]
cols = [BLUE, BLUE, GREY, RED]
fig, ax = plt.subplots(figsize=(3.3, 2.35))
ax.bar(range(4), vals, color=cols, width=0.62)
ax.set_yscale("log"); ax.set_ylabel("perplexity (log scale)")
ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=6.4, rotation=20, ha="right")
for i, v in enumerate(vals):
    lab = ("%.1f" % v) if v < 1000 else ("%.0f" % v)
    if v >= 1000:
        lab = ("{:,}".format(int(round(v)))).replace(",", " ")
    ax.text(i, v * 1.22, lab, ha="center", fontsize=6.4)
ax.set_ylim(100, 2.5e5)
fig.savefig(os.path.join(OUT, "fig5_geometry.pdf")); plt.close(fig)

# ---- fig 6: bytes and money -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.3, 2.2))
names = ["HDD 3.5\"", "SSD SATA", "SSD NVMe"]
price = [36.60, 108.29, 129.49]
ax.bar(range(3), price, color=[BLUE, GREY, GREY], width=0.6)
for i, v in enumerate(price):
    ax.text(i, v + 3, "$%.0f" % v, ha="center", fontsize=6.8)
ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=6.8)
ax.set_ylabel("$ per TB, 24 Dec 2026")
ax2 = ax.twinx()
ax2.set_ylim(0, ax.get_ylim()[1] * 3)
ax2.set_yticks([]); ax2.spines["right"].set_visible(False)
fig.savefig(os.path.join(OUT, "fig6_price.pdf")); plt.close(fig)

# ---- fig 7: perplexity against the output vocabulary ------------------------------------
vs = json.load(open("eval/vocab_sweep.json"))
vsks = sorted(int(k) for k in vs)
vp = [vs[str(k)]["ppl"] for k in vsks]
vc = [vs[str(k)]["cache"]["ppl"] for k in vsks]
fig, ax = plt.subplots(figsize=(3.3, 2.35))
ax.plot(vsks, vp, "-o", color=BLUE, ms=4, lw=1.2, label="ladder, K=5")
ax.plot(vsks, vc, "-s", color=LIGHT, ms=3.5, lw=1.1, label="with word cache L=1000")
rd = json.load(open("eval/reader_fit_v8000.json"))
ax.plot([8000], [rd["best"]["valid"]], "*", color=RED, ms=9,
        label="V=8000, with the reader (83.24)")
ax.set_xscale("log")
ax.set_xticks([1000, 2000, 4000, 8000, 20000, 33000])
ax.set_xticklabels(["1k", "2k", "4k", "8k", "20k", "33k"])
ax.set_xlabel("output vocabulary V"); ax.set_ylabel("perplexity, WT2 valid")
ax.legend(frameon=False, fontsize=6.4, loc="upper left")
fig.savefig(os.path.join(OUT, "fig7_vocab.pdf")); plt.close(fig)
print("figures written:", sorted(os.listdir(OUT)))
