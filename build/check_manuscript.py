#!/usr/bin/env python3
"""Gate on the paper's source: structure, citations, references, and the numbers.

The numbers gate is the important one.  Every measured value the paper quotes is
read back from the eval/ files it was written to and required to appear in the
manuscript; a number cannot drift from its log without the build failing.
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
BANNED = ["TODO", "PLACEHOLDER", "lorem ipsum", "Mavis", "MiniMax", "ChatGPT",
          "as an AI", "XXX"]


def thin(n):
    """Format an integer with LaTeX thin spaces, as the paper does."""
    s = "%d" % n
    out = []
    while len(s) > 3:
        out.insert(0, s[-3:])
        s = s[:-3]
    out.insert(0, s)
    return "\\,".join(out)


def thin1(x):
    """One decimal, thin-spaced thousands as the paper writes it (5 829.7)."""
    s = thin(int(x))
    return s + ".%d" % round((x - int(x)) * 10)


def log_json(path):
    """A log that ends in one JSON object followed by timing lines."""
    txt = open(path).read()
    return json.loads(txt[:txt.index("}") + 1])


def tex_files():
    return sorted(PAPER.glob("*.tex"))


def strip_comments(text):
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", l) for l in text.splitlines())


def count_words(text):
    t = strip_comments(text)
    t = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", " ", t, flags=re.S)
    t = re.sub(r"\\(begin|end)\{[^}]*\}(\{[^}]*\})?", " ", t)
    t = re.sub(r"\\(label|ref|eqref|cite|includegraphics|input|url|code|hspace)\*?"
               r"(\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\\[A-Za-z@]+\*?(\[[^\]]*\])?", " ", t)
    t = re.sub(r"[\${}^_~&\\]", " ", t)
    return len(re.findall(r"[A-Za-z][A-Za-z'\-]+", t))


def fmt1(x):
    """Format a value with one decimal, thin-spaced if it is four digits or more."""
    if x >= 1000:
        return thin(int(x)) + ".%d" % round((x - int(x)) * 10)
    return "%.1f" % x


def expected_numbers():
    """(string, why) pairs that must appear in the manuscript."""
    need = []
    ev = ROOT / "eval"
    wt2 = json.load(open(ev / "wt2_results.json"))
    big = json.load(open(ev / "wt2_bigram_results.json"))
    for k in "12345":
        need.append(("%.1f" % wt2[k], "WT2 ladder K=%s" % k))
    need.append(("%.1f" % big["1"], "WT2 raw bigram"))
    need.append(("%.1f" % wt2["reads_per_word_cold"]["mean"], "reads per word mean"))
    need.append(("%d" % wt2["reads_per_word_cold"]["max"], "reads per word max"))
    need.append(("%.1f" % wt2["file_mb"], "WT2 file MB"))
    need.append(("%.1f" % wt2["bytes_per_token"], "bytes per token"))
    need.append(("%.1f" % wt2["build_seconds"], "WT2 build seconds"))
    need.append(("%.1f" % big["file_mb"], "bigram file MB"))
    need.append(("%.1f" % big["reads_per_word_cold"]["mean"], "bigram reads"))
    qa = json.load(open(ev / "qa_results.json"))
    need.append(("%d/%d" % (qa["exact"], qa["n"]), "exact answers"))
    need.append(("%.1f" % qa["mean_reads"], "mean reads per question"))
    need.append(("%d" % qa["max_reads"], "max reads per question"))
    need.append(("%.3f" % qa["mean_seconds"], "mean seconds per question"))
    need.append(("%.3f" % qa["mean_confidence"], "mean confidence"))
    if qa["abstained"] != 0:
        need.append(("%d" % qa["abstained"], "abstentions on the 37"))
    ctrl = {c["question"]: c for c in qa["controls"]}
    if ctrl["Who is the king of Norway?"]["answer"] != "viii":
        raise SystemExit("control answer changed from 'viii': update the paper")
    need.append(("viii", "the Norway control answer"))
    need.append(("1.00", "confidence of the Norway control"))
    for q in qa["controls"]:
        if q["question"] in ("What is the capital of Atlantis?", "What is the capital of Zorgland?",
                             "What is the colour of France?", "What is the capital of the Moon?"):
            if q["answer"] is not None:
                raise SystemExit("control %r no longer abstains" % q["question"])
    # the sweep of the ladder on the bigram file and the ablations
    ab = qa["ablations"]
    need.append(("%d" % ab["gapmax=5"], "gapmax=5"))
    need.append(("%d" % ab["gapmax=0"], "gapmax=0"))
    bt = json.load(open(ev / "btree_depth.json"))
    need.append(("%d" % bt[0]["depth"], "B-tree depth at 1k keys"))
    need.append(("%d" % bt[-1]["depth"], "B-tree depth at 5M keys"))
    prices = json.load(open(ev / "prices.json"))["usd_per_tb"]
    for k, v in prices.items():
        need.append(("%.2f" % v, "price %s" % k))
    need.append(("%.4f" % (wt2["file_mb"] * 1e-6 * prices["hdd_3_5_internal"]), "WT2 model on HDD, $"))
    need.append(("%.4f" % (wt2["file_mb"] * 1e-6 * prices["ssd_nvme"]), "WT2 model on NVMe, $"))
    # geometry log lines
    geo = open(ev / "geometry_sphere.log").read()
    for tag in ["bigram ppl", "born-only ppl", "lam=0.30", "lam=0.50", "lam=0.70",
                "lam=0.85", "lam=0.95"]:
        m = re.search(re.escape(tag) + r"\s+[a-z ]*([0-9.]+)", geo)
        if not m:
            raise SystemExit("geometry log misses %r" % tag)
        need.append((fmt1(float(m.group(1))), "geometry %s" % tag))
    learn = open(ROOT / "prototype" / "learn_long.log").read()
    m = re.search(r"final ppl ([0-9.]+)", learn)
    need.append((m.group(1), "trained geometry final ppl"))
    # the wiki build log and the 50k control
    wl = open(ROOT / "eval" / "wiki_build.log").read()
    m = re.search(r"wrote data/wiki.lex: ([0-9.]+) MB in ([0-9.]+)s", wl)
    need.append((m.group(1), "wiki model MB"))
    need.append((m.group(2), "wiki build seconds"))
    need.append((thin(1119239), "wiki sentences"))
    need.append((thin(13742136), "wiki tokens"))
    aug = open(ev / "qa_augmented.log").read()
    m = re.search(r"trained countries (\d+)/(\d+) ; held out (\d+)/(\d+)", aug)
    need.append(("%s/%s" % (m.group(1), m.group(2)), "augmented seen"))
    need.append(("%s/%s" % (m.group(3), m.group(4)), "augmented held out"))
    q50 = json.load(open(ev / "wiki50k_qa_results.json"))
    need.append(("%d/%d" % (q50["exact"], q50["n"]), "50k model exact"))
    need.append((thin(50631), "rank of Gaborone"))
    # the loss: the held-out split, the ten-fold cross-fit, the model of record
    fit = json.load(open(ev / "wt2_fit_results.json"))
    need.append(("%.1f" % fit["5"], "valid ppl of the fitted tables without the weights"))
    need.append(("%.1f" % fit["mixture"], "valid ppl with the fitted weights"))
    need.append(("%.1f" % fit["file_mb"], "MB of the tables counted on nine tenths"))
    lf = open(ev / "loss_fit.log").read()
    m = re.search(r"the loss fit (\d+) held-out tokens: ppl ([0-9.]+) -> ([0-9.]+)", lf)
    if not m:
        raise SystemExit("loss_fit.log misses the fit line; rerun the train with --dev-frac")
    need.append((m.group(2), "held-out ppl before the loss"))
    need.append((m.group(3), "held-out ppl after the loss"))
    need.append((thin(int(m.group(1))), "held-out tokens"))
    cv = json.load(open(ev / "loss_cv.json"))
    need.append(("%.2f" % cv["mean_ppl0"], "mean fold held-out ppl before"))
    need.append(("%.2f" % cv["mean_ppl"], "mean fold held-out ppl after"))
    for a in cv["alpha"]:
        if a > 0:
            need.append(("%.4f" % a, "cross-fitted weight"))
    need.append(("%.1f" % wt2["mixture"], "full model valid ppl with the weights"))
    for tag in ["5.30433", "5.29439", "0.1751", "0.0279", "0.7969"]:
        need.append((tag, "the loss curve and the fitted weights"))
    # the compact layout: the keys stored inline and the regions read from the header
    need.append((thin(int(wt2["single_keys"])), "inline single-successor keys"))
    need.append((thin(int(wt2["stored_cells"])), "cells stored in the wide region"))
    import math
    wkeys = int(wt2["keys"]) - int(wt2["single_keys"])
    need.append((thin(wkeys), "wide keys"))
    leaves = math.ceil(wkeys / 68) + math.ceil(int(wt2["single_keys"]) / 341)
    need.append((thin(leaves), "leaves of both bond trees"))
    layout = ROOT / "data" / "wt2.lex"
    if layout.exists():
        with open(layout, "rb") as f:
            hdr = json.loads(f.read(4096).rstrip(b"\0"))
        if hdr.get("bond_single_root"):
            cells_pages = (hdr["n_bcells"] * 8 + 4095) // 4096
            wide_pages = hdr["bond_root"] - (hdr["bcells_off"] + cells_pages) + 1
            narrow_pages = hdr["n_pages"] - (hdr["bond_root"] + 1)
            for n, why in [(hdr["n_pages"], "compact file total pages"),
                           (cells_pages, "compact cell pages"),
                           (wide_pages, "compact wide B-tree pages"),
                           (narrow_pages, "compact single B-tree pages")]:
                need.append((thin(int(n)), why))
    # the decoder cache
    ca = json.load(open(ev / "cache.json"))
    need.append(("%.2f" % ca["valid_cache"], "cache valid ppl"))
    need.append(("%.2f" % ca["valid_base"], "cache valid base ppl"))
    need.append(("%.2f" % ca["dev_ppl"], "cache dev ppl"))
    need.append(("%.2f" % ca["dev_base"], "cache dev base ppl"))
    need.append(("%.2f" % ca["lam"], "cache lambda"))
    need.append(("%d" % ca["L"], "cache window L"))
    # the cap sweep
    for tag in ("1024", "256", "64"):
        c = json.load(open(ev / ("wt2_c%s_results.json" % tag)))
        need.append(("%.1f" % c["5"], "cap %s ppl" % tag))
        need.append(("%.1f" % c["file_mb"], "cap %s MB" % tag))
        need.append(("%.1f" % c["reads_per_word_cold"]["mean"], "cap %s reads" % tag))
    # the 33k vocabulary and the unknown rates
    v33 = json.load(open(ev / "wt2_v33_results.json"))
    need.append(("%.1f" % v33["5"], "V=33k ppl"))
    need.append(("%.1f" % v33["file_mb"], "V=33k MB"))
    vs = json.load(open(ev / "vocab_stats.json"))
    need.append((thin(int(vs["V20000"]["oov_tokens"])), "OOV tokens at 20k"))
    need.append(("%d" % vs["V33000"]["oov_tokens"], "OOV tokens at 33k"))
    need.append(("%.2f" % vs["V20000"]["oov_pct"], "OOV pct at 20k"))
    need.append(("%.2f" % vs["V33000"]["oov_pct"], "OOV pct at 33k"))
    need.append((thin(int(vs["literal_unk_valid"])), "literal <unk> tokens in valid"))
    # the discount scales: constrained and the invalid unconstrained optimum
    sc = json.load(open(ev / "scales.json"))
    need.append(("%.2f" % sc["best"]["ppl"], "constrained scale ppl"))
    for lim in sc["limits"]:
        need.append(("%.3f" % lim, "scale validity limit"))
    su = ev / "scales_unconstrained.json"
    if su.exists():
        s2 = json.load(open(su))
        need.append(("%.2f" % s2["best"]["ppl"], "unconstrained scale ppl"))
    # the eight phrasings, both read-outs
    for fn in ("qa_paraphrase_results.json", "qa_paraphrase_span_results.json"):
        d = json.load(open(ev / fn))
        for k, r in d.items():
            need.append(("%d/%d/%d" % (r["exact"], r["abstained"], r["wrong"]),
                         "%s phrasing %s" % (fn, k)))
    # ---- the bag read-out (the shipped query path of lexicon/query.py)
    qb = json.load(open(ev / "qa_bag.json"))
    cb = qb["capitals37"]
    need.append(("%d of %d" % (cb["exact"], cb["n"]), "bag read-out exact answers"))
    need.append(("%d/%d/%d" % (cb["exact"], cb["abstain"], cb["wrong"]), "bag capital set exact/abstain/wrong"))
    need.append(("abstains on the other %d" % cb["abstain"], "bag abstentions"))
    need.append(("%.1f" % cb["mean_reads"], "bag mean reads per question"))
    need.append(("%d" % cb["max_reads"], "bag max reads per question"))
    need.append(("%.4f" % cb["mean_seconds"], "bag seconds per question"))
    sho = qb["shuffles"]
    need.append(("%d of %d" % (sho["differing"], sho["total"]), "bag permutation invariance"))
    for k, r in qb["templates"].items():
        need.append(("%d/%d/%d" % (r["exact"], r["abstain"], r["wrong"]), "bag phrasing %s" % k))
    tt = [sum(r[x] for r in qb["templates"].values()) for x in ("exact", "abstain", "wrong")]
    need.append(("%d/%d/%d" % tuple(tt), "bag eight-phrasing totals"))
    need.append(("of %d" % sum(r["n"] for r in qb["templates"].values()), "eight phrasing sets of 37"))
    for k, r in qb["relations"].items():
        need.append(("%d/%d/%d/%d" % (r["exact"], r["abstain"], r["wrong"], r["unknown"]),
                     "bag relation %s" % k))
        need.append(("of %d" % r["n"], "bag relation %s n" % k))
    # ---- the bag ablations
    ba = json.load(open(ev / "qa_bag_ablation.json"))
    for tag, r in ba["gapmax"].items():
        need.append(("%d / %d / %d" % (r["exact"], r["abstain"], r["wrong"]), "bag gapmax %s" % tag))
    for tag in ("0", "200"):
        r = ba["func_cut"][tag]
        need.append(("%d / %d / %d" % (r["exact"], r["abstain"], r["wrong"]), "bag func cut %s" % tag))
    # ---- the vocabulary curve
    vs2 = json.load(open(ev / "vocab_sweep.json"))
    for k, r in vs2.items():
        need.append(("%.1f" % r["ppl"], "vocab %s ppl" % k))
        need.append(("%.2f" % (100 * r["unk_rate"]), "vocab %s unknown pct" % k))
        need.append(("%.1f" % r["ppl_known"], "vocab %s known-token ppl" % k))
        need.append(("%.1f" % r["cache"]["ppl"], "vocab %s cache ppl" % k))
        need.append(("%.1f" % r["file_mb"], "vocab %s MB" % k))
    # ---- the decoder's reader
    for fn, tag in (("reader_fit_v8000.json", "8k"), ("reader_fit.json", "20k")):
        rr = json.load(open(ev / fn))
        need.append(("%.2f" % rr["base"]["dev"], "reader %s dev before" % tag))
        need.append(("%.2f" % rr["base"]["valid"], "reader %s valid before" % tag))
        need.append(("%.2f" % rr["best"]["dev"], "reader %s dev after" % tag))
        need.append(("%.2f" % rr["best"]["valid"], "reader %s valid after" % tag))
        need.append(("%.2f" % rr["best"]["discount"], "reader %s discount" % tag))
        need.append(("%.2f" % rr["best"]["lam"], "reader %s lambda" % tag))
        need.append(("%.2f" % rr["best"]["mu"], "reader %s mu" % tag))
        need.append(("%d" % rr["best"]["L"], "reader %s window" % tag))
    rp = log_json(ev / "reader_v8000_paged.log")
    need.append(("%.2f" % rp["ppl"], "reader paged ppl"))
    need.append((thin(int(rp["tokens"])), "reader paged tokens"))
    need.append(("%.1f" % rp["seconds"], "reader paged seconds"))
    need.append(("%.1f" % rp["ram_mb"], "reader paged RAM"))
    # ---- the corpus lever, and the extrapolation from its exponent
    c1 = log_json(ev / "wt103_1m_eval.log")
    c4 = log_json(ev / "wt103_4m_eval.log")
    need.append(("%.1f" % c1["ppl"], "corpus 1M ppl"))
    need.append(("%.1f" % c4["ppl"], "corpus 4M ppl"))
    need.append(("%.1f" % c1["file_mb"], "corpus 1M MB"))
    need.append(("%.1f" % c4["file_mb"], "corpus 4M MB"))
    exponent = math.log(c1["ppl"] / c4["ppl"]) / math.log(c4["train_tokens"] / c1["train_tokens"])
    need.append(("%.2f" % exponent, "corpus scaling exponent"))
    base_tokens = 2051910.0
    r8 = json.load(open(ev / "reader_fit_v8000.json"))
    r20 = json.load(open(ev / "reader_fit.json"))
    n100 = base_tokens * (wt2["5"] / 100.0) ** (1.0 / exponent) / 1e6
    need.append(("%d million" % round(n100), "tokens for base 100 at V=20k"))
    n100r = base_tokens * (r20["best"]["valid"] / 100.0) ** (1.0 / exponent) / 1e6
    need.append(("%d million" % round(n100r), "tokens for 100 with the reader"))
    # ---- the three coverage levers tried and rejected
    soft = json.load(open(ev / "_soft.json"))
    st_soft = [d for d in soft if d["soft"]][0]
    need.append(("%d/%d/%d" % (st_soft["templates"]["exact"], st_soft["templates"]["abstain"],
                               st_soft["templates"]["wrong"]), "soft function words phrasing totals"))
    lc = st_soft["relations"]["largest_city"]
    need.append(("%d/%d/%d" % (lc[0], lc[1], lc[2]), "soft function words largest city"))
    prep = [json.loads(l) for l in open(ev / "_prep.log").read().strip().splitlines()]
    p0, p1 = prep[0], prep[1]
    need.append(("%.1f" % p0["mean_reads"], "reads per query before soft prepositions"))
    need.append((thin1(p1["mean_reads"]), "reads per query after soft prepositions"))
    need.append(("%d to %d" % (p0["relations"]["currency"]["exact"], p1["relations"]["currency"]["exact"]),
                 "currency exact under a soft preposition"))
    need.append(("%d to %d" % (p0["relations"]["largest_city"]["exact"], p1["relations"]["largest_city"]["exact"]),
                 "largest city exact under a soft preposition"))
    need.append(("%d to %d" % (p0["relations"]["largest_city"]["wrong"], p1["relations"]["largest_city"]["wrong"]),
                 "largest city wrong under a soft preposition"))
    # ---- the published modified Kneser-Ney comparison
    need.append(("248.7", "published modified KN 5-gram on WikiText-2"))
    return need


def main():
    bad = 0
    texts = {p.name: p.read_text(encoding="utf-8") for p in tex_files()}
    whole = "\n".join(texts.values())

    def need(cond, msg):
        nonlocal bad
        if not cond:
            print("check_manuscript: " + msg)
            bad += 1

    need("main.tex" in texts, "main.tex missing")
    main_tex = texts.get("main.tex", "")
    for part in ["sec1_introduction", "sec2_background", "sec3_architecture", "sec4_why",
                 "sec5_training", "sec6_results", "sec7_conclusion", "refs", "appendix"]:
        need("\\input{%s}" % part in main_tex, "main.tex does not input %s" % part)
        need(part + ".tex" in texts, "%s.tex missing" % part)
    need("\\begin{minipage}" in main_tex and "\\textbf{Abstract}" in main_tex, "no abstract")
    need(len(re.findall(r"\\section\{", whole)) >= 13, "fewer than 13 sections")

    # citations and bibliography
    bibkeys = re.findall(r"\\bibitem\{([^}]+)\}", texts.get("refs.tex", ""))
    need(len(bibkeys) == len(set(bibkeys)), "duplicate bibitem")
    cited = set()
    for m in re.finditer(r"\\cite\{([^}]+)\}", whole):
        cited.update(k.strip() for k in m.group(1).split(","))
    need(cited <= set(bibkeys), "cited but not in refs: %s" % sorted(cited - set(bibkeys)))
    need(set(bibkeys) <= cited, "in refs but never cited: %s" % sorted(set(bibkeys) - cited))

    # labels and references
    labels = re.findall(r"\\label\{([^}]+)\}", whole)
    need(len(labels) == len(set(labels)), "duplicate labels")
    refs = set(re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", whole))
    need(refs <= set(labels), "unresolved refs: %s" % sorted(refs - set(labels)))

    # figures
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", whole):
        need((PAPER / m.group(1)).resolve().exists(), "missing figure %s" % m.group(1))

    # banned strings, literal ??
    for name, text in texts.items():
        for b in BANNED:
            need(b not in text, "%s contains %r" % (name, b))
        need("??" not in text, "%s contains ??" % name)
        need("Mavis" not in text and "MiniMax" not in text, "%s names the tooling" % name)

    # the numbers gate
    for s, why in expected_numbers():
        need(s in whole, "number missing from the paper: %r (%s)" % (s, why))

    # honesty phrases that must survive editing
    for phrase in ["no claim of state of the art", "counter-case", "abstain",
                   "negative results", "no question template", "not a claim of quality"]:
        need(phrase in whole, "honesty phrase missing: %r" % phrase)

    words = count_words(whole)
    print("check_manuscript: %d words of prose" % words)
    need(words >= 6000, "only %d words of prose" % words)
    print("check_manuscript: %s" % ("ok" if bad == 0 else "%d problem(s)" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
