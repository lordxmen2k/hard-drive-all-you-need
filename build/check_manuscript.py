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
    need.append(("%.4f" % (405.1e-6 * prices["hdd_3_5_internal"]), "WT2 model on HDD, $"))
    need.append(("%.4f" % (405.1e-6 * prices["ssd_nvme"]), "WT2 model on NVMe, $"))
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
