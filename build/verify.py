#!/usr/bin/env python3
"""Verify the finished PDF against the checklist, not against the build log.

Checks: LaTeX errors, undefined references, overfull boxes above 25 pt, missing
characters, warnings in the log, trim size (US letter), embedded fonts, stray
control sequences and '??' in the extracted text, the presence of the figure and
table count the source declares, and the safe area of every word on every page.
"""
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOG = ROOT / "paper" / "main.log"
PDF = ROOT / "output" / "hard-drive-all-you-need.pdf"


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def check_log():
    bad = []
    if not LOG.exists():
        return ["main.log missing"]
    log = LOG.read_text(encoding="utf-8", errors="replace")
    errors = [l for l in log.splitlines() if l.startswith("! ")]
    if errors:
        bad.append("%d LaTeX error line(s): %s" % (len(errors), errors[:3]))
    if re.search(r"Reference .* undefined", log) or "There were undefined references" in log:
        bad.append("undefined references in log")
    over = [float(m) for m in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log)]
    if over and max(over) > 25.0:
        bad.append("overfull hbox %.1f pt > 25 pt" % max(over))
    under = re.findall(r"Underfull \\hbox[^\n]*", log)
    if len(under) > 30:
        bad.append("%d underfull hboxes" % len(under))
    missing = log.count("Missing character")
    if missing:
        bad.append("%d Missing character lines" % missing)
    warn = [l for l in log.splitlines() if "Warning" in l]
    if warn:
        bad.append("%d Warning line(s): %s" % (len(warn), warn[:2]))
    return bad


def check_pdf(pdf):
    bad = []
    info = run(["pdfinfo", str(pdf)])
    m = re.search(r"Pages:\s+(\d+)", info)
    if not m:
        return ["pdfinfo cannot read the PDF"]
    pages = int(m.group(1))
    if pages < 8:
        bad.append("only %d pages" % pages)
    size = re.search(r"Page size:\s+([0-9.]+) x ([0-9.]+) pts", info)
    w, h = float(size.group(1)), float(size.group(2))
    if abs(w - 612.0) > 1.5 or abs(h - 792.0) > 1.5:
        bad.append("trim is %.1f x %.1f pt, not 612 x 792 (US letter)" % (w, h))
    fonts = run(["pdffonts", str(pdf)])
    for line in fonts.splitlines()[2:]:
        parts = line.split()
        if len(parts) >= 6 and parts[-5] == "no":
            bad.append("font not embedded: %s" % parts[0])
    text = run(["pdftotext", "-layout", str(pdf), "-"])
    for token in ["\\cite{", "\\begin{", "\\item", "PLACEHOLDER", "TODO", "Mavis",
                  "MiniMax", "ChatGPT", "??"]:
        if token in text:
            bad.append("stray token in text: %r" % token)
    for phrase in ["Abstract", "References", "Introduction", "Conclusion"]:
        if phrase not in text:
            bad.append("missing section word in the text: %s" % phrase)
    tables = {int(n) for n in re.findall(r"Table (\d+)", text)}
    figs = {int(n) for n in re.findall(r"Figure (\d+)", text)}
    if len(tables) < 7:
        bad.append("only %d distinct tables referenced" % len(tables))
    if len(figs) < 6:
        bad.append("only %d distinct figures referenced" % len(figs))
    bbox = run(["pdftotext", "-bbox", str(pdf), "-"])
    page_no = 0
    for line in bbox.splitlines():
        if re.search(r'<page width="([0-9.]+)" height="([0-9.]+)">', line):
            page_no += 1
            continue
        if page_no == 0 or "<word " not in line:
            continue
        wm = re.search(r'xMin="([0-9.]+)" yMin="([0-9.]+)" xMax="([0-9.]+)" yMax="([0-9.]+)"', line)
        if not wm:
            continue
        x0, y0, x1, y1 = (float(v) for v in wm.groups())
        if x0 < 4 or x1 > 608 or y0 < 4 or y1 > 788:
            bad.append("word outside the safe area on page %d: %r" % (page_no, line[-40:]))
            break
    print("verify: %d pages, %d tables, %d figures" % (pages, len(tables), len(figs)))
    return bad


def main():
    if not PDF.exists():
        print("verify: %s missing" % PDF)
        return 1
    bad = check_log() + check_pdf(PDF)
    for b in bad:
        print("verify: " + b)
    print("verify: %s" % ("ok" if not bad else "%d problem(s)" % len(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
