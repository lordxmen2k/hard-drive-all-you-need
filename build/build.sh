#!/bin/sh
# Build "A Hard Drive Is All You Need" from the pinned sources.
#
#   sh build/build.sh      gates -> three LaTeX passes -> verify, PDF in output/
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

SOURCE_DATE_EPOCH=1798070400
FORCE_SOURCE_DATE=1
export SOURCE_DATE_EPOCH FORCE_SOURCE_DATE

echo "== 1. gates on the manuscript"
python3 build/check_manuscript.py

echo "== 2. the paper, three passes"
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex > _main.stdout 2>&1
pdflatex -interaction=nonstopmode -halt-on-error main.tex > _main.stdout 2>&1
pdflatex -interaction=nonstopmode -halt-on-error main.tex > _main.stdout 2>&1
cd "$ROOT"

mkdir -p output
cp paper/main.pdf output/hard-drive-all-you-need.pdf

echo "== 3. verify the finished PDF"
python3 build/verify.py
