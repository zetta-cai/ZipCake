#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export TEXINPUTS=".:./sty/acm//:"
export BSTINPUTS=".:./sty/acm//:"

pdflatex -interaction=nonstopmode paper.tex >/dev/null
bibtex paper >/dev/null
pdflatex -interaction=nonstopmode paper.tex >/dev/null
pdflatex -interaction=nonstopmode paper.tex >/dev/null

rm -f paper.aux paper.bbl paper.blg paper.log paper.out
echo "Built $(pwd)/paper.pdf cleanly."
