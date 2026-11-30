#!/usr/bin/env bash
# Rebuilds "The Codex of Machine Learning" from source.
# Needs: Python 3 with ../requirements.txt + requirements-build.txt, and TeX Live with XeLaTeX
# (packages: tcolorbox, pgfornament, titlesec, titletoc, fancyhdr, imakeidx, enumitem, booktabs, hyperref ...),
# plus the system fonts "Liberation Serif" and "DejaVu Sans Mono".
set -euo pipefail
cd "$(dirname "$0")"

echo "1/5  Fetching the decorative fonts (SIL Open Font License, from github.com/google/fonts)"
mkdir -p ~/.fonts
G=https://raw.githubusercontent.com/google/fonts/main/ofl
fetch() { [ -f ~/.fonts/"$2" ] || curl -sfL -o ~/.fonts/"$2" "$G/$1"; }
fetch imfellenglish/IMFeENrm28P.ttf IMFeENrm28P.ttf
fetch imfellenglish/IMFeENit28P.ttf IMFeENit28P.ttf
fetch imfellenglishsc/IMFeENsc28P.ttf IMFeENsc28P.ttf
fetch cinzeldecorative/CinzelDecorative-Regular.ttf CinzelDecorative-Regular.ttf
fetch cinzeldecorative/CinzelDecorative-Bold.ttf CinzelDecorative-Bold.ttf
fetch cinzeldecorative/CinzelDecorative-Black.ttf CinzelDecorative-Black.ttf
fetch "cinzel/Cinzel%5Bwght%5D.ttf" Cinzel-Variable.ttf
fc-cache -f >/dev/null 2>&1 || true

echo "2/5  Drawing the figures and covers"
for s in figs_part1 figs_part2 figs_part3 figs_part4 covers; do python3 "$s.py"; done

echo "3/5  Running the 16 projects (code tables, outputs, figures)"
python3 projtool.py p01_house p02_cancer p03_iris p04_spam p05_loan p06_digits p07_customers p08_hotspots \
                    p09_pca p10_nn p11_tuning p12_forest p13_ada p14_gb p15_xgb p16_stack

echo "4/5  Preparing chapters"
python3 prep.py

echo "5/5  Typesetting (three passes for contents, links and index)"
for i in 1 2 3; do xelatex -interaction=nonstopmode main.tex > build.log 2>&1 || { tail -40 build.log; exit 1; }; done
echo "Done: book-source/main.pdf"
