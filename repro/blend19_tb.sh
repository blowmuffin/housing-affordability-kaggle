#!/usr/bin/env bash
# Builds subs/blend19_tb.csv from oof/*.npy (run from the repository root, Git Bash / Linux).
# Member spec 'a+b+c|d+...' = blend weights from the OOFs of a,b,c; test prediction averaged over a,b,c,d,...
set -e
PY=${PY:-python}
tb(){ s=""; for i in 10 11 12 13 14 15 16 17 18 19; do s="$s+$1_tb$i"; done; echo "${s#+}"; }
m(){ echo "$1$2_nf10+$1$2_nf10_fs1+$1$2_nf10_fs2|$(tb $1)"; }
cd "$(dirname "$0")/../src"
$PY -W ignore blend.py "${1:-blend19_tb}" --split \
  "$(m l_xs_bl '')" "$(m n_e250 _eb)" "$(m n_emb250 _eb)" "$(m n_w128e250 _eb)" \
  "$(m n_w64nd _eb)" "$(m n_lab250 _eb)" "$(m t_free '')"
