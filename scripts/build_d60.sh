#!/bin/bash
# D-60: build_d60.sh std|nowd : the five libraries of one version, their validation, and with std the figures of the article
set -e
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1; PY=${PYTHON:-python}; I=${DESI_RSP_STORAGE:-.}/data/interim; R=reports/39_two_stage_d60
v=""; [ "$1" = nowd ] && v=_nowd; L=d60ts${v#_}; mkdir -p $R; C="--manifest data/interim/desi_dr1_bins_d60$v.parquet --candidates data/interim/desi_dr1_candidates_d60.parquet"
$PY scripts/build_gap5.py $C --spectra $I/bins_d60_spectra --cache $I/two_stage_d60${v}_stage1.npz --out-dir data/processed/two_stage_d60$v --report-dir $R/build$v --label $L --workers 3 --fixes
$PY scripts/validate_two_stage.py --lib-dir data/processed/two_stage_d60$v --label $L $C --out $R/validation$v > $R/validation$v.log 2>&1
[ -z "$v" ] && $PY -I scripts/paper_figures.py --lib-dir data/processed/two_stage_d60 --label d60ts --candidates data/interim/desi_dr1_candidates_d60.parquet --out $R/figures --only corner coverage spectra pdfs residuals > $R/figures.log 2>&1
date > $R/build$v.done
