#!/bin/bash
# D-61: build_d60_729.sh std|nowd : the 729-template size of version 60 (not recommended) and its validation
set -e
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1; PY=${PYTHON:-python}; I=${DESI_RSP_STORAGE:-.}/data/interim; R=reports/39_two_stage_d60
v=""; [ "$1" = nowd ] && v=_nowd; L=d60ts${v#_}; C="--manifest data/interim/desi_dr1_bins_d60$v.parquet --candidates data/interim/desi_dr1_candidates_d60.parquet"
nice $PY scripts/build_gap5.py $C --spectra $I/bins_d60_spectra --cache $I/two_stage_d60${v}_stage1.npz --out-dir data/processed/two_stage_d60$v --report-dir $R/build729$v --label $L --workers 1 --fixes --n-clusters 729 > $R/build729$v.log 2>&1
nice $PY scripts/validate_two_stage.py --lib-dir data/processed/two_stage_d60$v --label $L $C --out $R/validation729$v --n-clusters 729 > $R/validation729$v.log 2>&1
date > $R/build729$v.done
