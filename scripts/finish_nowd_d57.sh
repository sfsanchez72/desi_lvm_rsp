#!/bin/bash
# D-57 without log g > 6: n = 342 with the approved 5-px gap, then the validation of the five sets
set -e
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1; I=${DESI_RSP_STORAGE:-.}/data/interim
${PYTHON:-python} scripts/build_gap5.py --n-clusters 342 --manifest data/interim/desi_dr1_bins_d57_nowd.parquet --candidates data/interim/desi_dr1_candidates_d57.parquet --spectra $I/bins_d57_spectra --cache $I/two_stage_d57_nowd_stage1.npz --out-dir data/processed/two_stage_d57_nowd --report-dir reports/35_two_stage_d57/build_nowd_342 --label d57tsnowd --workers 1 --fixes
bash scripts/after_build_d57.sh nowd
