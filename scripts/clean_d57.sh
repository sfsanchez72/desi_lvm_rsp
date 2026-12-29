#!/bin/bash
# D-57 emission cleaning after scripts/retrieve_d57.sh
set -e
PY="${PYTHON:-python} -W ignore"; S=${DESI_RSP_STORAGE:-.}/data/interim; R=reports/34_hot_d57/emission
$PY scripts/clean_d57.py prepare
[ -f ${DESI_RSP_STORAGE:-.}/hot_dap_d57/hot_stars_frame.fits ] && $PY scripts/clean_d57.py run 4
$PY scripts/clean_d57.py apply
mkdir -p $R/after
if [ "$($PY -c "import pandas as pd; print(len(pd.read_parquet('data/interim/desi_dr1_hot_d57_cleaned.parquet')))")" -gt 0 ]; then
  ${LVMDAP_PYTHON:-python} scripts/emission_line_screen.py --manifest data/interim/desi_dr1_hot_d57_cleaned.parquet --spectra $S/bins_d57_spectra --out $R/after --workers 4
fi
$PY scripts/clean_d57.py finish
