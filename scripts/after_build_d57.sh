#!/bin/bash
# D-57: after_build_d57.sh std|nowd : validation of one version; with std also the figures that depend on the library
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1; PY=${PYTHON:-python}; R=reports/35_two_stage_d57; P=(); v=""; [ "$1" = nowd ] && v=_nowd; L=d57ts${v#_}
$PY scripts/validate_two_stage.py --lib-dir data/processed/two_stage_d57$v --label $L --manifest data/interim/desi_dr1_bins_d57$v.parquet --candidates data/interim/desi_dr1_candidates_d57.parquet --out $R/validation$v > $R/validation$v.log 2>&1 & P+=($!)
[ -z "$v" ] && { $PY -I scripts/paper_figures.py --lib-dir data/processed/two_stage_d57 --label d57ts --candidates data/interim/desi_dr1_candidates_d57.parquet --out $R/figures --only corner coverage spectra pdfs residuals > $R/figures.log 2>&1 & P+=($!); }
bad=0; for p in "${P[@]}"; do wait $p || bad=1; done
[ $bad = 0 ] && date > $R/after_build$v.done
exit $bad
