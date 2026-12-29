set -e
PY=${PYTHON:-python}; S=${DESI_RSP_STORAGE:-.}/data; R=reports/34_hot_d57
$PY -I scripts/retrieve_pilot.py --manifest data/interim/desi_dr1_hot_d57.parquet --expected-digest 4b09d8f48063c2424b72d7c4b6baec1e7167192eb263a2efc1045109138ffe97 --out $S/raw/hot_d57 --cap 1600000000 --workers 8 --no-validation
$PY -I scripts/assemble_pilot.py --raw $S/raw/hot_d57 --manifest data/interim/desi_dr1_hot_d57.parquet --out $S/interim/hot_d57_spectra --report $R/assemble.json --id-column STAR_ID --prefix star --width 6
mkdir -p $R/emission
${LVMDAP_PYTHON:-python} scripts/emission_line_screen.py --manifest data/interim/desi_dr1_hot_d57.parquet --spectra $S/interim/hot_d57_spectra --out $R/emission --workers 5
