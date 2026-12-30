# one star of the second group: its file failed once (local folder not created)
set -e
${PYTHON:-python} -I scripts/retrieve_pilot.py --manifest data/interim/desi_dr1_cool_d60c.parquet --expected-digest 4282551d223ff3ff0d4c05537f63a09f0b3a421cbfe166cd12c4343610b7c0e5 --out ${DESI_RSP_STORAGE:-.}/data/raw/cool_d60c --cap 20000000 --workers 1 --no-validation
${PYTHON:-python} -I scripts/assemble_pilot.py --raw ${DESI_RSP_STORAGE:-.}/data/raw/cool_d60c --manifest data/interim/desi_dr1_cool_d60c.parquet --out ${DESI_RSP_STORAGE:-.}/data/interim/cool_d60c_spectra --report reports/38_cool_giants/assemble_c.json --id-column STAR_ID --prefix star --width 6
