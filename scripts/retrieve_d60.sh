set -e
${PYTHON:-python} -I scripts/retrieve_pilot.py --manifest data/interim/desi_dr1_cool_d60.parquet --expected-digest bace109b3c16660c6516eb9600887e2f904231e6b5903bbdeed5edcf844a9603 --out ${DESI_RSP_STORAGE:-.}/data/raw/cool_d60 --cap 300000000 --workers 8 --no-validation
${PYTHON:-python} -I scripts/assemble_pilot.py --raw ${DESI_RSP_STORAGE:-.}/data/raw/cool_d60 --manifest data/interim/desi_dr1_cool_d60.parquet --out ${DESI_RSP_STORAGE:-.}/data/interim/cool_d60_spectra --report reports/38_cool_giants/assemble.json --id-column STAR_ID --prefix star --width 6
