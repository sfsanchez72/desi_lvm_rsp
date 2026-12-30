set -e
${PYTHON:-python} -I scripts/retrieve_pilot.py --manifest data/interim/desi_dr1_cool_d60b.parquet --expected-digest 1571d2c43b905cfb48181c8523fe7f29d169a01b8c72ab8c7cfecfe5a109f0c7 --out ${DESI_RSP_STORAGE:-.}/data/raw/cool_d60b --cap 1000000000 --workers 8 --no-validation
${PYTHON:-python} -I scripts/assemble_pilot.py --raw ${DESI_RSP_STORAGE:-.}/data/raw/cool_d60b --manifest data/interim/desi_dr1_cool_d60b.parquet --out ${DESI_RSP_STORAGE:-.}/data/interim/cool_d60b_spectra --report reports/38_cool_giants/assemble_b.json --id-column STAR_ID --prefix star --width 6
