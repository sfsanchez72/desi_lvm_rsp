#!/usr/bin/env python3
"""review TS-R2: direct top-10 (by SN_B, the library rule) vs all-member comparison on the complete
bins of the comparison sample that have more than 10 members (dereddened as in the build).
Diagnostic only.  Uses bincompare.bin_statistics with k = 10 in place of k_opt_min3.

    PYTHONNOUSERSITE=1 python -I scripts/probe_top10_vs_all.py --spectra .../bincomp_spectra
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import run_bin_comparison as rbc                 # noqa: E402
from desi_lvm_rsp import bincompare as bc        # noqa: E402
from desi_lvm_rsp import catalog as cat          # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--spectra", required=True)
ap.add_argument("--out", default=str(ROOT / "reports/13_bin_comparison/13_top10_vs_all_dered.json"))
a = ap.parse_args()
man, _ = cat.read_manifest(rbc.MANIFEST)
assert cat.manifest_digest(man) == rbc.DIGEST
em, _ = cat.read_manifest(rbc.EXT_MANIFEST)
ext_by_tid = dict(zip(np.asarray(em["TARGETID"], np.int64).tolist(), np.asarray(em["EXT_ID"], int).tolist()))
from astropy.io import fits
with fits.open(rbc.CATALOG, memmap=True) as h:
    a0 = np.asarray(h["GAIA"].data["AZERO_GSPPHOT"])[np.asarray(man["MWSALL_ROW"], np.int64)].astype(float)
bins = {int(r["BIN_ID"]): r for r in csv.DictReader(open(rbc.BINS_CSV))}
flat = np.asarray(man["BIN_ID"], np.int64)
res = {}
for b, r in sorted(bins.items()):
    if int(r["n"]) <= 10:
        continue
    idx = np.flatnonzero(flat == b)
    R = [rbc.load_member(i, man, a.spectra, ext_by_tid, a0[i]) for i in idx]
    f = np.array([x["flux"] for x in R]); v = np.array([x["err"] for x in R]) ** 2
    valid = np.array([x["valid"] for x in R])
    st = bc.bin_statistics(R[0]["wave"], f, v, valid, np.asarray(man["SN_B"], float)[idx],
                           np.asarray(man["TARGETID"], np.int64)[idx], 10)
    # reference: random 10-member subsets (5 draws, seed 42 + bin), same statistic
    rng = np.random.default_rng(42 + b)
    rnd = [bc.bin_statistics(R[0]["wave"], f, v, valid, rng.permutation(idx.size).astype(float),
                             np.asarray(man["TARGETID"], np.int64)[idx], 10)["windows"] for _ in range(5)]
    res[str(b)] = {"role": r["role"], "n": int(r["n"]), "windows": {
        w: {"noise_gain_top10_vs_all": d["noise_gain_kopt_vs_all"], "top10_vs_all_difference": d["kopt_min3_vs_all"],
            "random10_rms_z": [x[w]["kopt_min3_vs_all"]["rms_z"] for x in rnd],
            "random10_noise_gain": [x[w]["noise_gain_kopt_vs_all"]["median_paired"] for x in rnd]}
        for w, d in st["windows"].items()}}
    print(b, r["role"], r["n"], flush=True)
Path(a.out).write_text(json.dumps(res, indent=1, default=float))
