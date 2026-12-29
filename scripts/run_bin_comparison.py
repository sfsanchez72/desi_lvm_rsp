#!/usr/bin/env python3
"""Complete-bin comparison (D-39.6; reports/12_comparison_sample.md §3).

Per bin, every member is preprocessed exactly as in the library build (preprocess.process_star; RVMOD
for cool/hot_rvs, SPMOD for hot_sp; the same velocity columns) and placed on the common output grid.
  --calibrate : pure-noise calibration of the scatter test with each bin's own variances and masks
                (run and inspected BEFORE any real-data statistic is read);
  --analyse   : the real-data statistics (bincompare.bin_statistics) plus the paired fitted-model
                diagnostic (member scatter of the fitted model spectra; not a noise-free reference).
Member spectra: <spectra>/star_<STAR_ID:06d>.npz (assembled bincomp sample); the 27 stars already in
ext1000 are read from data/interim/ext1000_spectra via TARGETID.  The TARGETID inside every file is
checked.  Inputs are read only.

    PYTHONNOUSERSITE=1 python -I scripts/run_bin_comparison.py --calibrate   (inspect; then --analyse) \\
        --spectra $DESI_RSP_STORAGE/data/interim/bincomp_spectra
"""
import os
import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import bincompare as bc   # noqa: E402
from desi_lvm_rsp import catalog as cat     # noqa: E402
from desi_lvm_rsp import preprocess as pp   # noqa: E402

MANIFEST = ROOT / "data/interim/desi_dr1_bincomp_proposed.parquet"
DIGEST = "fcd1b864b7bfc3d016295c677b77a1dee399bbcb3ca6f169be89499846054dba"
BINS_CSV = ROOT / "reports/12_comparison_sample/12_bins.csv"
EXT_MANIFEST = ROOT / "data/interim/desi_dr1_ext1000_proposed.parquet"
EXT_SPECTRA = ROOT / "data/interim/ext1000_spectra"
CATALOG = Path(os.environ.get("DESI_MWSALL", "data/raw/mwsall-pix-iron.fits"))


def load_member(i, man, spectra, ext_by_tid, a0=None):
    tid = int(man["TARGETID"][i])
    p = Path(spectra) / f"star_{int(man['STAR_ID'][i]):06d}.npz"
    if not p.exists() and bool(man["IN_EXT1000"][i]):
        p = EXT_SPECTRA / f"ext_{ext_by_tid[tid]:04d}.npz"
    s = dict(np.load(p))
    if int(s["TARGETID"]) != tid:
        raise RuntimeError(f"TARGETID mismatch in {p}")
    reg = str(man["REGIME"][i])
    src = "SPMOD" if reg == "hot_sp" else "RVMOD"
    vel = float(man["SP_RV_ADOP"][i]) if src == "SPMOD" else float(man["RVS_VRAD"][i])
    r = pp.process_star(s, src, vel, a0=a0 if (a0 is not None and np.isfinite(a0)) else None)
    return r


def model_scatter(wave, model, valid):
    """Paired fitted-model diagnostic: median member std (ddof 1) of the normalised fitted models per
    window.  Fitted to the observations (SPMOD continuum from a smoothed obs/model ratio; model LSF
    unverified): reduced high-frequency noise is expected, but this is not independent of the data."""
    out = {}
    for k, m in bc.window_masks(wave).items():
        x = np.where(valid[:, m], model[:, m], np.nan)
        n = np.isfinite(x).sum(0)
        with warnings.catch_warnings():          # pixels with < 2 valid members: masked below
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nanstd(x, axis=0, ddof=1)
        g = n >= 2
        out[k] = float(np.median(sd[g])) if g.any() else None
    return out


def obs_scatter(wave, flux, valid):
    out = {}
    for k, m in bc.window_masks(wave).items():
        x = np.where(valid[:, m], flux[:, m], np.nan)
        n = np.isfinite(x).sum(0)
        with warnings.catch_warnings():          # pixels with < 2 valid members: masked below
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nanstd(x, axis=0, ddof=1)
        g = n >= 2
        out[k] = float(np.median(sd[g])) if g.any() else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spectra", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "reports/13_bin_comparison"))
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--n-real", type=int, default=20)
    ap.add_argument("--bins", type=int, nargs="*", default=None, help="restrict to these BIN_IDs")
    ap.add_argument("--deredden", action="store_true",
                    help="D-44: deredden members with Gaia AZERO_GSPPHOT (F99, R_V 3.1) as in the two-stage build")
    a = ap.parse_args(argv)
    if a.calibrate == a.analyse:
        # separate invocations: calibrate, inspect, THEN analyse (review ROUND minor point)
        raise SystemExit("choose exactly one of --calibrate or --analyse (run and inspect the calibration first)")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    man, prov = cat.read_manifest(MANIFEST)
    if prov.get("manifest_sha256_content") != DIGEST or cat.manifest_digest(man) != DIGEST:
        raise SystemExit("bincomp manifest digest mismatch")
    em, _ = cat.read_manifest(EXT_MANIFEST)
    ext_by_tid = dict(zip(np.asarray(em["TARGETID"], np.int64).tolist(), np.asarray(em["EXT_ID"], int).tolist()))
    with open(BINS_CSV) as f:
        bins = {int(r["BIN_ID"]): r for r in csv.DictReader(f)}
    flat = np.asarray(man["BIN_ID"], np.int64)
    a0 = np.full(flat.size, np.nan)
    if a.deredden:
        from astropy.io import fits
        with fits.open(CATALOG, memmap=True) as h:
            a0 = np.asarray(h["GAIA"].data["AZERO_GSPPHOT"])[np.asarray(man["MWSALL_ROW"], np.int64)].astype(float)
    res = {"manifest_digest": DIGEST, "spectra": a.spectra, "n_real": a.n_real, "deredden": a.deredden,
           "n_members_dereddened": int(np.isfinite(a0).sum()), "bins": {}}
    for b in (a.bins or sorted(bins)):
        r = bins[b]
        idx = np.flatnonzero(flat == b)
        if idx.size != int(r["n"]):
            raise RuntimeError(f"bin {b}: {idx.size} members in manifest, {r['n']} in table")
        R = [load_member(i, man, a.spectra, ext_by_tid, a0[i]) for i in idx]
        wave = R[0]["wave"]
        flux = np.array([x["flux"] for x in R]); err = np.array([x["err"] for x in R])
        valid = np.array([x["valid"] for x in R]); model = np.array([x["model"] for x in R])
        v = err ** 2
        e = {"role": r["role"], "stratum": r["stratum"], "group": r["group"], "n": int(r["n"]),
             "k_opt_min3": int(r["k_opt_min3"]), "catalogue_gain_kopt_min3_over_all": float(r["gain_kopt_min3_over_all"])}
        if a.calibrate:
            e["calibration"] = bc.calibrate_bin(wave, v, valid, n_real=a.n_real, seed=42)
        if a.analyse:
            sn = np.asarray(man["SN_B"], float)[idx]
            tid = np.asarray(man["TARGETID"], np.int64)[idx]
            e["statistics"] = bc.bin_statistics(wave, flux, v, valid, sn, tid, int(r["k_opt_min3"]))
            e["fitted_model_diagnostic"] = {"median_member_std_model": model_scatter(wave, model, valid),
                                            "median_member_std_obs": obs_scatter(wave, flux, valid)}
        res["bins"][str(b)] = e
        print(b, r["role"], int(r["n"]), flush=True)
    name = ("13_calibration" if a.calibrate else "13_comparison") + ("_dered" if a.deredden else "") + ".json"
    (out / name).write_text(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
