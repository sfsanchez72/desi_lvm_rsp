#!/usr/bin/env python
"""D-56: subtract the LVM-DAP emission-line model from the hot stars that show emission.

A star is cleaned when it fails the D-48 emission test (T2, or H-alpha EW <= -1 A at >= 5 sigma) and the DAP
gas model at H-alpha is positive.  Only positive gas flux is subtracted (negative lines are template mismatch).  The gas model (rest-frame air, normalised) is mapped to the observed vacuum
wavelengths and native units and subtracted from the DESI camera spectra; ivar, mask and models are not changed.
  check  DAP gas flux of every hot star (no file is written except the table)
  apply  cleaned spectra in --out-spectra (all other stars are links), manifest with HOT_FLAG 32 set
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import catalog as cat, preprocess as pp          # noqa: E402

S = Path(os.environ.get("DESI_RSP_STORAGE", "."))
I = ROOT / "data/interim"
REP = ROOT / "reports/31_desi_hot_stars"
SCALE = 1e-13                                  # of scripts/dap_hot_stars.py
LINES = {"Ha": 6562.8, "Hb": 4861.33, "Hg": 4340.47, "NII": 6583.45, "SII": 6716.44, "OIII": 5006.84}


def failing(t):
    """D-48 option-2 test."""
    return (t.T2_emis == 1) | ((t.B_Ha_EW <= -1) & (t.B_Ha_EW.abs() / t.B_Ha_eEW >= 5))


def vel_src(r):
    return (float(r.SP_RV_ADOP), "SPMOD") if r.REGIME == "hot_sp" else (float(r.RVS_VRAD), "RVMOD")


def raw_path(r, alt):
    p = S / f"data/interim/bins_d56_raw_spectra/star_{int(r.STAR_ID):06d}.npz"
    return p if p.exists() else S / f"data/interim/hot_d55_spectra/star_{alt[r.MWSALL_ROW]:06d}.npz"


def subtract(s, wgas, gas, v, fnorm_obs):
    """Copy of the retrieved arrays with the gas model removed from the three camera spectra."""
    out = dict(s)
    d = pp.doppler_rest_factor(v)
    for arm in pp.ARMS:
        w = s[f"coadd_{arm}_WAVELENGTH"]
        wr = pp.vac_to_air(w * d)
        g = np.interp(wr, wgas, gas, left=0, right=0) * fnorm_obs / pp.FLUX_UNIT_CGS * np.gradient(wr) / np.gradient(w)
        out[f"coadd_{arm}_FLUX"] = (s[f"coadd_{arm}_FLUX"] - g).astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("check", "apply"))
    ap.add_argument("--model", default=str(S / "hot_dap/out/hot-d48.model.fits.gz"))
    ap.add_argument("--out-spectra", default=str(S / "data/interim/bins_d56_spectra"))
    a = ap.parse_args()
    m = pd.read_parquet(I / "desi_dr1_hot_d56_members.parquet").set_index("STAR_ID", drop=False)
    rows = pd.read_csv(S / "hot_dap/rows.csv")
    if not np.array_equal(rows.STAR_ID, m.STAR_ID):
        raise SystemExit("the DAP rows do not match the members")
    h = fits.open(a.model); names = [h[0].header[f"NAME{k}"] for k in range(h[0].data.shape[0])]
    P = h[0].data.astype(float) / h[0].header.get("FLUXSCAL", 1.0); wg = h[0].header["CRVAL1"] + h[0].header["CDELT1"] * np.arange(P.shape[-1])
    print(names, P.shape)
    gi = [k for k, n in enumerate(names) if n.startswith("gas_model_best")]
    gas = np.nan_to_num(P[gi]).sum(0); star = P[1]
    t = pd.read_parquet(REP / "emission/20_emission_lines.parquet").set_index("STAR_ID").loc[m.STAR_ID]
    t["TEFF"], t["REGIME"] = m.FINAL_TEFF, m.REGIME
    dw = wg[1] - wg[0]
    for k, l in LINES.items():
        q = np.abs(wg - l) < 25 if k in ("Ha", "Hb", "Hg") else np.abs(wg - l) < 6
        c = np.nanmedian(np.where(q | ~(np.abs(wg - l) < 100), np.nan, star), 1)
        t["DAP_EW_" + k] = gas[:, q].sum(1) * dw / c
    t["FAIL"] = failing(t); t["CLEAN"] = t.FAIL & (t.DAP_EW_Ha > 0)
    cols = ["TEFF", "REGIME", "T2_emis", "T2_ratio", "B_Ha_EW", "B_Ha_eEW", *["DAP_EW_" + k for k in LINES], "FAIL", "CLEAN"]
    t[cols].to_csv(REP / "emission/dap_gas.csv")
    print(t[t.FAIL][cols].round(3).to_string())
    print("not failing: DAP EW percentiles 5 50 95 100\n", t.loc[~t.FAIL, ["DAP_EW_" + k for k in LINES]].quantile([.05, .5, .95, 1]).round(3).to_string())
    if a.step == "check":
        return
    alt = pd.read_parquet(I / "desi_dr1_hot_d55.parquet").set_index("MWSALL_ROW").STAR_ID
    out = Path(a.out_spectra); out.mkdir(parents=True, exist_ok=True)
    for f in (S / "data/interim/bins_d56_raw_spectra").iterdir():
        if not os.path.lexists(out / f.name):
            os.symlink(os.path.realpath(f), out / f.name)
    man, _ = cat.read_manifest(I / "desi_dr1_bins_d56_raw.parquet")
    man = {k: np.array(v) for k, v in man.items()}
    rep = {}
    for k, r in enumerate(m.itertuples(index=False)):
        if not t.CLEAN.iloc[k]:
            continue
        s = dict(np.load(raw_path(r, alt))); v, src = vel_src(r)
        kw = dict(ivar_floor=1e-3, sp_linear=True)
        o = pp.process_star(s, src, v, **kw); g = gas[k] / SCALE if np.nanmedian(P[0, k]) < 1e-6 else gas[k]
        g = np.clip(g, 0, None); c = subtract(s, wg, g, v, o["fnorm_obs"]); oc = pp.process_star(c, src, v, **kw)
        n = wg.size; ok = o["valid"][:n] & oc["valid"][:n]
        f = oc["flux"] * oc["fnorm_obs"] / o["fnorm_obs"]
        err = np.abs((o["flux"][:n] - f[:n]) - g)[ok]            # subtraction reproduces the DAP model on the grid
        p = out / f"star_{int(r.STAR_ID):06d}.npz"
        if p.is_symlink():
            p.unlink()                                          # link of this folder, not the original spectrum
        np.savez_compressed(p, **c)
        man["HOT_FLAG"][man["STAR_ID"] == r.STAR_ID] |= 32
        rep[int(r.STAR_ID)] = {"max_gas": float(g.max()), "max_abs_difference_from_DAP_gas": float(err.max()), "IN_PILOT": bool(r.IN_PILOT)}
    dig = cat.manifest_digest(man)
    cat.write_manifest(man, {"sample_type": "D-56 sample", "manifest_sha256_content": dig}, I / "desi_dr1_bins_d56.parquet")
    rep = {"decision": "D-56", "cleaned": rep, "n_stars": len(man["STAR_ID"]), "digest": dig,
           "not_cleaned_but_failing": [int(x) for x in t.index[t.FAIL & ~t.CLEAN]]}
    (REP / "emission/clean_d56.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
