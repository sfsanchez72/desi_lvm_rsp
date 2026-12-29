#!/usr/bin/env python
"""D-57: more hot stars of normal gravity, each with Teff, log g, [Fe/H] and [alpha/Fe] measured inside the model grids.

Rule: PRIMARY, STAR, not in D-56; max S/N > 50 (> 30 for Teff >= 12 000 K) and min >= 5; luminous (M_G < 2.5 with
parallax/error > 5, otherwise BP-RP < 0.25); 2.5 <= log g <= 5; Teff >= 10 000 K.  RVS_WARN is a flag, not a cut.
Source: all four parameters and the model from ONE pipeline, RVS when its abundances are inside the D-29 limits and
Teff < 14 900 K, otherwise SP inside the same limits; no star without four finite values with errors > 0.
Bins and the ten best by SN_B as D-41, together with the D-56 members.
HOT_FLAG adds 128 admitted by D-57, 256 all parameters from SP (16 as before: without the SP success flag).
"""
import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from desi_lvm_rsp import binning as B            # noqa: E402
from desi_lvm_rsp import catalog as cat          # noqa: E402
from select_d56 import PARAM, top_n              # noqa: E402

I, REP = ROOT / "data/interim", ROOT / "reports/34_hot_d57"
P4 = ("TEFF", "LOGG", "FEH", "ALPHAFE")


def four(t, s):
    """Four finite parameters with errors > 0, abundances inside the D-29 limits, hot, normal gravity."""
    v, e = t[[f"{s}_{p}" for p in P4]], t[[f"{s}_{p}_ERR" for p in P4]]
    return (np.isfinite(v).all(axis=1) & np.isfinite(e).all(axis=1) & (e > 0).all(axis=1) & t[s + "_FEH"].between(-3.999, 0.999, inclusive="neither")
            & t[s + "_ALPHAFE"].between(-0.39, 1.15) & (t[s + "_TEFF"] >= 10000) & t[s + "_LOGG"].between(2.5, 5.0))


def main():
    REP.mkdir(exist_ok=True)
    cand = pd.read_parquet(I / "desi_dr1_candidates_d56.parquet"); d, _ = cat.read_manifest(I / "desi_dr1_bins_d56.parquet"); d = pd.DataFrame({k: np.asarray(v) for k, v in d.items()})
    hot = [[("PRIMARY", "=", True), (c, ">=", 10000.0)] for c in ("RVS_TEFF", "SP_TEFF")]
    t = pd.read_parquet(I / "desi_dr1_sn_candidates.parquet", filters=hot).drop_duplicates("MWSALL_ROW")
    t = t[~t.MWSALL_ROW.isin(d.MWSALL_ROW) & t.RR_SPECTYPE.astype(str).str.strip().eq("STAR")].reset_index(drop=True); s = {"decision": "D-57", "hot_primary_star_not_in_D56": len(t)}
    with fits.open(os.environ.get("DESI_MWSALL", "data/raw/mwsall-pix-iron.fits"), memmap=True) as h:
        g, r = h["GAIA"].data, t.MWSALL_ROW.to_numpy(); G = {k: np.asarray(g[k])[r].astype(float) for k in ("PHOT_G_MEAN_MAG", "BP_RP", "PARALLAX", "PARALLAX_ERROR")}
        for c in ("DISTANCE_GSPPHOT", "AG_GSPPHOT"):
            for e in ("", "_LOWER", "_UPPER"):
                t["GAIA_" + c + e] = np.asarray(g[c + e])[r].astype(float)
    with np.errstate(all="ignore"):
        good = G["PARALLAX"] / G["PARALLAX_ERROR"] > 5; mg = G["PHOT_G_MEAN_MAG"] + 5 * np.log10(np.where(good, G["PARALLAX"], np.nan)) - 10
        lum = np.where(good, mg < 2.5, G["BP_RP"] < 0.25)
    rv = four(t, "RVS").to_numpy() & (t.RVS_TEFF < 14900).to_numpy(); sp = four(t, "SP").to_numpy() & ~rv; use = rv | sp
    for p in P4:
        for e in ("", "_ERR"):
            t[f"FINAL_{p}{e}"] = np.where(sp, t[f"SP_{p}{e}"], t[f"RVS_{p}{e}"])
        t[p + "_SOURCE"] = np.where(sp, "SP", "RVS")
    t["REGIME"], t["HOT_BY"] = np.where(sp, "hot_sp", "hot_rvs"), np.where(t.RVS_TEFF >= 10000, "RVS", "SP")
    t["FINAL_LOG10_TEFF"] = np.log10(t.FINAL_TEFF); t["FINAL_LOG10_TEFF_ERR"] = t.FINAL_TEFF_ERR / t.FINAL_TEFF / np.log(10)
    S3 = t[["SN_B", "SN_R", "SN_Z"]]; top = S3.max(axis=1); snok = np.isfinite(S3).all(axis=1) & (S3.min(axis=1) >= 5) & ((top > 50) | ((top > 30) & (t.FINAL_TEFF >= 12000)))
    s.update(luminous=int(lum.sum()), luminous_and_SN=int((lum & snok).sum()), with_four_parameters=int((lum & snok & use).sum()))
    k = (lum & snok & use).to_numpy(); t = t[k].reset_index(drop=True); good, mg = good[k], mg[k]
    print("RVS vs SP Teff, stars hot in both:", (t.SP_TEFF / t.RVS_TEFF)[(t.RVS_TEFF >= 10000) & (t.RVS_TEFF < 14900)].describe(percentiles=[.05, .5, .95]).round(3).to_dict())
    for c in cand:
        if c not in t:
            t[c] = np.nan if cand[c].dtype.kind == "f" else 0
    t = t[~t.MWSALL_ROW.isin(cand.MWSALL_ROW)].reset_index(drop=True) if t.MWSALL_ROW.isin(cand.MWSALL_ROW).any() else t
    allc = pd.concat([cand, t[cand.columns].astype({c: cand[c].dtype for c in cand if cand[c].dtype.kind in "iufb"})], ignore_index=True); allc.to_parquet(I / "desi_dr1_candidates_d57.parquet")
    par = lambda x: {a: x[b].to_numpy(float) for a, b in PARAM.items()}
    edges = B.bin_stars(par(pd.read_parquet(I / "desi_dr1_quality_selected_d41.parquet", columns=list(PARAM.values()))))[0]; names = list(B.MIN_WIDTH)
    b = np.ravel_multi_index(np.stack([B.assign(par(allc)[a], edges[a]) for a in names]), [edges[a].size - 1 for a in names]); cnt = np.bincount(b); pos = pd.Series(np.arange(len(allc)), index=allc.MWSALL_ROW)
    n = t.copy(); n["STAR_ID"] = 810001 + np.arange(len(n)); rel = cat.spectra_relpaths(n.SURVEY.astype(str).to_numpy(), n.PROGRAM.astype(str).to_numpy(), n.HEALPIX.to_numpy())
    for q in ("coadd", "rvmod", "spmod"):
        n[q.upper() + "_RELPATH"] = np.array(rel[q])
    n["HOT_FLAG"] = 128 + 256 * (n.REGIME == "hot_sp") + 8 * (n.RVS_WARN != 0) + 16 * ((n.REGIME == "hot_sp") & (n.SP_SUCCESS != 1)) + 4 * (n.FINAL_ALPHAFE < 0.3)
    n["IN_PILOT"] = n["IN_EXT1000"] = False; n["BIN_RANK_SN_B"] = n["BIN_KOPT_RANK_SN"] = -1
    m = pd.concat([d, n.reindex(columns=d.columns, fill_value=0)], ignore_index=True); m["BIN_ID"] = b[pos.loc[m.MWSALL_ROW].to_numpy()]; m["BIN_N"] = cnt[m.BIN_ID]; m["BIN_KEPT"] = m.BIN_N > B.MIN_N_ST
    keep = top_n(m.BIN_ID.to_numpy(), m.BIN_KEPT.to_numpy(bool), m.SN_B.to_numpy(float), m.TARGETID.to_numpy()); new = np.arange(len(m)) >= len(d)
    s.update(places_after_ten_star_limit=int((keep & new).sum()), D56_stars_displaced=int((~keep & ~new).sum()))
    if s["D56_stars_displaced"]:
        print("displaced D-56 stars", m[~keep & ~new][["STAR_ID", "FINAL_TEFF", "HOT_FLAG"]].to_string())
    m = m[keep].reset_index(drop=True); a = m[(m.HOT_FLAG & 128) > 0]; T = a.FINAL_TEFF
    s.update(source=a.REGIME.value_counts().to_dict(), without_SP_success=int(((a.HOT_FLAG & 16) > 0).sum()), rvs_warn=int(((a.HOT_FLAG & 8) > 0).sum()), Teff={k: int(((T >= x) & (T < y)).sum()) for k, x, y in (("10-12", 1e4, 1.2e4), ("12-15", 1.2e4, 1.5e4), ("15-20", 1.5e4, 2e4), (">20", 2e4, 1e6))}, n_total=len(m))
    out = {q: m[q].to_numpy().astype(str) if m[q].dtype.kind not in "iufb" else m[q].to_numpy() for q in m}; s["digest"] = cat.manifest_digest(out)
    cat.write_manifest(out, {"sample_type": "D-57 sample before inspection and emission cleaning", "manifest_sha256_content": s["digest"]}, I / "desi_dr1_bins_d57_raw.parquet")
    r = {q: v[(m.HOT_FLAG & 128).to_numpy() > 0] for q, v in out.items()}; s["retrieval_digest"] = cat.manifest_digest(r); cat.write_manifest(r, {"sample_type": "D-57 new stars", "manifest_sha256_content": s["retrieval_digest"]}, I / "desi_dr1_hot_d57.parquet")
    (REP / "selection_d57.json").write_text(json.dumps(s, indent=1)); print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
