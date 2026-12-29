#!/usr/bin/env python3
"""Label source for cool low-gravity stars (D-40 follow-up; diagnostic, nothing adopted).

User: "What about using the log g that agrees more with Gaia, either SP or RVS?" -> "Go ahead".
Domains (RVS coordinates, cool regime, D-40 parent = PASS_00..04, no agreement cut):
  giant   RVS Teff < 5000 K and RVS log g < 3.5
  warm_lg RVS Teff >= 5000 K and RVS log g < 3.5
Versions compared (labels are a FULL parameter set; log g is never swapped alone):
  V1 per-star closest: SP set if |logg_SP - astro_SP| < |logg_RVS - astro_RVS| else RVS set
     (only stars with parallax_over_error > 10; others undecidable)
  V2 SP set with a Gaia check: |logg_SP - astro_SP - m| <= 3 s, (m, s) = median and 1.4826 MAD of
     logg_SP - astro_SP on a training half (by source, seed 42), evaluated on the other half;
     stars without a precise parallax are 'unverified'
  V3 SP set, no Gaia check
SP-set validity in all versions: SP TEFF/LOGG/FEH/ALPHAFE finite, errors finite > 0, no FEH sentinel;
the D-29 grid-edge cut is evaluated on the SP [Fe/H]/[alpha/Fe] as it would be on final labels.
External check of the other labels: Gaia GSP-Phot Teff and [M/H] (photometric/astrometric, low
resolution; a consistency reference, not truth), for SP and RVS sets alike.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from agreement_study import logg_astro, mad, CATALOG, P   # noqa: E402

OUT = ROOT / "reports/14_agreement_study"
SEED = 42


def main():
    cols = ["MWSALL_ROW", "TARGETID", "GAIA_SOURCE_ID", "GAIA_SOURCE_ID_VALID", "SP_SUCCESS", "SP_BESTGRID"] + \
        [f"{s}_{p}{e}" for s in ("RVS", "SP") for p in P for e in ("", "_ERR")]
    s = {k: np.asarray(v) for k, v in pq.read_table(ROOT / "data/interim/desi_dr1_sn_selected.parquet", columns=cols).to_pydict().items()}
    f = {k: np.asarray(v) for k, v in pq.read_table(ROOT / "data/interim/desi_dr1_quality_selection_flags.parquet",
                                                    columns=["REGIME", "GAIA_AG_GSPPHOT", "SELECTED"] + [f"PASS_{i:02d}" for i in range(5)]).to_pydict().items()}
    v = {k: np.asarray(s[k], float) for k in s if k.startswith(("RVS_", "SP_")) and k not in ("SP_SUCCESS", "SP_BESTGRID")}
    parent = (np.asarray(f["REGIME"]).astype(str) == "cool")
    for i in range(5):
        parent &= f[f"PASS_{i:02d}"].astype(bool)
    succ = np.asarray(s["SP_SUCCESS"]) == 1
    rows = np.asarray(s["MWSALL_ROW"], np.int64)
    from astropy.io import fits
    with fits.open(CATALOG, memmap=True) as h:
        G = {c: np.asarray(h["GAIA"].data[c])[rows].astype(float)
             for c in ("PARALLAX", "PARALLAX_OVER_ERROR", "PHOT_G_MEAN_MAG", "TEFF_GSPPHOT", "MH_GSPPHOT", "LOGG_GSPPHOT")}
    AG = np.asarray(f["GAIA_AG_GSPPHOT"], float)
    good = G["PARALLAX_OVER_ERROR"] > 10
    la_r = np.where(good, logg_astro(v["RVS_TEFF"], G["PHOT_G_MEAN_MAG"], G["PARALLAX"], AG), np.nan)
    la_s = np.where(good, logg_astro(v["SP_TEFF"], G["PHOT_G_MEAN_MAG"], G["PARALLAX"], AG), np.nan)
    with np.errstate(invalid="ignore"):
        sp_ok = np.all([np.isfinite(v[f"SP_{p}"]) & np.isfinite(v[f"SP_{p}_ERR"]) & (v[f"SP_{p}_ERR"] > 0) for p in P], 0) \
            & (v["SP_FEH"] != -10)
        d29 = ~((v["SP_FEH"] <= -3.999) | (v["SP_FEH"] >= 0.999) | (v["SP_ALPHAFE"] > 1.15) | (v["SP_ALPHAFE"] < -0.39))
    T, g = v["RVS_TEFF"], v["RVS_LOGG"]
    gid = np.where(np.asarray(s["GAIA_SOURCE_ID_VALID"]).astype(bool), np.asarray(s["GAIA_SOURCE_ID"], np.int64),
                   -np.asarray(s["TARGETID"], np.int64))
    rep = {"note": "diagnostic only; no labels or selection changed", "domains": {}}
    for dn, dm in (("giant(T<5000,g<3.5)", (T < 5000) & (g < 3.5)), ("warm_lowg(T>=5000,g<3.5)", (T >= 5000) & (g < 3.5))):
        D = parent & dm
        e = {"n_parent": int(D.sum()), "sp_success_frac": float(succ[D].mean()),
             "sp_set_valid": int((D & sp_ok).sum()), "sp_set_valid_and_D29": int((D & sp_ok & d29).sum()),
             "precise_parallax(>10)": int((D & good).sum()), "precise_parallax_and_astro_defined": int((D & np.isfinite(la_s) & np.isfinite(la_r)).sum()),
             "current_selected": int((D & f["SELECTED"].astype(bool)).sum())}
        # V1 per-star closest
        dec = D & np.isfinite(la_r) & np.isfinite(la_s) & sp_ok
        sp_closer = np.abs(v["SP_LOGG"] - la_s) < np.abs(g - la_r)
        e["V1_per_star_closest"] = {"decidable": int(dec.sum()), "choose_SP": int((dec & sp_closer).sum()),
                                    "choose_RVS": int((dec & ~sp_closer).sum()), "undecidable_no_precise_parallax": int((D & ~dec).sum())}
        # V2 SP set with Gaia check (train/test by source)
        ug = np.unique(gid[D])
        rng = np.random.default_rng(SEED)
        tr = np.isin(gid, rng.permutation(ug)[: ug.size // 2])
        cal = D & sp_ok & np.isfinite(la_s)
        r = v["SP_LOGG"] - la_s
        m, sd = float(np.median(r[cal & tr])), mad(r[cal & tr])
        ok_chk = np.abs(r - m) <= 3 * sd
        te = cal & ~tr
        e["V2_SP_with_gaia_check"] = {
            "train_offset_m": m, "train_robust_sigma": sd,
            "test_pass_frac": float(ok_chk[te].mean()), "test_pass_frac_successful": float(ok_chk[te & succ].mean()) if (te & succ).any() else None,
            "test_pass_frac_non_successful": float(ok_chk[te & ~succ].mean()) if (te & ~succ).any() else None,
            "verified_pass_all": int((cal & ok_chk & d29).sum()), "verified_fail_all": int((cal & ~ok_chk).sum()),
            "unverified_no_precise_parallax": int((D & sp_ok & d29 & ~np.isfinite(la_s)).sum()),
            "RVS_same_check_pass_frac(for comparison)": float((np.abs((g - la_r) - np.nanmedian((g - la_r)[cal & tr])) <= 3 * mad((g - la_r)[cal & tr]))[te].mean())}
        e["V3_SP_no_check"] = {"n": int((D & sp_ok & d29).sum()), "successful": int((D & sp_ok & d29 & succ).sum())}
        # external consistency of the other labels: GSP-Phot Teff and [M/H]
        ext = {}
        for lab, mm in (("all_valid", D & sp_ok), ("successful", D & sp_ok & succ), ("non_successful", D & sp_ok & ~succ),
                        ("V2_verified_pass", cal & ok_chk)):
            q = mm & np.isfinite(G["TEFF_GSPPHOT"]) & np.isfinite(G["MH_GSPPHOT"])
            if q.sum() >= 20:
                ext[lab] = {"n": int(q.sum()),
                            "Teff_SP_minus_GSP": [float(np.median(v["SP_TEFF"][q] - G["TEFF_GSPPHOT"][q])), mad(v["SP_TEFF"][q] - G["TEFF_GSPPHOT"][q])],
                            "Teff_RVS_minus_GSP": [float(np.median(T[q] - G["TEFF_GSPPHOT"][q])), mad(T[q] - G["TEFF_GSPPHOT"][q])],
                            "FeH_SP_minus_MH_GSP": [float(np.median(v["SP_FEH"][q] - G["MH_GSPPHOT"][q])), mad(v["SP_FEH"][q] - G["MH_GSPPHOT"][q])],
                            "FeH_RVS_minus_MH_GSP": [float(np.median(v["RVS_FEH"][q] - G["MH_GSPPHOT"][q])), mad(v["RVS_FEH"][q] - G["MH_GSPPHOT"][q])],
                            "logg_SP_minus_GSP": float(np.median(v["SP_LOGG"][q] - G["LOGG_GSPPHOT"][q])),
                            "logg_RVS_minus_GSP": float(np.median(g[q] - G["LOGG_GSPPHOT"][q]))}
        e["external_GSPPhot_consistency"] = ext
        # where the SP-labelled stars would sit (SP coordinates)
        sel = D & sp_ok & d29
        e["sp_label_ranges_p5_50_95"] = {p: [round(float(x), 3) for x in np.percentile(v[f"SP_{p}"][sel], [5, 50, 95])] for p in P} if sel.any() else None
        e["sp_bestgrid"] = {b: int(n) for b, n in zip(*np.unique(np.asarray(s["SP_BESTGRID"]).astype(str)[sel], return_counts=True))}
        rep["domains"][dn] = e
    (OUT / "14b_giant_label_study.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
