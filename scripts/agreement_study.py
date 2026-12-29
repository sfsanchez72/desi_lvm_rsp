#!/usr/bin/env python3
"""SP-RVS agreement recalibration STUDY.  Diagnostic only:
no selection, label, manifest or library is changed; a proposed membership file is written separately.

Parent: D-01 S/N-selected sample, cool regime, existing PASS_00..04 (RVS_WARN, STAR, PRIMARY, Gaia
distance, AG); the D-27 agreement (PASS_05..08) and the later rules are NOT applied to the parent.
Rules compared (k = 3 as in D-27; Teff test only where RVS Teff < 10 000 K, as in D-27):
  R0  |d| <= k sqrt(E)                         current D-27 (zero-centred, quoted errors), E = e_SP^2+e_RVS^2
  R1  |d - m_p(x)| <= k sqrt(E)                local offset, quoted errors
  R2  |d - m_p(x)| <= k sqrt(a_p(x)^2 E + tau_p(x)^2)   local offset and scale
m, a, tau are estimated per cell from the TRAINING half, SP_SUCCESS == 1 and testable rows only, in
hierarchical RVS-coordinate cells (finest level with >= MIN_N training rows; no extrapolation:
outside any calibrated cell the rule falls back to R0 and the star is counted as 'uncalibrated').
(a, tau): 4 quantile bins of E inside the cell, robust variance (1.4826 MAD)^2 of the residual per
bin, NNLS fit v = a^2 E + tau^2 when the bins span >= 3x in E with >= 25 rows each; otherwise
a = 1.4826 MAD(r/sqrt(E)), tau = 0 ('a_only').  MAD-based scales are deliberately insensitive to the
failure tail; total scatter is never added in quadrature to the quoted errors a second time.
Hold-out: disjoint halves by astrophysical source (Gaia SOURCE_ID when valid, else TARGETID), seed 42.
Independent check: astrometric log g (mass 1 Msun) from Gaia parallax (parallax_over_error > 10),
G, GSP-Phot A_G and the Andrae et al. (2018) BC_G(Teff) (3 300-8 000 K), with each pipeline's Teff.

    PYTHONNOUSERSITE=1 python -I scripts/agreement_study.py
"""
import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import catalog as cat     # noqa: E402

OUT = ROOT / "reports/14_agreement_study"
P = ["TEFF", "LOGG", "FEH", "ALPHAFE"]
K = 3.0
MIN_N = 50
SEED = 42
LEVELS = [{"TEFF": 250.0, "LOGG": 0.5, "FEH": 0.5}, {"TEFF": 500.0, "LOGG": 1.0, "FEH": 1.0},
          {"TEFF": 500.0, "LOGG": 1.0}]
ORIGIN = {"TEFF": 2500.0, "LOGG": -1.0, "FEH": -5.0}
CATALOG = Path(os.environ.get("DESI_MWSALL", "data/raw/mwsall-pix-iron.fits"))
GAIA_COLS = ["PARALLAX", "PARALLAX_OVER_ERROR", "PHOT_G_MEAN_MAG", "BP_RP", "LOGG_GSPPHOT", "TEFF_GSPPHOT"]
BC = [6.000e-02, 6.731e-05, -6.647e-08, 2.859e-11, -7.197e-15]     # Andrae+2018 BC_G, the 4000-8000 K branch
BC_DOMAIN = (4000.0, 8000.0)   # review REC-R2: the coefficients are valid only on this branch (Gaia DR2 doc., Table 8.3)
PLX_ZP_GLOBAL = 0.017          # mas, sensitivity only: Lindegren+2021 global DR3 offset (true ~ observed + 0.017)


def mad(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else np.nan


def regions(T, g, fe):
    return {"cool_giant(T<5000,g<3.5)": (T < 5000) & (g < 3.5), "cool_dwarf(T<5000,g>=3.5)": (T < 5000) & (g >= 3.5),
            "dwarf_5000_7000(g>=3.5)": (T >= 5000) & (T < 7000) & (g >= 3.5),
            "warm_lowg(T>=5000,g<3.5)": (T >= 5000) & (g < 3.5), "metal_poor(FeH<-1.5)": fe < -1.5}


def cell_keys(T, g, fe, lev):
    ks = [np.floor((T - ORIGIN["TEFF"]) / lev["TEFF"]), np.floor((g - ORIGIN["LOGG"]) / lev["LOGG"])]
    if "FEH" in lev:
        ks.append(np.floor((fe - ORIGIN["FEH"]) / lev["FEH"]))
    ok = np.all([np.isfinite(k) for k in ks], 0)
    key = np.full(T.size, -1, np.int64)
    k = np.stack([np.where(ok, x, 0) for x in ks], 1).astype(np.int64)
    key[ok] = (k[ok, 0] * 1000 + k[ok, 1]) * 1000 + (k[ok, 2] if k.shape[1] == 3 else 0)
    return key


def fit_scale(r, E):
    q = np.quantile(E, [0, .25, .5, .75, 1])
    b = np.clip(np.searchsorted(q[1:-1], E, side="right"), 0, 3)
    nb = np.bincount(b, minlength=4)
    Eb = np.array([np.mean(E[b == i]) if nb[i] else np.nan for i in range(4)])
    if nb.min() >= 25 and np.nanmax(Eb) / np.nanmin(Eb) >= 3:
        v = np.array([mad(r[b == i]) ** 2 for i in range(4)])
        (a2, t2), _ = nnls(np.stack([Eb, np.ones(4)], 1), v)
        if a2 > 0:
            return float(np.sqrt(a2)), float(np.sqrt(t2)), "a_tau"
    return mad(r / np.sqrt(E)), 0.0, "a_only"


def calibrate(d, E, T, g, fe, train, keyfun=cell_keys):
    """Per-level cell tables {level: DataFrame(key -> n, m, sig, m_err, a, tau, mode)}."""
    tabs = []
    for lev in LEVELS:
        key = keyfun(T, g, fe, lev)
        sel = train & (key >= 0)
        df = pd.DataFrame({"key": key[sel], "d": d[sel], "E": E[sel]})
        rows = []
        for k, grp in df.groupby("key"):
            if len(grp) < MIN_N:
                continue
            m = float(np.median(grp.d))
            r = grp.d.values - m
            a, tau, mode = fit_scale(r, grp.E.values)
            s = mad(grp.d.values)
            rows.append((k, len(grp), m, s, 1.2533 * s / np.sqrt(len(grp)), a, tau, mode))
        tabs.append(pd.DataFrame(rows, columns=["key", "n", "m", "sig", "m_err", "a", "tau", "mode"]).set_index("key"))
    return tabs


def assign(tabs, T, g, fe, keyfun=cell_keys):
    n = T.size
    out = {c: np.full(n, np.nan) for c in ("m", "a", "tau", "m_err", "sig")}
    lvl = np.full(n, -1)
    for i, (lev, tab) in enumerate(zip(LEVELS, tabs)):
        key = keyfun(T, g, fe, lev)
        todo = (lvl < 0) & np.isin(key, tab.index.values)
        if todo.any():
            sub = tab.loc[key[todo]]
            for c in out:
                out[c][todo] = sub[c].values
            lvl[todo] = i
    out["level"] = lvl
    return out


def logg_astro(teff, G, plx, AG, mass=1.0, plx_zp=0.0):
    """Gaia-based gravity PROXY (a conditional consistency diagnostic, not truth): uses the given
    pipeline Teff, an assumed mass, GSP-Phot A_G and the 4000-8000 K BC_G branch only (NaN outside;
    REC-R2).  DR3 G with a DR2-era BC calibration: a stated approximation, not verified exact."""
    with np.errstate(invalid="ignore", divide="ignore"):
        x = teff - 5772.0
        bc = sum(c * x ** i for i, c in enumerate(BC))
        mbol = G + 5 * np.log10(plx + plx_zp) - 10 - AG + bc
        lg = 4.438 + np.log10(mass) + 4 * np.log10(teff / 5772.0) + 0.4 * (mbol - 4.74)
    ok = (teff >= BC_DOMAIN[0]) & (teff <= BC_DOMAIN[1]) & np.isfinite(lg)
    return np.where(ok, lg, np.nan)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    snp = ROOT / "data/interim/desi_dr1_sn_selected.parquet"
    flp = ROOT / "data/interim/desi_dr1_quality_selection_flags.parquet"
    cols = ["MWSALL_ROW", "TARGETID", "GAIA_SOURCE_ID", "GAIA_SOURCE_ID_VALID", "SP_SUCCESS", "SP_BESTGRID",
            "SN_B", "SN_R", "SN_Z"] + [f"{s}_{p}{e}" for s in ("RVS", "SP") for p in P for e in ("", "_ERR")]
    s = {k: np.asarray(v) for k, v in pq.read_table(snp, columns=cols).to_pydict().items()}
    fc = ["MWSALL_ROW", "TARGETID", "REGIME", "SELECTED", "GAIA_AG_GSPPHOT"] + [f"PASS_{i:02d}" for i in range(14)]
    f = {k: np.asarray(v) for k, v in pq.read_table(flp, columns=fc).to_pydict().items()}
    assert np.array_equal(s["MWSALL_ROW"], f["MWSALL_ROW"]) and np.array_equal(s["TARGETID"], f["TARGETID"])
    PASS = {i: f[f"PASS_{i:02d}"].astype(bool) for i in range(14)}
    allpass = np.all([PASS[i] for i in range(14)], 0)
    sel = f["SELECTED"].astype(bool)
    rep = {"selection_reconstruction_AND_PASS00_13_equals_SELECTED": bool(np.array_equal(allpass, sel))}
    reg = f["REGIME"].astype(str)
    cool = reg == "cool"
    pre_gaia = cool & PASS[0] & PASS[1] & PASS[2]
    parent = pre_gaia & PASS[3] & PASS[4]
    rep["parent"] = {"cool_D01": int(cool.sum()), "cool_after_warn_star_primary": int(pre_gaia.sum()),
                     "cool_after_gaia_(parent)": int(parent.sum()),
                     "lost_at_gaia": int((pre_gaia & ~parent).sum())}
    v = {f"{src}_{p}{e}": np.asarray(s[f"{src}_{p}{e}"], float) for src in ("RVS", "SP") for p in P for e in ("", "_ERR")}
    T, g, fe = v["RVS_TEFF"], v["RVS_LOGG"], v["RVS_FEH"]
    succ = np.asarray(s["SP_SUCCESS"]) == 1
    d, E, testable = {}, {}, {}
    for p in P:
        a, b, ea, eb = v[f"RVS_{p}"], v[f"SP_{p}"], v[f"RVS_{p}_ERR"], v[f"SP_{p}_ERR"]
        with np.errstate(invalid="ignore"):
            testable[p] = np.isfinite(a) & np.isfinite(b) & np.isfinite(ea) & np.isfinite(eb) & (ea > 0) & (eb > 0)
            d[p], E[p] = b - a, ea ** 2 + eb ** 2
    teff_applies = T < 10000

    # ------------------------------------------------------------------ step 2: audit of SP status
    sp_vals = np.asarray(s["SP_SUCCESS"])
    aud = {"SP_SUCCESS_values_in_parent": {str(k): int(n) for k, n in zip(*np.unique(sp_vals[parent], return_counts=True))},
           "per_parameter": {}}
    with np.errstate(invalid="ignore"):
        sentinel = v["SP_FEH"] == -10
        edge = {"FEH": (v["SP_FEH"] <= -3.99) | (v["SP_FEH"] >= 0.99),
                "ALPHAFE": (v["SP_ALPHAFE"] <= -0.39) | (v["SP_ALPHAFE"] >= 1.19),
                "LOGG": (v["SP_LOGG"] <= -0.49) | (v["SP_LOGG"] >= 5.49)}
    aud["sentinel_SP_FEH_-10"] = {"all": int((parent & sentinel).sum()), "successful": int((parent & sentinel & succ).sum())}
    for p in P:
        aud["per_parameter"][p] = {
            "testable": int((parent & testable[p]).sum()), "testable_successful": int((parent & testable[p] & succ).sum()),
            "testable_non_successful": int((parent & testable[p] & ~succ).sum()),
            "current_pass_among_non_successful_testable": float(np.mean(PASS[{"LOGG": 5, "FEH": 6, "ALPHAFE": 7, "TEFF": 8}[p]][parent & testable[p] & ~succ])),
            "SP_grid_edge_successful": int((parent & succ & edge[p]).sum()) if p in edge else None,
            "median_err_RVS_successful": float(np.nanmedian(v[f"RVS_{p}_ERR"][parent & succ & testable[p]])),
            "median_err_SP_successful": float(np.nanmedian(v[f"SP_{p}_ERR"][parent & succ & testable[p]]))}
    bg = np.asarray(s["SP_BESTGRID"]).astype(str)
    R = regions(T, g, fe)
    aud["by_region"] = {}
    for rn, rm in R.items():
        m = parent & rm
        u, c = np.unique(bg[m & succ], return_counts=True)
        aud["by_region"][rn] = {"n": int(m.sum()), "successful_frac": float(succ[m].mean()) if m.any() else None,
                                "joint_testable_successful_frac": float((succ & testable["LOGG"] & testable["FEH"] & testable["ALPHAFE"] & testable["TEFF"])[m].mean()) if m.any() else None,
                                "bestgrid_successful": dict(zip(u.tolist(), c.astype(int).tolist()))}
    rep["audit"] = aud

    # ------------------------------------------------------------------ hold-out split by source
    gid = np.where(np.asarray(s["GAIA_SOURCE_ID_VALID"]).astype(bool), np.asarray(s["GAIA_SOURCE_ID"], np.int64),
                   -np.asarray(s["TARGETID"], np.int64))
    ug = np.unique(gid[parent])
    rng = np.random.default_rng(SEED)
    tr_groups = set(rng.permutation(ug)[: ug.size // 2].tolist())
    train_any = parent & np.isin(gid, np.fromiter(tr_groups, np.int64))
    test_any = parent & ~train_any
    rep["split"] = {"groups": int(ug.size), "train_rows": int(train_any.sum()), "test_rows": int(test_any.sum()),
                    "groups_in_both": 0}

    # ------------------------------------------------------------------ step 3: calibration per parameter
    calib, coef_rows = {}, []
    for p in P:
        tr = train_any & succ & testable[p] & (teff_applies if p == "TEFF" else True)
        tabs = calibrate(d[p], E[p], T, g, fe, tr)
        calib[p] = assign(tabs, T, g, fe)
        for i, tab in enumerate(tabs):
            for k, r in tab.iterrows():
                coef_rows.append({"model_id": "R2_unsplit", "parameter": p, "level": i, "key": int(k), **r.to_dict()})
    pd.DataFrame(coef_rows).to_csv(OUT / "14_cell_coefficients_R2_unsplit.csv", index=False)

    # ------------------------------------------------------------------ step 4: the three rules
    rules = {}
    for name in ("R0", "R1", "R2"):
        pp = {}
        for p in P:
            c = calib[p]
            cal = c["level"] >= 0
            with np.errstate(invalid="ignore"):
                if name == "R0":
                    ok = np.abs(d[p]) <= K * np.sqrt(E[p])
                elif name == "R1":
                    ok = np.where(cal, np.abs(d[p] - c["m"]) <= K * np.sqrt(E[p]), np.abs(d[p]) <= K * np.sqrt(E[p]))
                else:
                    ok = np.where(cal, np.abs(d[p] - c["m"]) <= K * np.sqrt(c["a"] ** 2 * E[p] + c["tau"] ** 2),
                                  np.abs(d[p]) <= K * np.sqrt(E[p]))
            ok = testable[p] & ok
            if p == "TEFF":
                ok = ok | ~teff_applies
            pp[p] = ok
        pp["joint"] = pp["TEFF"] & pp["LOGG"] & pp["FEH"] & pp["ALPHAFE"]
        rules[name] = pp
    cur = PASS[5] & PASS[6] & PASS[7] & PASS[8]
    rep["R0_reproduces_current_D27_on_parent"] = bool(np.array_equal(rules["R0"]["joint"][parent], cur[parent]))

    # ------------------------------------------------------------------ step 5: hold-out evaluation
    ev = {}
    for rn, rm in {"all": np.ones_like(parent), **R}.items():
        e = {}
        for name in rules:
            m = test_any & rm
            e[name] = {"n": int(m.sum()), **{p: float(rules[name][p][m].mean()) if m.any() else None for p in P + ["joint"]},
                       "joint_successful": float(rules[name]["joint"][m & succ].mean()) if (m & succ).any() else None,
                       "joint_non_successful": float(rules[name]["joint"][m & ~succ].mean()) if (m & ~succ).any() else None}
        cz = {}
        for p in P:
            c = calib[p]
            m = test_any & rm & succ & testable[p] & (c["level"] >= 0) & (teff_applies if p == "TEFF" else True)
            if m.sum() >= 20:
                with np.errstate(invalid="ignore"):
                    z1 = (d[p][m] - c["m"][m]) / np.sqrt(E[p][m])
                    z2 = (d[p][m] - c["m"][m]) / np.sqrt(c["a"][m] ** 2 * E[p][m] + c["tau"][m] ** 2)
                    z0 = d[p][m] / np.sqrt(E[p][m])
                cz[p] = {"n": int(m.sum()), "median_z_R0": float(np.median(z0)), "median_z_R2": float(np.median(z2)),
                         "robust_sigma_z_R0": mad(z0), "robust_sigma_z_R1": mad(z1), "robust_sigma_z_R2": mad(z2),
                         "frac_abs_z_le3_R0": float(np.mean(np.abs(z0) <= 3)), "frac_abs_z_le3_R2": float(np.mean(np.abs(z2) <= 3)),
                         "uncalibrated_frac_of_testable_successful": float(np.mean(c["level"][test_any & rm & succ & testable[p]] < 0))}
        e["calibration_test_successful"] = cz
        ev[rn] = e
    rep["holdout_test"] = ev

    # ------------------------------------------------------------------ dependence and axis stability
    dep = {}
    snr = np.asarray(s["SN_R"], float)
    for rn in ("cool_giant(T<5000,g<3.5)", "dwarf_5000_7000(g>=3.5)"):
        rm = R[rn] & train_any & succ
        dep[rn] = {}
        for p in ("LOGG", "FEH"):
            m = rm & testable[p] & (calib[p]["level"] >= 0)
            r = d[p][m] - calib[p]["m"][m]
            t = np.quantile(snr[m], [1 / 3, 2 / 3]) if m.sum() > 30 else None
            if t is not None:
                bins = np.digitize(snr[m], t)
                dep[rn][p] = {"median_resid_by_SN_R_tertile": [float(np.median(r[bins == i])) for i in range(3)],
                              "median_resid_by_bestgrid": {b: float(np.median(r[bg[m] == b])) for b in np.unique(bg[m]) if (bg[m] == b).sum() >= 30}}
    rep["dependence_after_offset"] = dep
    stab = {}
    for p in ("LOGG", "FEH"):
        tr = train_any & succ & testable[p]
        tabs_sp = calibrate(d[p], E[p], v["SP_TEFF"], v["SP_LOGG"], v["SP_FEH"], tr)
        csp = assign(tabs_sp, v["SP_TEFF"], v["SP_LOGG"], v["SP_FEH"])
        stab[p] = {}
        for rn, rm in R.items():
            m = test_any & rm & succ & testable[p] & (calib[p]["level"] >= 0) & (csp["level"] >= 0)
            if m.sum() >= 20:
                diff = calib[p]["m"][m] - csp["m"][m]
                stab[p][rn] = {"n": int(m.sum()), "median_offset_rvs_axes": float(np.median(calib[p]["m"][m])),
                               "median_offset_sp_axes": float(np.median(csp["m"][m])),
                               "median_abs_diff": float(np.median(np.abs(diff)))}
    rep["axis_stability_SP_vs_RVS_coordinates"] = stab

    # ------------------------------------------------------------------ step 6: independent log g check
    from astropy.io import fits
    rows = np.asarray(s["MWSALL_ROW"], np.int64)
    with fits.open(CATALOG, memmap=True) as h:
        G = {c: np.asarray(h["GAIA"].data[c])[rows].astype(float) for c in GAIA_COLS}
    AG = np.asarray(f["GAIA_AG_GSPPHOT"], float)
    good_plx = G["PARALLAX_OVER_ERROR"] > 10
    la_rvs = np.where(good_plx, logg_astro(T, G["PHOT_G_MEAN_MAG"], G["PARALLAX"], AG), np.nan)
    la_sp = np.where(good_plx, logg_astro(v["SP_TEFF"], G["PHOT_G_MEAN_MAG"], G["PARALLAX"], AG), np.nan)
    ind = {}
    for rn, rm in R.items():
        for lab, m in (("passes_R0", parent & rm & succ & rules["R0"]["joint"]),
                       ("fails_R0_passes_R2", parent & rm & ~rules["R0"]["joint"] & rules["R2"]["joint"]),
                       ("fails_R2", parent & rm & succ & ~rules["R2"]["joint"]),
                       ("non_successful_SP", parent & rm & ~succ)):
            mm = m & np.isfinite(la_rvs) & np.isfinite(la_sp) & np.isfinite(v["SP_LOGG"])
            if mm.sum() >= 20:
                ind.setdefault(rn, {})[lab] = {
                    "n": int(mm.sum()), "median_RVS_minus_astro": float(np.median(g[mm] - la_rvs[mm])),
                    "robust_sigma_RVS_minus_astro": mad(g[mm] - la_rvs[mm]),
                    "median_SP_minus_astro": float(np.median(v["SP_LOGG"][mm] - la_sp[mm])),
                    "robust_sigma_SP_minus_astro": mad(v["SP_LOGG"][mm] - la_sp[mm]),
                    "frac_RVS_closer": float(np.mean(np.abs(g[mm] - la_rvs[mm]) < np.abs(v["SP_LOGG"][mm] - la_sp[mm])))}
    rep["independent_logg_astrometric"] = {"note": "CONDITIONAL Gaia-proxy diagnostic (REC-R3), not independent truth; mass 1 Msun; BC_G Andrae+2018 4000-8000 K branch only (REC-R2); parallax_over_error > 10; no zero-point correction; broad R2 cohorts (see gaia_proxy_conditional_diagnostics for the REC cohorts)",
                                           "by_region": ind}

    # ------------------------------------------------------------------ coverage, proposed membership
    base_other = np.all([PASS[i] for i in (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)], 0)
    # success-only variants: the SP comparison counts only when SP_SUCCESS == 1 (non-successful -> fail)
    for name in ("R0", "R1", "R2"):
        rules[name + "s"] = {k: x & succ for k, x in rules[name].items()}
    proposed = {}
    for name in ("R0s", "R1", "R2", "R1s", "R2s"):
        new_cool = rules[name]["joint"]
        newsel = base_other & np.where(cool, new_cool, PASS[5] & PASS[6] & PASS[7] & PASS[8])
        proposed[name] = newsel
        rep.setdefault("final_selection_effect", {})[name] = {
            "current_selected": int(sel.sum()), "proposed_selected": int(newsel.sum()),
            "added": int((newsel & ~sel).sum()), "removed": int((~newsel & sel).sum()),
            "by_region_cool_current_vs_proposed": {rn: [int((sel & cool & rm).sum()), int((newsel & cool & rm).sum())] for rn, rm in R.items()},
            "hot_unchanged": bool(np.array_equal(newsel & ~cool, sel & ~cool))}
    # ---- R2g: cells additionally split by SP_BESTGRID (residual offsets depend on the SP grid)
    gcode = np.unique(bg, return_inverse=True)[1].astype(np.int64)
    def keyg(Tx, gx, fx, lev):
        k = cell_keys(Tx, gx, fx, lev)
        return np.where(k >= 0, k + gcode * 10 ** 10, -1)
    calg, gcoef = {}, []
    gnames = np.unique(bg)
    for p in P:
        tr = train_any & succ & testable[p] & (teff_applies if p == "TEFF" else True)
        tabs_g = calibrate(d[p], E[p], T, g, fe, tr, keyfun=keyg)
        calg[p] = assign(tabs_g, T, g, fe, keyfun=keyg)
        for i, tab in enumerate(tabs_g):
            for k, r in tab.iterrows():
                gc, cell = divmod(int(k), 10 ** 10)
                gcoef.append({"model_id": "R2G_REC_v1", "parameter": p, "level": i, "key": int(k),
                              "grid_code": gc, "grid_name": str(gnames[gc]), "cell_key": cell, **r.to_dict()})
    gdf = pd.DataFrame(gcoef)
    gdf.to_csv(OUT / "14_cell_coefficients_R2G_REC.csv", index=False)
    rep["calibration_export"] = {
        "R2G_REC_v1": "reports/14_agreement_study/14_cell_coefficients_R2G_REC.csv (used by REC)",
        "R2_unsplit": "reports/14_agreement_study/14_cell_coefficients_R2_unsplit.csv (R1/R2/R2s only)",
        "grid_map": {int(i): str(n) for i, n in enumerate(gnames)},
        "cell_geometry": {"origin": ORIGIN, "levels_finest_first": LEVELS,
                          "cell_key": "(floor((Teff-2500)/dT)*1000 + floor((logg+1)/dg))*1000 + floor((FeH+5)/dFe) [0 if level has no FeH]",
                          "R2G_key": "cell_key + grid_code*1e10 (grid_code = index of SP_BESTGRID in grid_map)"},
        "assignment": "finest level whose (key) has >= MIN_N training rows; none -> fallback to R0 (|d| <= 3 sqrt(E))",
        "min_n": MIN_N, "train": "half of the source groups (Gaia SOURCE_ID if valid else -TARGETID), numpy default_rng(42) permutation",
        "rule": "pass_p = testable & |d - m| <= 3 sqrt(a^2 E + tau^2); Teff exempt where RVS Teff >= 10000; REC = R2G & SP_SUCCESS for RVS logg >= 3.5, else R0 & SP_SUCCESS; cool regime only"}
    pp = {}
    for p in P:
        c = calg[p]
        cal = c["level"] >= 0
        with np.errstate(invalid="ignore"):
            ok = np.where(cal, np.abs(d[p] - c["m"]) <= K * np.sqrt(c["a"] ** 2 * E[p] + c["tau"] ** 2),
                          np.abs(d[p]) <= K * np.sqrt(E[p]))
        ok = testable[p] & ok
        pp[p] = (ok | ~teff_applies) if p == "TEFF" else ok
    pp["joint"] = pp["TEFF"] & pp["LOGG"] & pp["FEH"] & pp["ALPHAFE"]
    rules["R2g"] = pp
    rules["R2gs"] = {k: x & succ for k, x in pp.items()}
    lowg = g < 3.5
    rules["REC"] = {k: np.where(lowg, rules["R0s"][k], rules["R2gs"][k]) for k in pp}
    for name in ("R2gs", "REC"):
        newsel = base_other & np.where(cool, rules[name]["joint"], PASS[5] & PASS[6] & PASS[7] & PASS[8])
        proposed[name] = newsel
        rep["final_selection_effect"][name] = {
            "current_selected": int(sel.sum()), "proposed_selected": int(newsel.sum()),
            "added": int((newsel & ~sel).sum()), "removed": int((~newsel & sel).sum()),
            "by_region_cool_current_vs_proposed": {rn: [int((sel & cool & rm).sum()), int((newsel & cool & rm).sum())] for rn, rm in R.items()},
            "hot_unchanged": bool(np.array_equal(newsel & ~cool, sel & ~cool))}
    cg = {}
    for rn, rm in {"all": np.ones_like(parent), **R}.items():
        cg[rn] = {}
        for p in P:
            c = calg[p]
            m = test_any & rm & succ & testable[p] & (c["level"] >= 0) & (teff_applies if p == "TEFF" else True)
            if m.sum() >= 20:
                with np.errstate(invalid="ignore"):
                    z = (d[p][m] - c["m"][m]) / np.sqrt(c["a"][m] ** 2 * E[p][m] + c["tau"][m] ** 2)
                cg[rn][p] = {"n": int(m.sum()), "median_z": float(np.median(z)), "robust_sigma_z": mad(z),
                             "frac_abs_z_le3": float(np.mean(np.abs(z) <= 3))}
    rep["holdout_R2g_calibration"] = cg
    # held-out pass fractions of the success-only variants
    rep["holdout_success_only"] = {rn: {nm: float(rules[nm]["joint"][test_any & rm].mean()) for nm in ("R0s", "R1s", "R2s", "R2gs", "REC")}
                                   for rn, rm in {"all": np.ones_like(parent), **R}.items()}
    # ---- REC-R1: rebuild SELECTED_REC from the EXPORTED R2G table only (plus source columns)
    ex_df = pd.read_csv(OUT / "14_cell_coefficients_R2G_REC.csv")
    gmap = {v_: k_ for k_, v_ in rep["calibration_export"]["grid_map"].items()}
    gcode2 = np.array([gmap[x] for x in bg], np.int64)
    def keyx(Tx, gx, fx, lev):
        k = cell_keys(Tx, gx, fx, lev)
        return np.where(k >= 0, k + gcode2 * 10 ** 10, -1)
    rp = {}
    for p in P:
        sub = ex_df[ex_df.parameter == p]
        tabs_x = [sub[sub.level == i].set_index("key")[["n", "m", "sig", "m_err", "a", "tau", "mode"]] for i in range(len(LEVELS))]
        c = assign(tabs_x, T, g, fe, keyfun=keyx)
        with np.errstate(invalid="ignore"):
            ok = np.where(c["level"] >= 0, np.abs(d[p] - c["m"]) <= K * np.sqrt(c["a"] ** 2 * E[p] + c["tau"] ** 2),
                          np.abs(d[p]) <= K * np.sqrt(E[p]))
        ok = testable[p] & ok
        rp[p] = (ok | ~teff_applies) if p == "TEFF" else ok
    r0s = {p: rules["R0s"][p] for p in P}
    rec_x = np.where(g < 3.5, np.all([r0s[p] for p in P], 0), np.all([rp[p] for p in P], 0) & succ)
    sel_x = base_other & np.where(cool, rec_x, PASS[5] & PASS[6] & PASS[7] & PASS[8])
    rep["calibration_export"]["reconstruction_from_export"] = {
        "selected": int(sel_x.sum()), "differing_flags_vs_SELECTED_REC": int((sel_x != proposed["REC"]).sum())}
    if (sel_x != proposed["REC"]).any():
        raise RuntimeError("exported REC calibration does not reproduce SELECTED_REC")

    # ---- REC-R3: conditional Gaia-proxy diagnostics on the ACTUAL REC cohorts, with sensitivity
    pz = G["PARALLAX_OVER_ERROR"]
    variants = {"base(M=1,zp=0,AG=GSP,plx/err>10)": dict(mass=1.0, zp=0.0, ag=AG, thr=10),
                "mass=1.5": dict(mass=1.5, zp=0.0, ag=AG, thr=10),
                "plx_zp=+0.017mas": dict(mass=1.0, zp=PLX_ZP_GLOBAL, ag=AG, thr=10),
                "AG=0": dict(mass=1.0, zp=0.0, ag=np.zeros_like(AG), thr=10),
                "plx/err>5": dict(mass=1.0, zp=0.0, ag=AG, thr=5), "plx/err>20": dict(mass=1.0, zp=0.0, ag=AG, thr=20)}
    recsel = proposed["REC"]
    cohorts = {"REC_kept": sel & recsel & cool, "REC_added": recsel & ~sel & cool, "REC_removed": sel & ~recsel & cool,
               "giants_all": parent & R["cool_giant(T<5000,g<3.5)"]}
    diag = {}
    for vn, vv in variants.items():
        lr = np.where(pz > vv["thr"], logg_astro(T, G["PHOT_G_MEAN_MAG"], G["PARALLAX"], vv["ag"], vv["mass"], vv["zp"]), np.nan)
        ls = np.where(pz > vv["thr"], logg_astro(v["SP_TEFF"], G["PHOT_G_MEAN_MAG"], G["PARALLAX"], vv["ag"], vv["mass"], vv["zp"]), np.nan)
        lr_x = np.where(pz > vv["thr"], logg_astro(v["SP_TEFF"], G["PHOT_G_MEAN_MAG"], G["PARALLAX"], vv["ag"], vv["mass"], vv["zp"]), np.nan)
        diag[vn] = {}
        for cn, cm in cohorts.items():
            for sl, sm in (("successful", succ), ("non_successful", ~succ)):
                m = cm & sm
                q = m & np.isfinite(lr) & np.isfinite(ls) & np.isfinite(v["SP_LOGG"])
                e = {"n_cohort": int(m.sum()), "n_with_proxy": int(q.sum()),
                     "n_excluded_teff_outside_bc_domain": int((m & (pz > vv["thr"]) & ~(np.isfinite(lr) & np.isfinite(ls))).sum())}
                if q.sum() >= 20:
                    for lab, y, x in (("RVS", g, lr), ("SP", v["SP_LOGG"], ls), ("RVS_with_SP_Teff_proxy", g, lr_x)):
                        dd = y[q] - x[q]
                        s_ = mad(dd)
                        e[lab] = {"median": float(np.median(dd)), "median_err": float(1.2533 * s_ / np.sqrt(q.sum())), "robust_sigma": s_}
                diag[vn][f"{cn}|{sl}"] = e
    rep["gaia_proxy_conditional_diagnostics"] = {
        "status": "conditional Gaia-based consistency diagnostics, not independent validation (REC-R3): the proxy uses the pipeline Teff, an assumed mass, GSP-Phot A_G and a DR2-era BC on DR3 G; GSP-Phot labels share Gaia inputs; [M/H] is not [Fe/H]; [alpha/Fe] is not tested",
        "bc_domain_K": BC_DOMAIN, "variants": diag}

    # ---- REC-R4: representative giants for later inspection, both SP success states (no spectra here)
    ex_rows = []
    for sl, sm in (("successful", succ), ("non_successful", ~succ)):
        gi = parent & R["cool_giant(T<5000,g<3.5)"] & sm
        idx = np.flatnonzero(gi)
        pick = idx[np.linspace(0, idx.size - 1, min(20, idx.size)).round().astype(int)] if idx.size else idx
        ex_rows.append(pd.DataFrame({"SP_STATUS": sl, "TARGETID": np.asarray(s["TARGETID"])[pick], "MWSALL_ROW": rows[pick],
                                     "RVS_TEFF": T[pick], "RVS_LOGG": g[pick], "RVS_FEH": fe[pick], "SP_TEFF": v["SP_TEFF"][pick],
                                     "SP_LOGG": v["SP_LOGG"][pick], "SP_FEH": v["SP_FEH"][pick], "SP_BESTGRID": bg[pick],
                                     "PARALLAX_OVER_ERROR": pz[pick], "LOGG_PROXY_RVS_TEFF": la_rvs[pick], "LOGG_PROXY_SP_TEFF": la_sp[pick],
                                     "passes_R0": rules["R0"]["joint"][pick], "passes_REC": rules["REC"]["joint"][pick]}))
    exdf = pd.concat(ex_rows)
    exdf.to_csv(OUT / "14_giant_examples.csv", index=False)
    rep["giant_examples"] = {"n": int(len(exdf)), "by_status": exdf.SP_STATUS.value_counts().to_dict(),
                             "selection": "evenly spaced in catalogue order within each SP status, up to 20 each; no parallax requirement; spectra not retrieved"}

    # proposed membership (versioned; NOT the adopted selection)
    memb = {"MWSALL_ROW": rows, "TARGETID": np.asarray(s["TARGETID"], np.int64), "SELECTED_CURRENT": sel,
            **{f"SELECTED_{nm}": proposed[nm] for nm in proposed}, "REGIME": reg, "SP_SUCCESS": succ,
            "SP_BESTGRID": bg,
            **{f"OFFSET_{p}_R2": calib[p]["m"] for p in P}, **{f"SCALE_A_{p}_R2": calib[p]["a"] for p in P},
            **{f"SCALE_TAU_{p}_R2": calib[p]["tau"] for p in P}, **{f"CELL_LEVEL_{p}_R2": calib[p]["level"] for p in P},
            **{f"OFFSET_{p}_R2G": calg[p]["m"] for p in P}, **{f"SCALE_A_{p}_R2G": calg[p]["a"] for p in P},
            **{f"SCALE_TAU_{p}_R2G": calg[p]["tau"] for p in P}, **{f"CELL_LEVEL_{p}_R2G": calg[p]["level"] for p in P}}
    mprov = {"sample_type": "PROPOSED agreement-study membership v2 (diagnostic; adopted selection unchanged; *_R2 = unsplit calibration, *_R2G = calibration used by REC)",
             "rules": "R0 current D-27; R1 local offset; R2 local offset + scale; R2g cells also split by SP_BESTGRID; suffix s = SP_SUCCESS==1 required; REC = R2gs for RVS log g >= 3.5, R0s below",
             "train_seed": SEED, "min_n": MIN_N, "levels": LEVELS}
    mprov["manifest_sha256_content"] = cat.manifest_digest(memb)
    mpath = ROOT / "data/interim/desi_dr1_agreement_study_v2_membership.parquet"
    cat.write_manifest(memb, mprov, mpath)
    rep["proposed_membership"] = {"path": str(mpath.relative_to(ROOT)), "content_digest": mprov["manifest_sha256_content"]}
    np.savez_compressed(ROOT / "data/interim/agreement_study_v1_arrays.npz", T=T, g=g, fe=fe, al=v["RVS_ALPHAFE"], parent=parent, sel=sel,
                        R1=proposed["R1"], R2=proposed["R2"], R2s=proposed["R2s"], R0s=proposed["R0s"], REC=proposed["REC"], al_d=d["ALPHAFE"], cool=cool, succ=succ, la_rvs=la_rvs, la_sp=la_sp,
                        sp_logg=v["SP_LOGG"], d_logg=d["LOGG"], m_logg=calib["LOGG"]["m"], tid=np.asarray(s["TARGETID"]))
    (OUT / "14_agreement_summary.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps({k: rep[k] for k in ("selection_reconstruction_AND_PASS00_13_equals_SELECTED", "parent",
                                          "R0_reproduces_current_D27_on_parent", "split", "final_selection_effect")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
