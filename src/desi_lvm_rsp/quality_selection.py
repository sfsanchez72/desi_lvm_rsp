"""Milestone 2: user-approved quality, Gaia and SP/RVS-consistency selection (2026-11-14).

Applied to the D-01 S/N-selected intermediate sample (``sn_selection``), as pure row filters:

* D-02  ``RVS_WARN == 0`` and ``RR_SPECTYPE == 'STAR'``;
* D-03  ``PRIMARY == True`` (no highest-S/N choice, no Gaia-source de-duplication);
* D-26  Gaia DR3 GSP-Phot ``DISTANCE_GSPPHOT`` finite and > 0, ``AG_GSPPHOT`` finite and >= 0
        (no uncertainty thresholds; the attenuation is carried, never applied to spectra);
* D-04  final parameters and uncertainties are RVS (RVSpecFit) values; SP (FERRE) is used only
        for the consistency check below;
* D-27  operational SP/RVS consistency, for each of LOGG, FEH, ALPHAFE::

            finite values, finite errors > 0, and |SP - RVS| <= n_sigma * sqrt(err_SP^2 + err_RVS^2)

        with n_sigma = 3 (no offset removed).  Linear-K TEFF is tested the same way only where
        RVS TEFF < 10 000 K; stars with RVS TEFF >= 10 000 K are exempt from the TEFF test but
        must pass the others.  A non-finite RVS TEFF cannot be placed relative to the 10 000 K
        boundary and fails the TEFF check.  This is an operational consistency criterion; no
        independent statistical significance is claimed.

D-28 hot-star regime (approved 2026-11-14; supersedes D-04/D-26/D-27 for hot stars only):

* HOT  = (RVS TEFF finite >= 10 000 K) OR (SP_SUCCESS == 1 and SP TEFF finite >= 10 000 K);
  COOL = not HOT (cool stars keep every requirement above, unchanged).
* HOT_SP (SP-sourced) = HOT and SP_SUCCESS == 1 and SP TEFF >= 15 000 K (beyond the RVS grid):
  final TEFF, LOGG (+errors) from SP; final FEH, ALPHAFE (+errors) from RVS (user choice; RVS fits
  of these stars typically sit at RVS grid edges, so these metallicities are of doubtful
  reliability).  SP_SUCCESS == 1 replaces RVS_WARN == 0; STAR and PRIMARY still apply; the four
  final values must be finite with finite errors > 0.
* HOT_RVS = HOT and not HOT_SP: final parameters from RVS; RVS_WARN == 0, STAR, PRIMARY; the four
  RVS values must be finite with finite errors > 0.
* All HOT stars: no Gaia distance/attenuation requirement (values carried when present) and no
  SP/RVS consistency tests.

D-29 final-parameter edge cut (approved 2026-11-14; all regimes): reject a star if its FINAL
[Fe/H] <= -3.999 or >= 0.999, or FINAL [alpha/Fe] > 1.15 or < -0.39 (RVS grid limits are
-4/+1 and -0.4/+1.2; pegged fits are stored at e.g. -3.999..., so the [Fe/H] bounds are
inclusive near the edge).  No log g or Teff edge cut.

D-30 hot low-alpha cut (approved 2026-11-14; user judgement that this group does not follow the
trends of the rest of the sample): reject a star if FINAL TEFF > 10 000 K and FINAL [alpha/Fe] < 0.3
(both strict).

Not applied: SP_SUCCESS (except as the D-28 hot-star rules above), log g/Teff grid-edge rejection, parallax
quality, extinction correction, coverage subsampling (D-25) or any other requirement.

The Gaia fields are read from the original catalogue's GAIA extension by catalogue row
(``MWSALL_ROW``); GAIA has no TARGETID.  ``gaia_association`` verifies that association as far
as the catalogue allows (see its docstring).
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass

import numpy as np

from . import catalog as cat

GAIA_READ = ("SOURCE_ID", "RA", "DEC", "REF_EPOCH", "PMRA", "PMDEC", "EBV",
             "DISTANCE_GSPPHOT", "DISTANCE_GSPPHOT_LOWER", "DISTANCE_GSPPHOT_UPPER",
             "AG_GSPPHOT", "AG_GSPPHOT_LOWER", "AG_GSPPHOT_UPPER")
GAIA_KEEP = ("DISTANCE_GSPPHOT", "DISTANCE_GSPPHOT_LOWER", "DISTANCE_GSPPHOT_UPPER",
             "AG_GSPPHOT", "AG_GSPPHOT_LOWER", "AG_GSPPHOT_UPPER")
CONSISTENCY_PARAMS = ("LOGG", "FEH", "ALPHAFE", "TEFF")
SAMPLE_TYPE = ("Quality/Gaia/SP-RVS-consistency-selected candidate sample with hot-star regime "
               "final-parameter edge cut and hot low-alpha cut (D-01, D-02, D-03, D-04, D-26..D-30 approved); "
               "coverage subsampling (D-25) and "
               "clustering NOT applied")
FINAL_PARAMS = ("TEFF", "LOGG", "FEH", "ALPHAFE")


@dataclass(frozen=True)
class QualityConfig:
    rvs_warn_zero: bool = True
    rr_spectype: str = "STAR"
    primary_only: bool = True
    distance_gt: float = 0.0          # DISTANCE_GSPPHOT finite and >  this
    ag_ge: float = 0.0                # AG_GSPPHOT finite and >= this
    n_sigma: float = 3.0              # |SP-RVS| <= n_sigma * hypot(err_SP, err_RVS)
    teff_test_below_k: float = 10000.0   # cool-star TEFF test only where RVS TEFF < this
    # D-41: SP-RVS consistency mode.  "fixed_sigma" = D-27 (above); "adaptive_plane" = local
    # offset and robust spread of SP-RVS per cell of its own plane, reject |d - m| > k * s
    consistency_mode: str = "fixed_sigma"
    adaptive_k: float = 2.0
    adaptive_min_n: int = 30
    # D-28 hot-star regime
    hot_teff_k: float = 10000.0          # HOT: RVS TEFF >= this, or SP_SUCCESS==1 & SP TEFF >= this
    hot_sp_param_teff_k: float = 15000.0  # HOT_SP: SP_SUCCESS==1 & SP TEFF >= this
    hot_sp_params_from_sp: tuple = ("TEFF", "LOGG")   # the rest from RVS
    # D-29 final-parameter edge cut (reject if any holds)
    edge_feh_le: float = -3.999          # FINAL_FEH <= this
    edge_feh_ge: float = 0.999           # FINAL_FEH >= this
    edge_alphafe_gt: float = 1.15        # FINAL_ALPHAFE > this
    edge_alphafe_lt: float = -0.39       # FINAL_ALPHAFE < this
    # D-30 hot low-alpha cut (reject if both hold)
    hotlow_teff_gt: float = 10000.0      # FINAL_TEFF > this
    hotlow_alphafe_lt: float = 0.3       # FINAL_ALPHAFE < this

    @classmethod
    def from_config(cls, sel):
        q, g, c = sel["quality_policy"], sel["gaia_requirements"], sel["sp_consistency"]
        h, e, hl = sel["hot_regime"], sel["final_edge_cut"], sel["hot_low_alpha_cut"]
        if sel.get("primary_policy") != "PRIMARY":
            raise ValueError("selection.primary_policy must be 'PRIMARY' (approved D-03)")
        if sel.get("parameter_source") != "RVS":
            raise ValueError("selection.parameter_source must be 'RVS' (approved D-04)")
        sp_from = tuple(h["sp_sourced_params_from_sp"])
        if not set(sp_from) <= set(FINAL_PARAMS) or "TEFF" not in sp_from:
            raise ValueError("hot_regime.sp_sourced_params_from_sp must include TEFF and be a subset "
                             f"of {FINAL_PARAMS}")
        if float(h["teff_k"]) != float(c["teff_test_below_k"]):
            raise ValueError("hot_regime.teff_k must equal sp_consistency.teff_test_below_k")
        if h.get("gaia_required", False) or h.get("consistency_required", False):
            raise ValueError("approved D-28: hot stars have no Gaia or consistency requirement")
        return cls(rvs_warn_zero=bool(q["rvs_warn_zero"]), rr_spectype=str(q["rr_spectype"]),
                   primary_only=True, distance_gt=float(g["distance_gspphot_gt"]),
                   ag_ge=float(g["ag_gspphot_ge"]), n_sigma=float(c["n_sigma"]),
                   teff_test_below_k=float(c["teff_test_below_k"]), hot_teff_k=float(h["teff_k"]),
                   consistency_mode=str(c.get("mode", "fixed_sigma")), adaptive_k=float(c.get("k_sigma", 2.0)),
                   adaptive_min_n=int(c.get("min_n", 30)),
                   hot_sp_param_teff_k=float(h["sp_sourced_teff_k"]), hot_sp_params_from_sp=sp_from,
                   edge_feh_le=float(e["feh_le"]), edge_feh_ge=float(e["feh_ge"]),
                   edge_alphafe_gt=float(e["alphafe_gt"]), edge_alphafe_lt=float(e["alphafe_lt"]),
                   hotlow_teff_gt=float(hl["teff_gt"]), hotlow_alphafe_lt=float(hl["alphafe_lt"]))


# ----------------------------------------------------------------------------- Gaia fields
def read_gaia_rows(catalog_path, rows, chunk_rows=500_000):
    """GAIA columns ``GAIA_READ`` at catalogue ``rows`` (strictly increasing), plus metadata.

    Also returns ``FIBERMAP_EBV`` (FIBERMAP is TARGETID-verified) for the association check.
    Reads only the needed row ranges (chunked memmap).  Returns (dict of arrays, metadata dict
    with TFORM/TUNIT/TNULL per column and the extension row count)."""
    rows = np.asarray(rows, np.int64)
    if rows.size and np.any(np.diff(rows) <= 0):
        raise ValueError("rows must be strictly increasing")
    fits = cat._fits()
    out = {c: np.empty(rows.size, np.int64 if c == "SOURCE_ID" else float) for c in GAIA_READ}
    out["FIBERMAP_EBV"] = np.empty(rows.size, float)
    out["FIBERMAP_REF_EPOCH"] = np.empty(rows.size, float)
    with fits.open(catalog_path, memmap=True) as h:
        g = h["GAIA"]
        names = g.columns.names
        meta = {"nrows": int(g.header["NAXIS2"]), "columns": {}}
        for c in GAIA_READ:
            i = names.index(c) + 1
            meta["columns"][c] = {k: g.header.get(f"{k}{i}") for k in ("TFORM", "TUNIT", "TNULL")}
        if rows.size and rows[-1] >= meta["nrows"]:
            raise IndexError("row beyond GAIA extension")
        for a in range(0, rows.size, chunk_rows):
            r = rows[a:a + chunk_rows]
            lo, hi = int(r[0]), int(r[-1]) + 1
            d = g.data[lo:hi]
            for c in GAIA_READ:
                out[c][a:a + r.size] = np.asarray(d[c])[r - lo]
            fm = h["FIBERMAP"].data[lo:hi]
            out["FIBERMAP_EBV"][a:a + r.size] = np.asarray(fm["EBV"], float)[r - lo]
            out["FIBERMAP_REF_EPOCH"][a:a + r.size] = np.asarray(fm["REF_EPOCH"], float)[r - lo]
    return out, meta


def angsep_arcsec(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = (np.radians(np.asarray(x, float)) for x in (ra1, dec1, ra2, dec2))
    s = (np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2)
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1)))) * 3600.0


def gaia_association(man, gaia):
    """Checks of the positional GAIA row association for the given manifest rows.

    * hard: GAIA.SOURCE_ID read here equals the manifest GAIA_SOURCE_ID (same rows read
      twice; raises on any difference, guards against row-offset errors in this code);
    * diagnostic: angular separation between GAIA RA/DEC (epoch REF_EPOCH) and the
      TARGETID-verified RVTAB TARGET_RA/DEC, both raw and after linear proper-motion propagation
      of the Gaia position to the targeting epoch FIBERMAP.REF_EPOCH (PM NaN -> no
      propagation); SOURCE_ID == RVTAB REF_ID (DESI targeting Gaia
      ID, REF_CAT 'G2' = Gaia DR2, so equality is expected for most but not all sources);
      GAIA.EBV vs FIBERMAP.EBV (a position-dependent dust-map value; FIBERMAP is
      TARGETID-verified), maximum absolute difference where both are finite.
    Returns (summary dict, per-row PM-propagated separation in arcsec; NaN where no valid
    Gaia source)."""
    sid = np.asarray(gaia["SOURCE_ID"], np.int64)
    if not np.array_equal(sid, np.asarray(man["GAIA_SOURCE_ID"], np.int64)):
        raise ValueError("GAIA.SOURCE_ID read by row differs from manifest GAIA_SOURCE_ID")
    valid = np.asarray(man["GAIA_SOURCE_ID_VALID"], bool)
    sep = np.full(sid.size, np.nan)
    sep[valid] = angsep_arcsec(gaia["RA"][valid], gaia["DEC"][valid],
                               man["TARGET_RA"][valid], man["TARGET_DEC"][valid])
    s = sep[valid & np.isfinite(sep)]
    dt = np.asarray(gaia["FIBERMAP_REF_EPOCH"], float) - np.asarray(gaia["REF_EPOCH"], float)
    pmra, pmdec = (np.nan_to_num(np.asarray(gaia[c], float)) for c in ("PMRA", "PMDEC"))
    dt = np.nan_to_num(dt)
    dec0 = np.asarray(gaia["DEC"], float)
    ra_p = np.asarray(gaia["RA"], float) + pmra * dt / 3.6e6 / np.cos(np.radians(dec0))
    dec_p = dec0 + pmdec * dt / 3.6e6
    sep_pm = np.full(sid.size, np.nan)
    sep_pm[valid] = angsep_arcsec(ra_p[valid], dec_p[valid], man["TARGET_RA"][valid], man["TARGET_DEC"][valid])
    sp = sep_pm[valid & np.isfinite(sep_pm)]
    refcat = np.asarray(man["REF_CAT"]).astype(str)
    g2 = valid & (refcat == "G2")
    out = {"n_rows": int(sid.size), "n_valid_source_id": int(valid.sum()),
           "source_id_equals_manifest": True,
           "sep_arcsec_n_finite": int(s.size),
           "sep_arcsec_percentiles_50_90_99_99.9_100": (
               [float(q) for q in np.percentile(s, [50, 90, 99, 99.9, 100])] if s.size else None),
           "sep_gt_1arcsec": int((s > 1).sum()), "sep_gt_0.5arcsec": int((s > 0.5).sum()),
           "pm_propagated_sep_arcsec_percentiles_50_90_99_99.9_100": (
               [float(q) for q in np.percentile(sp, [50, 90, 99, 99.9, 100])] if sp.size else None),
           "pm_propagated_sep_gt_1arcsec": int((sp > 1).sum()),
           "pm_propagated_sep_gt_0.1arcsec": int((sp > 0.1).sum()),
           "ref_epoch_values": sorted({float(x) for x in np.unique(gaia["REF_EPOCH"][valid])}),
           "ref_cat_G2_rows": int(g2.sum()),
           "source_id_equals_ref_id_G2": int((sid[g2] == np.asarray(man["REF_ID"])[g2]).sum()),
           "ebv_gaia_vs_fibermap_max_abs_diff": (float(np.max(np.abs(
               gaia["EBV"] - gaia["FIBERMAP_EBV"])[np.isfinite(gaia["EBV"]) & np.isfinite(gaia["FIBERMAP_EBV"])]))
               if np.any(np.isfinite(gaia["EBV"]) & np.isfinite(gaia["FIBERMAP_EBV"])) else None),
           "final_note": "per-row PM-propagated separations are stored as GAIA_TARGET_SEP_PM_ARCSEC",
           "gspphot_finite_without_valid_source_id": int(
               (~valid & np.isfinite(gaia["DISTANCE_GSPPHOT"])).sum())}
    return out, sep_pm


# ----------------------------------------------------------------------------- criteria
def sigma_consistency(rvs, rvs_err, sp, sp_err, n_sigma):
    """(testable, passes, z) for |SP-RVS| <= n_sigma*hypot(err_SP, err_RVS).

    testable: both values finite, both errors finite and > 0.  passes implies testable.
    z = |SP-RVS| / hypot(...) (NaN where not testable).  Inclusive at exactly n_sigma."""
    x, ex, y, ey = (np.asarray(a, float) for a in (rvs, rvs_err, sp, sp_err))
    with np.errstate(invalid="ignore", over="ignore"):
        testable = (np.isfinite(x) & np.isfinite(y) & np.isfinite(ex) & np.isfinite(ey)
                    & (ex > 0) & (ey > 0))
        sig = np.hypot(ex, ey)
        d = np.abs(y - x)
        passes = testable & (d <= n_sigma * sig)
        z = np.where(testable, d / np.where(testable, sig, 1.0), np.nan)
    return testable, passes, z


# D-41 adaptive consistency: each parameter is calibrated in its own plane of RVS coordinates
ADAPTIVE_PLANE = {"TEFF": ("TEFF", "LOGG"), "LOGG": ("TEFF", "LOGG"), "FEH": ("FEH", "ALPHAFE"),
                  "ALPHAFE": ("FEH", "ALPHAFE")}
ADAPTIVE_ORIGIN = {"TEFF": 2500.0, "LOGG": -1.0, "FEH": -5.0, "ALPHAFE": -1.0}
ADAPTIVE_LEVELS = {("TEFF", "LOGG"): [(250.0, 0.25), (500.0, 0.5), (1000.0, 1.0)],
                   ("FEH", "ALPHAFE"): [(0.25, 0.1), (0.5, 0.2), (1.0, 0.4)]}


def _robust(x):
    med = np.median(x)
    return float(med), float(1.4826 * np.median(np.abs(x - med)))


def adaptive_consistency(man, calib, k_sigma, min_n, teff_applied=None):
    """D-41: per parameter p, d = SP_p - RVS_p; in cells of p's plane (RVS coordinates; finest of
    three nested levels with >= min_n calibration rows, else the global value) take the median m and
    robust spread s = 1.4826 MAD of d over the calibration rows; pass iff values and errors are valid
    (as D-27) and |d - m| <= k_sigma * s.  Returns {p: (testable, passes, z)} and the cell table
    (every level, every calibrated cell) for provenance and exact reconstruction."""
    out, table = {}, []
    v = {q: np.asarray(man[f"RVS_{q}"], float) for q in ADAPTIVE_ORIGIN}
    for p in CONSISTENCY_PARAMS:
        x, ex, y, ey = (np.asarray(man[c], float) for c in (f"RVS_{p}", f"RVS_{p}_ERR", f"SP_{p}", f"SP_{p}_ERR"))
        with np.errstate(invalid="ignore"):
            testable = (np.isfinite(x) & np.isfinite(y) & np.isfinite(ex) & np.isfinite(ey) & (ex > 0) & (ey > 0))
        d = np.where(testable, y - x, np.nan)
        qa, qb = ADAPTIVE_PLANE[p]
        cal = calib & testable & np.isfinite(v[qa]) & np.isfinite(v[qb])
        if p == "TEFF" and teff_applied is not None:
            cal &= teff_applied
        if not cal.any():
            # nothing to calibrate against (e.g. an empty upstream selection): no star can pass
            table.append({"parameter": p, "plane": f"{qa}-{qb}", "level": -1, "key": -1, "n": 0,
                          "offset": None, "sigma": None})
            nan = np.full(x.size, np.nan)
            out[p] = (testable, np.zeros(x.size, bool), nan, nan, nan, np.full(x.size, -1, np.int8))
            continue
        gm, gs = _robust(d[cal])
        m = np.full(x.size, gm)
        s = np.full(x.size, gs)
        level = np.full(x.size, -1, np.int8)
        for li, (wa, wb) in enumerate(ADAPTIVE_LEVELS[(qa, qb)]):
            with np.errstate(invalid="ignore"):
                ia = np.floor((v[qa] - ADAPTIVE_ORIGIN[qa]) / wa)
                ib = np.floor((v[qb] - ADAPTIVE_ORIGIN[qb]) / wb)
            ok = np.isfinite(ia) & np.isfinite(ib)
            key = np.full(x.size, -1, np.int64)
            key[ok] = ia[ok].astype(np.int64) * 100000 + ib[ok].astype(np.int64)
            kc = key[cal]
            order = np.argsort(kc, kind="stable")
            ks, ds = kc[order], d[cal][order]
            uk, start, cnt = np.unique(ks, return_index=True, return_counts=True)
            for kk, st, n in zip(uk, start, cnt):
                if n < min_n:
                    continue
                mm, sd = _robust(ds[st:st + n])
                table.append({"parameter": p, "plane": f"{qa}-{qb}", "level": li, "key": int(kk),
                              "a_lo": ADAPTIVE_ORIGIN[qa] + (kk // 100000) * wa, "b_lo": ADAPTIVE_ORIGIN[qb] + (kk % 100000) * wb,
                              "a_width": wa, "b_width": wb, "n": int(n), "offset": mm, "sigma": sd})
                here = (key == kk) & (level < 0)
                m[here], s[here], level[here] = mm, sd, li
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(testable, (d - m) / s, np.nan)
            passes = testable & (np.abs(d - m) <= k_sigma * s)
        table.append({"parameter": p, "plane": f"{qa}-{qb}", "level": -1, "key": -1, "n": int(cal.sum()),
                      "offset": gm, "sigma": gs})
        out[p] = (testable, passes, z, m, s, level)
    return out, table


def _valid(v, e):
    v, e = np.asarray(v, float), np.asarray(e, float)
    with np.errstate(invalid="ignore"):
        return np.isfinite(v) & np.isfinite(e) & (e > 0)


def regimes(man, qc: QualityConfig):
    """D-28 regime per row: 'cool', 'hot_rvs' or 'hot_sp', and what made it hot ('', RVS, SP, both)."""
    rt, st = np.asarray(man["RVS_TEFF"], float), np.asarray(man["SP_TEFF"], float)
    spok = np.asarray(man["SP_SUCCESS"]) == 1
    with np.errstate(invalid="ignore"):
        hot_r = np.isfinite(rt) & (rt >= qc.hot_teff_k)
        hot_s = spok & np.isfinite(st) & (st >= qc.hot_teff_k)
        sp_src = spok & np.isfinite(st) & (st >= qc.hot_sp_param_teff_k)     # implies hot_s
    hot = hot_r | hot_s
    regime = np.where(sp_src, "hot_sp", np.where(hot, "hot_rvs", "cool"))
    hot_by = np.where(hot_r & hot_s, "both", np.where(hot_r, "RVS", np.where(hot_s, "SP", "")))
    return regime, hot_by


def final_parameters(man, regime, qc: QualityConfig):
    """FINAL_{p}, FINAL_{p}_ERR, {p}_SOURCE, FINAL_LOG10_TEFF(_ERR), FINAL_PARAM_FLAGS per row."""
    sp_src = regime == "hot_sp"
    out = {}
    for p in FINAL_PARAMS:
        use_sp = sp_src & (p in qc.hot_sp_params_from_sp)
        out[f"FINAL_{p}"] = np.where(use_sp, np.asarray(man[f"SP_{p}"], float), np.asarray(man[f"RVS_{p}"], float))
        out[f"FINAL_{p}_ERR"] = np.where(use_sp, np.asarray(man[f"SP_{p}_ERR"], float),
                                         np.asarray(man[f"RVS_{p}_ERR"], float))
        out[f"{p}_SOURCE"] = np.where(use_sp, "SP", "RVS")
    t, e = out["FINAL_TEFF"], out["FINAL_TEFF_ERR"]
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = np.isfinite(t) & (t > 0)
        out["FINAL_LOG10_TEFF"] = np.where(ok, np.log10(np.where(ok, t, 1)), np.nan)
        out["FINAL_LOG10_TEFF_ERR"] = np.where(ok, e / (np.where(ok, t, 1) * np.log(10)), np.nan)
    out["FINAL_PARAM_FLAGS"] = cat.param_flags({p: out[f"FINAL_{p}"] for p in FINAL_PARAMS},
                                               {p: out[f"FINAL_{p}_ERR"] for p in FINAL_PARAMS})
    return out


def evaluate(man, gaia, qc: QualityConfig):
    """Ordered dict name -> boolean pass mask, plus extras.

    Every mask is "passes OR does not apply to this row's regime" (D-28), so a row is selected
    iff it passes every mask.  Cool-star requirements are exactly the D-02..D-27 ones."""
    regime, hot_by = regimes(man, qc)
    cool, hot_rvs, hot_sp = regime == "cool", regime == "hot_rvs", regime == "hot_sp"
    hot = ~cool
    fp = final_parameters(man, regime, qc)
    m = {}
    if qc.rvs_warn_zero:
        m["RVS_WARN==0 (cool, hot_rvs; hot_sp: SP_SUCCESS==1 by definition)"] = hot_sp | (np.asarray(man["RVS_WARN"]) == 0)
    m[f"RR_SPECTYPE=={qc.rr_spectype}"] = np.asarray(man["RR_SPECTYPE"]).astype(str) == qc.rr_spectype
    if qc.primary_only:
        m["PRIMARY"] = np.asarray(man["PRIMARY"], bool)
    dist, ag = np.asarray(gaia["DISTANCE_GSPPHOT"], float), np.asarray(gaia["AG_GSPPHOT"], float)
    with np.errstate(invalid="ignore"):
        m[f"DISTANCE_GSPPHOT finite >{qc.distance_gt:g} (cool only)"] = hot | (np.isfinite(dist) & (dist > qc.distance_gt))
        m[f"AG_GSPPHOT finite >={qc.ag_ge:g} (cool only)"] = hot | (np.isfinite(ag) & (ag >= qc.ag_ge))
    extra = {"z": {}, "testable": {}, "regime": regime, "hot_by": hot_by, "final": fp}
    adaptive = qc.consistency_mode == "adaptive_plane"
    if qc.consistency_mode not in ("fixed_sigma", "adaptive_plane"):
        raise ValueError(f"unknown sp_consistency.mode {qc.consistency_mode}")
    if adaptive:
        # calibration rows: cool stars passing every requirement so far (flags, PRIMARY, Gaia)
        calib = cool & np.all(list(m.values()), axis=0)
        rt0 = np.asarray(man["RVS_TEFF"], float)
        with np.errstate(invalid="ignore"):
            tapp = cool & np.isfinite(rt0) & (rt0 < qc.teff_test_below_k)
        ares, atab = adaptive_consistency(man, calib, qc.adaptive_k, qc.adaptive_min_n, tapp)
        extra["adaptive_table"] = atab
        extra["adaptive_offset"] = {p: ares[p][3] for p in ares}
        extra["adaptive_sigma"] = {p: ares[p][4] for p in ares}
        extra["adaptive_level"] = {p: ares[p][5] for p in ares}
    tag = f"within {qc.adaptive_k:g} sigma of local offset" if adaptive else f"<= {qc.n_sigma:g} sigma"
    for p in CONSISTENCY_PARAMS:
        if adaptive:
            t, ok, z = ares[p][:3]
        else:
            t, ok, z = sigma_consistency(man[f"RVS_{p}"], man[f"RVS_{p}_ERR"], man[f"SP_{p}"],
                                         man[f"SP_{p}_ERR"], qc.n_sigma)
        extra["z"][p], extra["testable"][p] = z, t
        if p == "TEFF":
            rt = np.asarray(man["RVS_TEFF"], float)
            with np.errstate(invalid="ignore"):
                applied = cool & np.isfinite(rt) & (rt < qc.teff_test_below_k)
            extra["teff_test_applied"] = applied
            # cool rows always have RVS TEFF < hot_teff_k or non-finite; non-finite fails
            m[f"SP-RVS TEFF {tag} (cool only)"] = hot | (applied & ok)
        else:
            m[f"SP-RVS {p} {tag} (cool only)"] = hot | ok
    rvs_ok = np.ones(len(regime), bool)
    for p in FINAL_PARAMS:
        rvs_ok &= _valid(man[f"RVS_{p}"], man[f"RVS_{p}_ERR"])
    fin_ok = np.ones(len(regime), bool)
    for p in FINAL_PARAMS:
        fin_ok &= _valid(fp[f"FINAL_{p}"], fp[f"FINAL_{p}_ERR"])
    m["hot_rvs: RVS TEFF/LOGG/FEH/ALPHAFE finite, errors finite > 0"] = ~hot_rvs | rvs_ok
    src = "+".join(qc.hot_sp_params_from_sp)
    m[f"hot_sp: final params (SP {src}, RVS rest) finite, errors finite > 0"] = ~hot_sp | fin_ok
    # FINAL-R1: transformation-domain validation (all regimes).  A finite FINAL_TEFF <= 0 (or a
    # non-positive log-Teff error) leaves FINAL_LOG10_TEFF undefined, so the star has no valid
    # final 4-D coordinate.  Not a physical temperature-range policy; 0 rows in the real sample.
    with np.errstate(invalid="ignore"):
        lt_ok = (np.isfinite(fp["FINAL_LOG10_TEFF"]) & np.isfinite(fp["FINAL_LOG10_TEFF_ERR"])
                 & (fp["FINAL_LOG10_TEFF_ERR"] > 0))
    extra["final_log10_teff_undefined"] = ~lt_ok
    m["final log10 Teff defined (FINAL_TEFF > 0, error > 0)"] = lt_ok
    f, a = fp["FINAL_FEH"], fp["FINAL_ALPHAFE"]
    with np.errstate(invalid="ignore"):
        at_edge = ((f <= qc.edge_feh_le) | (f >= qc.edge_feh_ge)
                   | (a > qc.edge_alphafe_gt) | (a < qc.edge_alphafe_lt))
    extra["final_at_edge"] = at_edge
    m[(f"D-29 final [Fe/H] not <={qc.edge_feh_le:g} / >={qc.edge_feh_ge:g}, "
       f"[a/Fe] not >{qc.edge_alphafe_gt:g} / <{qc.edge_alphafe_lt:g}")] = ~at_edge
    with np.errstate(invalid="ignore"):
        hotlow = (fp["FINAL_TEFF"] > qc.hotlow_teff_gt) & (a < qc.hotlow_alphafe_lt)
    m[f"D-30 not (final Teff >{qc.hotlow_teff_gt:g} K and [a/Fe] <{qc.hotlow_alphafe_lt:g})"] = ~hotlow
    return m, extra


def counts(masks):
    """Sequential (in the given order) and individual rejection counts."""
    names = list(masks)
    n = len(next(iter(masks.values()))) if masks else 0
    all_pass = np.ones(n, bool)
    for v in masks.values():
        all_pass &= v
    seq, cur = [], np.ones(n, bool)
    for k in names:
        nxt = cur & masks[k]
        seq.append({"requirement": k, "rejected": int((cur & ~nxt).sum()), "remaining": int(nxt.sum())})
        cur = nxt
    ind = {}
    for k in names:
        others = np.ones(n, bool)
        for j in names:
            if j != k:
                others &= masks[j]
        ind[k] = {"fail_individually": int((~masks[k]).sum()),
                  "fail_only_this": int((~masks[k] & others).sum())}
    return {"n_input": int(n), "n_final": int(all_pass.sum()), "sequential": seq, "individual": ind}, all_pass


def duplicate_report(man, mask):
    """Remaining duplicates among selected rows (reported, NOT removed)."""
    sel = np.asarray(mask, bool)
    tid = np.asarray(man["TARGETID"])[sel]
    valid = np.asarray(man["GAIA_SOURCE_ID_VALID"], bool)[sel]
    sid = np.asarray(man["GAIA_SOURCE_ID"])[sel][valid]
    u, c = np.unique(sid, return_counts=True)
    ut, ct = np.unique(tid, return_counts=True)
    return {"rows": int(sel.sum()), "rows_without_valid_gaia_source_id": int((~valid).sum()),
            "real_source_ids_with_multiple_rows": int((c > 1).sum()),
            "rows_in_duplicated_real_source_ids": int(c[c > 1].sum()),
            "max_rows_per_real_source_id": int(c.max()) if c.size else 0,
            "targetids_with_multiple_rows": int((ct > 1).sum())}


def apply(sn_man, sn_prov, gaia, gaia_meta, assoc, sep, qc: QualityConfig, sn_path=None):
    """Return (final manifest, provenance, per-row flag table over all input rows, counts)."""
    if "S/N-selected" not in str(sn_prov.get("sample_type", "")):
        raise ValueError("input is not the D-01 S/N-selected sample")
    digest = cat.manifest_digest(sn_man)
    if sn_prov.get("manifest_sha256_content") not in (None, digest):
        raise ValueError(f"input content digest {digest} != recorded {sn_prov['manifest_sha256_content']}")
    masks, extra = evaluate(sn_man, gaia, qc)
    cnt, final = counts(masks)
    flags = {"MWSALL_ROW": np.asarray(sn_man["MWSALL_ROW"]), "TARGETID": np.asarray(sn_man["TARGETID"])}
    for i, (k, v) in enumerate(masks.items()):
        flags[f"PASS_{i:02d}"] = v
    for p in CONSISTENCY_PARAMS:
        flags[f"SP_RVS_Z_{p}"] = extra["z"][p]
    flags["TEFF_SP_TEST_APPLIED"] = extra["teff_test_applied"]
    flags["REGIME"], flags["HOT_BY"] = extra["regime"], extra["hot_by"]
    for c in GAIA_KEEP:
        flags[f"GAIA_{c}"] = np.asarray(gaia[c], float)
    flags["GAIA_TARGET_SEP_PM_ARCSEC"] = sep
    flags["SELECTED"] = final
    idx = np.nonzero(final)[0]
    child = {k: np.asarray(v)[idx] for k, v in sn_man.items()}
    for c in GAIA_KEEP:
        child[f"GAIA_{c}"] = np.asarray(gaia[c], float)[idx]
    child["GAIA_TARGET_SEP_PM_ARCSEC"] = sep[idx]
    for p in CONSISTENCY_PARAMS:
        child[f"SP_RVS_Z_{p}"] = extra["z"][p][idx]
    child["TEFF_SP_TEST_APPLIED"] = extra["teff_test_applied"][idx]
    child["REGIME"], child["HOT_BY"] = extra["regime"][idx], extra["hot_by"][idx]
    for k, v in extra["final"].items():
        child[k] = np.asarray(v)[idx]
    if "adaptive_table" in extra:
        for p in CONSISTENCY_PARAMS:
            flags[f"SP_RVS_OFFSET_{p}"] = extra["adaptive_offset"][p]
            flags[f"SP_RVS_SIGMA_{p}"] = extra["adaptive_sigma"][p]
            flags[f"SP_RVS_CELL_LEVEL_{p}"] = extra["adaptive_level"][p]
            child[f"SP_RVS_OFFSET_{p}"] = extra["adaptive_offset"][p][idx]
            child[f"SP_RVS_SIGMA_{p}"] = extra["adaptive_sigma"][p][idx]
    cons = ("D-41 adaptive SP-RVS consistency (user 2026-11-15)" if "adaptive_table" in extra else "D-27")
    prov = {"sample_type": SAMPLE_TYPE,
            "decisions": f"D-01, D-02, D-03, D-04, D-26, {cons}, D-28, D-29, D-30 (docs/DECISIONS.md)",
            "adaptive_consistency_table": extra.get("adaptive_table"),
            "config": asdict(qc),
            "requirements_in_order": list(masks),
            "flag_columns": {f"PASS_{i:02d}": k for i, k in enumerate(masks)},
            "final_parameters": ("FINAL_{TEFF,LOGG,FEH,ALPHAFE}(_ERR), FINAL_LOG10_TEFF(_ERR): RVS for "
                                 "REGIME cool and hot_rvs; for hot_sp TEFF/LOGG from SP and FEH/ALPHAFE "
                                 "from RVS ({p}_SOURCE columns).  RVS_*/SP_* original columns kept."),
            "regime_definition": {"hot": f"RVS TEFF >= {qc.hot_teff_k:g} or (SP_SUCCESS==1 and SP TEFF >= {qc.hot_teff_k:g})",
                                  "hot_sp": f"SP_SUCCESS==1 and SP TEFF >= {qc.hot_sp_param_teff_k:g}",
                                  "hot_rvs": "hot and not hot_sp", "cool": "not hot"},
            "regime_counts_selected": {r: int((extra["regime"][idx] == r).sum()) for r in ("cool", "hot_rvs", "hot_sp")},
            "gaia_fields": {f"GAIA_{c}": f"GAIA.{c} by catalogue row (MWSALL_ROW)" for c in GAIA_KEEP},
            "gaia_column_metadata": gaia_meta,
            "gaia_association_check": assoc,
            "not_applied": ["SP_SUCCESS (except D-28 hot_sp definition)", "log g / Teff grid-edge rejection", "parallax quality",
                            "extinction correction / dereddening", "highest-S/N or Gaia-source "
                            "de-duplication", "coverage subsampling (D-25)", "clustering"],
            "counts": cnt,
            "n_input_rows": int(len(final)), "n_selected_rows": int(idx.size),
            "input_manifest_path": None if sn_path is None else os.path.abspath(sn_path),
            "input_manifest_file_sha256": None if sn_path is None else cat.sha256_file(sn_path),
            "input_manifest_content_digest": digest,
            "input_provenance": sn_prov}
    prov["manifest_sha256_content"] = cat.manifest_digest(child)
    return child, prov, flags, cnt
