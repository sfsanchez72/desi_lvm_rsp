#!/usr/bin/env python
"""Characterise the retrieved pilot spectra (measurement only; no processing policy adopted).

Run with ``python -I``.  Inputs: data/interim/pilot_spectra/*.npz (from assemble_pilot.py), the
retrieval layouts (headers) and the pilot manifest.  Measures, per product and arm:
  grids        wavelength range, step, identity across files
  headers      cards mentioning medium, frame, units or versions
  frame        velocity offset of each model relative to the observed coadd (chi^2 scan with a
               multiplicative Legendre continuum); RVMOD line-centroid test (vacuum vs air)
  flux         scale of each model relative to the coadd; SPMOD obs/err semantics
  masks/errors MASK / IVAR statistics, bits present, reduced chi^2 against the models
  resolution   per-pixel LSF sigma from the coadd RESOLUTION matrix; whether RVMOD / SPMOD are
               better described with or without the coadd resolution applied
  support      paired observed/model rest-frame support on the 1 A reference grid
               (3650-10000 A), including kernel half-widths h = 0, 5, 10, 20 px, both Doppler
               conventions, model option A (SPMOD for hot_sp) and B (RVMOD for all)
  hot_sp       RVMOD vs SPMOD fit quality against the observed spectra
All numbers are diagnostics; continuum polynomials and resampling here are measurement tools,
not proposed processing.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import catalog as cat          # noqa: E402
from desi_lvm_rsp.pilot import rest_frame_support  # noqa: E402

C = 299792.458
ARMS = "BRZ"
OUT_GRID = np.arange(3650.0, 10001.0)            # reference 1 A grid centres (6351 px)
OUT_EDGES = np.concatenate([OUT_GRID - 0.5, [OUT_GRID[-1] + 0.5]])
LINES_VAC = {"Hbeta": (4862.68, "B"), "Halpha": (6564.61, "R"), "CaII8544": (8544.44, "Z")}
AIR_MINUS_VAC = {"Hbeta": -1.36, "Halpha": -1.81, "CaII8544": -2.35}   # A, Edlen/Morton approx.
HEADER_WORDS = ("AIR", "VAC", "HELIO", "BARY", "FRAME", "TELLUR", "BUNIT", "TUNIT", "WAVE", "SPECPROD",
                "VERSION", "VER", "RVS_", "FERRE", "RESOL", "LSF", "VRAD", "UNIT")


def edges_from_centres(w):
    m = 0.5 * (w[1:] + w[:-1])
    return np.concatenate([[w[0] - (m[0] - w[0])], m, [w[-1] + (w[-1] - m[-1])]])


def legendre_design(w, deg=5):
    x = 2 * (w - w.min()) / (w.max() - w.min()) - 1
    return np.polynomial.legendre.legvander(x, deg)


def fit_cont(obs, ivar, model, w, deg=5):
    """chi^2 of obs ~ P(w) * model (P Legendre deg); returns chi2, dof, fitted P*model."""
    ok = (ivar > 0) & np.isfinite(obs) & np.isfinite(model)
    if ok.sum() < 50:
        return np.nan, 0, None
    L = legendre_design(w, deg)
    A = L * model[:, None]
    sw = np.sqrt(ivar[ok])
    coef, *_ = np.linalg.lstsq(A[ok] * sw[:, None], obs[ok] * sw, rcond=None)
    pred = A @ coef
    chi2 = float(np.sum(ivar[ok] * (obs[ok] - pred[ok]) ** 2))
    return chi2, int(ok.sum() - deg - 1), pred


def shift_model(wm, m, w_target, v):
    """Model on grid wm Doppler-shifted by v (first order, diagnostic) and sampled at w_target."""
    return np.interp(w_target, wm * (1 + v / C), m, left=np.nan, right=np.nan)


def best_lag(obs, ivar, w, wm, m, vgrid):
    chi = np.array([fit_cont(obs, ivar, shift_model(wm, m, w, v), w)[0] for v in vgrid])
    if not np.isfinite(chi).any():
        return np.nan, np.nan
    k = int(np.nanargmin(chi))
    if 0 < k < len(vgrid) - 1 and np.all(np.isfinite(chi[k - 1:k + 2])):
        y0, y1, y2 = chi[k - 1:k + 2]
        den = y0 - 2 * y1 + y2
        dv = 0.5 * (y0 - y2) / den * (vgrid[1] - vgrid[0]) if den > 0 else 0.0
        return float(vgrid[k] + dv), float(chi[k])
    return float(vgrid[k]), float(chi[k])


def two_stage_lag(obs, ivar, w, wm, m, centre=0.0, span=600.0):
    v0, _ = best_lag(obs, ivar, w, wm, m, centre + np.arange(-span, span + 1, 10.0))
    if not np.isfinite(v0):
        return np.nan
    v1, _ = best_lag(obs, ivar, w, wm, m, v0 + np.arange(-15, 15.01, 0.5))
    return v1


def apply_resolution(res, m):
    """(R @ m) for DESI diagonal-format resolution data (ndiag, npix), offsets +h..-h."""
    nd, n = res.shape
    h = nd // 2
    out = np.zeros(n)
    for k, off in enumerate(range(h, -h - 1, -1)):
        # R[i, i+off] = res[k, i+off]
        i = np.arange(max(0, -off), min(n, n - off))
        out[i] += res[k, i + off] * m[i + off]
    return out


def lsf_sigma_pix(res):
    nd = res.shape[0]
    h = nd // 2
    d = -np.arange(h, -h - 1, -1, dtype=float)[:, None]     # row displacement of each diagonal
    w = res
    s0 = w.sum(0)
    mu = (w * d).sum(0) / s0
    return np.sqrt(np.clip((w * d ** 2).sum(0) / s0 - mu ** 2, 0, None)), s0


def gauss_conv(m, sig):
    if sig <= 0:
        return m
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(m, sig, mode="nearest")


def spmod_valid_on(w, ws, good, lag_kms):
    """Model validity of SPMOD (rest-frame grid ws, validity good) at observed pixels w, after
    shifting by lag_kms: both bracketing SPMOD samples must be valid.  Unknown lag -> all False."""
    if not np.isfinite(lag_kms):
        return np.zeros(np.size(w), bool)
    ws_obs = np.asarray(ws, float) * (1 + lag_kms / C)
    j = np.searchsorted(ws_obs, w)
    inside = (j > 0) & (j < ws_obs.size)
    jj = np.clip(j, 1, ws_obs.size - 1)
    return inside & good[jj - 1] & good[jj]


def erode(valid, h):
    if h == 0:
        return valid.copy()
    bad = np.concatenate([np.ones(h, bool), ~valid, np.ones(h, bool)]).astype(int)
    cs = np.concatenate([[0], np.cumsum(bad)])
    win = cs[2 * h + 1:] - cs[:-(2 * h + 1)]
    return win == 0


def header_cards(layout_dir):
    found = {}
    for kind, pat in (("coadd", "spectro/**/*.json"), ("rvmod", "vac/**/rv_output/**/*.json"),
                      ("spmod", "vac/**/sp_output/**/*.json")):
        files = sorted(glob.glob(str(layout_dir / pat), recursive=True))
        cnt = {}
        for f in files:
            for h in json.loads(Path(f).read_text())["hdus"]:
                for c in h["cards"]:
                    key = c[:8].strip()
                    if any(wd in key for wd in HEADER_WORDS) or any(wd in c[10:40].upper() for wd in ("VACUUM", "AIR ")):
                        s = f"HDU{h['index']}:{h['extname'] or '-'} | {c.strip()[:100]}"
                        cnt[s] = cnt.get(s, 0) + 1
        found[kind] = {"n_files": len(files), "cards": dict(sorted(cnt.items(), key=lambda kv: -kv[1])[:80])}
    return found


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spectra", default=str(ROOT / "data/interim/pilot_spectra"))
    ap.add_argument("--raw", default=str(ROOT / "data/raw/pilot"))
    ap.add_argument("--manifest", default=str(ROOT / "data/interim/desi_dr1_pilot_proposed.parquet"))
    ap.add_argument("--out-dir", default=str(ROOT / "reports/04_pilot_retrieval"))
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    od = Path(a.out_dir)
    man, _ = cat.read_manifest(a.manifest)
    n = len(man["TARGETID"])
    reg = np.asarray(man["REGIME"]).astype(str)
    S = [dict(np.load(Path(a.spectra) / f"pilot_{int(p):03d}.npz")) for p in man["PILOT_ID"]]
    R = {"n_stars": n}
    R["headers"] = header_cards(Path(a.raw) / "layout")

    # ---------------------------------------------------------------- grids
    grids = {}
    for kind in ("coadd", "rvmod", "spmod"):
        for arm in ARMS:
            key = f"{kind}_{arm}_WAVELENGTH"
            ws = [s[key] for s in S if key in s]
            if not ws:
                continue
            w0 = ws[0]
            same = all(w.shape == w0.shape and np.array_equal(w, w0) for w in ws)
            dw = np.diff(w0)
            dl = np.diff(np.log10(w0))
            grids[f"{kind}_{arm}"] = {"n_files": len(ws), "identical_in_all": bool(same), "npix": int(w0.size),
                                     "min": float(w0[0]), "max": float(w0[-1]),
                                     "step_A_min_max": [float(dw.min()), float(dw.max())],
                                     "dlog10_min_max": [float(dl.min()), float(dl.max())]}
    R["grids"] = grids

    # ---------------------------------------------------------------- masks / ivar
    mk = {}
    for arm in ARMS:
        tot = ivz = mnz = both = 0
        bits = 0
        nonfin = 0
        for s in S:
            m, iv, fl = s[f"coadd_{arm}_MASK"], s[f"coadd_{arm}_IVAR"], s[f"coadd_{arm}_FLUX"]
            tot += m.size; ivz += int((iv <= 0).sum()); mnz += int((m != 0).sum())
            both += int(((iv <= 0) | (m != 0)).sum()); nonfin += int((~np.isfinite(fl)).sum())
            bits |= int(np.bitwise_or.reduce(m.astype(np.int64)))
        mk[arm] = {"frac_ivar_le0": ivz / tot, "frac_mask_ne0": mnz / tot, "frac_invalid_either": both / tot,
                   "n_flux_nonfinite": nonfin, "mask_bits_present": [b for b in range(32) if bits >> b & 1]}
    per_star_invalid = np.array([np.mean(np.concatenate([(s[f"coadd_{arm}_IVAR"] <= 0) | (s[f"coadd_{arm}_MASK"] != 0)
                                                         for arm in ARMS])) for s in S])
    mk["per_star_invalid_fraction_percentiles_0_50_90_100"] = np.percentile(per_star_invalid, [0, 50, 90, 100]).tolist()
    R["masks"] = mk

    # ---------------------------------------------------------------- resolution (coadd)
    res = {}
    for arm in ARMS:
        sig, norm = [], []
        np.seterr(invalid="ignore", divide="ignore")      # zero-sum columns (masked pixels) -> NaN
        for s in S:
            sp, s0 = lsf_sigma_pix(s[f"coadd_{arm}_RESOLUTION"])
            sig.append(sp); norm.append(s0)
        sig, norm = np.array(sig), np.array(norm)
        w = S[0][f"coadd_{arm}_WAVELENGTH"]
        step = np.median(np.diff(w))
        sigA = sig * step
        Rp = w[None, :] / (2.3548 * sigA)
        q = lambda x: np.nanpercentile(x, [5, 50, 95]).tolist()
        ends = slice(10, -10)
        res[arm] = {"sigma_pix_p5_50_95": q(sig[:, ends]), "sigma_A_p5_50_95": q(sigA[:, ends]),
                    "R_lambda_over_FWHM_p5_50_95": q(Rp[:, ends]),
                    "R_at_arm_blue_red_median": [float(np.nanmedian(Rp[:, 20])), float(np.nanmedian(Rp[:, -20]))],
                    "zero_sum_columns_total": int((norm == 0).sum()),
                    "column_sum_p1_50_99": np.percentile(norm[:, ends], [1, 50, 99]).tolist(),
                    "sigma_kms_median": float(np.nanmedian(sigA[:, ends] / w[None, ends] * C))}
    R["coadd_resolution"] = res

    # ---------------------------------------------------------------- per-star model comparisons
    vr = np.asarray(man["RVS_VRAD"], float)
    vsp = np.asarray(man["SP_RV_ADOP"], float)
    comp = []
    for i, s in enumerate(S):
        row = {"PILOT_ID": int(man["PILOT_ID"][i]), "REGIME": reg[i]}
        for arm in ARMS:
            w = s[f"coadd_{arm}_WAVELENGTH"]
            fl, iv, m = s[f"coadd_{arm}_FLUX"].astype(float), s[f"coadd_{arm}_IVAR"].astype(float), s[f"coadd_{arm}_MASK"]
            iv = np.where((m == 0) & np.isfinite(fl), iv, 0.0)
            fl = np.where(np.isfinite(fl), fl, 0.0)
            rm = s[f"rvmod_{arm}_MODEL"]
            resm = s[f"coadd_{arm}_RESOLUTION"]
            ok = iv > 0
            # flux scale (no continuum polynomial)
            row[f"{arm}_rvmod_scale"] = float(np.sum(iv * fl * rm) / np.sum(iv * rm * rm))
            # frame: lag of RVMOD relative to the observed spectrum
            row[f"{arm}_rvmod_lag_kms"] = best_lag(fl, iv, w, w, rm, np.arange(-20, 20.01, 0.5))[0]
            # LSF: as is, with the coadd resolution applied, with extra Gaussian blur
            c_raw, dof, _ = fit_cont(fl, iv, rm, w)
            c_R, _, _ = fit_cont(fl, iv, apply_resolution(resm, rm), w)
            row[f"{arm}_rvmod_chi2r"] = c_raw / dof if dof else np.nan
            row[f"{arm}_rvmod_chi2r_with_R"] = c_R / dof if dof else np.nan
            row[f"{arm}_rvmod_chi2r_gauss"] = [fit_cont(fl, iv, gauss_conv(rm, g), w)[0] / dof if dof else np.nan
                                               for g in (0.5, 1.0, 1.5, 2.0)]
            if f"spmod_{arm}_WAVELENGTH" in s:
                ws = s[f"spmod_{arm}_WAVELENGTH"]
                for c in ("obs", "err", "flx", "fit", "abu"):
                    v = s[f"spmod_{arm}_MODEL_{c}"]
                    row[f"{arm}_spmod_{c}_finite_nonzero_frac"] = float(np.mean(np.isfinite(v) & (v != 0)))
                fit_ = s[f"spmod_{arm}_MODEL_fit"]
                flx = s[f"spmod_{arm}_MODEL_flx"]
                obs = s[f"spmod_{arm}_MODEL_obs"]
                good = np.isfinite(flx) & (flx != 0)
                if good.sum() > 100:
                    # frame of the SPMOD grid: lag of SPMOD obs and flx relative to the coadd
                    row[f"{arm}_spmod_obs_lag_kms"] = two_stage_lag(fl, iv, w, ws[good], obs[good])
                    row[f"{arm}_spmod_flx_lag_kms"] = two_stage_lag(fl, iv, w, ws[good], flx[good])
                    lag = row[f"{arm}_spmod_flx_lag_kms"]
                    if np.isfinite(lag):
                        sm = shift_model(ws[good], flx[good], w, lag)
                        okm = np.isfinite(sm) & ok
                        if okm.sum() > 100:
                            iv2 = np.where(okm, iv, 0)
                            sm0 = np.where(okm, sm, 0)
                            row[f"{arm}_spmod_flx_scale"] = float(np.sum(iv2 * fl * sm0) / np.sum(iv2 * sm0 ** 2))
                            c_s, dof_s, _ = fit_cont(fl, iv2, sm0, w)
                            c_sR, _, _ = fit_cont(fl, iv2, apply_resolution(resm, sm0), w)
                            row[f"{arm}_spmod_chi2r"] = c_s / dof_s if dof_s else np.nan
                            row[f"{arm}_spmod_chi2r_with_R"] = c_sR / dof_s if dof_s else np.nan
                            rmc = np.where(okm, rm, 0)
                            c_rs, dof_rs, _ = fit_cont(fl, iv2, rmc, w)
                            row[f"{arm}_rvmod_chi2r_on_spmod_pixels"] = c_rs / dof_rs if dof_rs else np.nan
                    # semantics of obs: ratio of SPMOD obs to coadd flux at the SPMOD-frame-matched pixels
                    lo = row[f"{arm}_spmod_obs_lag_kms"]
                    if np.isfinite(lo):
                        so = shift_model(ws[good], obs[good], w, lo)
                        okr = np.isfinite(so) & ok & (np.abs(fl) > 0)
                        if okr.sum() > 100:
                            row[f"{arm}_spmod_obs_over_flux_median"] = float(np.median(so[okr] / fl[okr]))
                            row[f"{arm}_spmod_obs_over_flux_p16_84"] = np.percentile(so[okr] / fl[okr], [16, 84]).tolist()
            # RVMOD line-centroid test (vacuum vs air) for cool stars
        for name, (l0, arm) in LINES_VAC.items():
            w = s[f"rvmod_{arm}_WAVELENGTH"]; f = s[f"rvmod_{arm}_MODEL"]
            k = np.where((w > l0 - 15) & (w < l0 + 15))[0]
            if k.size < 5:
                continue
            k = k[np.argmin(f[k])]
            y0, y1, y2 = f[k - 1], f[k], f[k + 1]
            den = y0 - 2 * y1 + y2
            lmin = w[k] + (0.5 * (y0 - y2) / den * (w[k + 1] - w[k]) if den != 0 else 0)
            row[f"line_{name}_v_vac_minus_vrad"] = float((lmin / l0 - 1) * C - vr[i])
            row[f"line_{name}_v_air_minus_vrad"] = float((lmin / (l0 + AIR_MINUS_VAC[name]) - 1) * C - vr[i])
        comp.append(row)
    R["per_star"] = comp

    def agg(key, sel=None):
        v = np.array([r.get(key, np.nan) for r, ss in zip(comp, sel if sel is not None else [True] * n) if ss], float)
        v = v[np.isfinite(v)]
        return {"n": int(v.size), "p16_50_84": np.percentile(v, [16, 50, 84]).tolist() if v.size else None}
    cool = reg == "cool"; hs = reg == "hot_sp"; hr = reg == "hot_rvs"
    summ = {}
    for arm in ARMS:
        for key in ("rvmod_scale", "rvmod_lag_kms", "rvmod_chi2r", "rvmod_chi2r_with_R", "spmod_obs_lag_kms",
                    "spmod_flx_lag_kms", "spmod_flx_scale", "spmod_chi2r", "spmod_chi2r_with_R",
                    "rvmod_chi2r_on_spmod_pixels", "spmod_obs_over_flux_median"):
            for lab, sel in (("cool", cool), ("hot_rvs", hr), ("hot_sp", hs)):
                summ[f"{arm}_{key}_{lab}"] = agg(f"{arm}_{key}", sel)
    # SPMOD lag relative to -SP_RV_ADOP (is the SPMOD grid in the stellar rest frame?)
    for arm in ARMS:
        for c in ("obs", "flx"):
            d = np.array([r.get(f"{arm}_spmod_{c}_lag_kms", np.nan) - vsp[i] for i, r in enumerate(comp)])
            d0 = np.array([r.get(f"{arm}_spmod_{c}_lag_kms", np.nan) for r in comp])
            ok = np.isfinite(d)
            summ[f"{arm}_spmod_{c}_lag_minus_SP_RV_ADOP"] = np.percentile(d[ok], [16, 50, 84]).tolist() if ok.any() else None
            summ[f"{arm}_spmod_{c}_lag_abs_median"] = float(np.median(np.abs(d0[ok]))) if ok.any() else None
    for name in LINES_VAC:
        for med in ("vac", "air"):
            v = np.array([r.get(f"line_{name}_v_{med}_minus_vrad", np.nan) for r, c_ in zip(comp, cool) if c_])
            v = v[np.isfinite(v)]
            summ[f"rvmod_line_{name}_{med}_median_mad"] = [float(np.median(v)), float(np.median(np.abs(v - np.median(v))))]
    gauss_best = {}
    for arm in ARMS:
        for lab, sel in (("cool", cool), ("hot_rvs", hr), ("hot_sp", hs)):
            arr = np.array([[r[f"{arm}_rvmod_chi2r"]] + list(r[f"{arm}_rvmod_chi2r_gauss"]) + [r[f"{arm}_rvmod_chi2r_with_R"]]
                            for r, ss in zip(comp, sel) if ss], float)
            labels = ["as_is", "g0.5", "g1.0", "g1.5", "g2.0", "with_R"]
            best = np.nanargmin(arr, axis=1)
            gauss_best[f"{arm}_{lab}"] = {lb: int((best == j).sum()) for j, lb in enumerate(labels)}
    summ["rvmod_lsf_best_variant_counts"] = gauss_best
    R["summary"] = summ

    # ---------------------------------------------------------------- paired rest-frame support
    sup = {}
    curves = {}
    support_notes = []
    for opt in ("A", "B"):
        for conv in ("first_order", "relativistic"):
            for h in (0, 5, 10, 20):
                cover = np.zeros((n, OUT_GRID.size), bool)
                for i, s in enumerate(S):
                    use_sp = opt == "A" and reg[i] == "hot_sp"
                    v = vsp[i] if use_sp else vr[i]
                    tot = np.zeros(OUT_GRID.size, bool)
                    for arm in ARMS:
                        w = s[f"coadd_{arm}_WAVELENGTH"]
                        valid = (s[f"coadd_{arm}_IVAR"] > 0) & (s[f"coadd_{arm}_MASK"] == 0) & np.isfinite(s[f"coadd_{arm}_FLUX"])
                        if use_sp:
                            ws = s[f"spmod_{arm}_WAVELENGTH"]
                            fx = s[f"spmod_{arm}_MODEL_flx"]
                            # SPMOD validity mapped to the coadd pixels (observed frame of this star):
                            # a coadd pixel is model-valid only if both SPMOD samples bracketing it
                            # (linear-interpolation support) are finite and nonzero, so interior
                            # model gaps propagate (review RET-R2).  An unmeasured lag leaves the
                            # pixel unsupported instead of assuming zero.  DIAGNOSTIC only: the
                            # production mapping must propagate model bin edges and the chosen
                            # resampling kernel.
                            lag = comp[i].get(f"{arm}_spmod_flx_lag_kms", np.nan)
                            good = np.isfinite(fx) & (fx != 0)
                            mvalid = spmod_valid_on(w, ws, good, lag)
                            if not np.isfinite(lag):
                                support_notes.append(f"P{int(man['PILOT_ID'][i])} {arm}: SPMOD lag unmeasured -> unsupported")
                        else:
                            mvalid = np.isfinite(s[f"rvmod_{arm}_MODEL"])
                        pv = erode(valid & mvalid, h)
                        tot |= rest_frame_support(edges_from_centres(w), pv, v, OUT_EDGES, conv)
                    cover[i] = tot
                Nk = cover.sum(0)
                first = np.array([OUT_GRID[c.argmax()] if c.any() else np.nan for c in cover])
                last = np.array([OUT_GRID[len(c) - 1 - c[::-1].argmax()] if c.any() else np.nan for c in cover])
                interior = np.array([int((~c[int(np.argmax(c)):len(c) - int(np.argmax(c[::-1]))]).sum()) for c in cover])
                allk = Nk == n
                ent = {"star_first_A_min_max": [float(np.nanmin(first)), float(np.nanmax(first))],
                       "star_last_A_min_median_max": [float(np.nanmin(last)), float(np.nanmedian(last)), float(np.nanmax(last))],
                       "interior_unsupported_px_per_star_p50_90_max": [float(np.percentile(interior, 50)),
                                                                      float(np.percentile(interior, 90)), int(interior.max())],
                       "n_stars_with_interior_gaps": int((interior > 0).sum()),
                       "all_stars_supported_px": int(allk.sum()),
                       "all_stars_supported_range": ([float(OUT_GRID[allk][0]), float(OUT_GRID[allk][-1])] if allk.any() else None),
                       "pixels_with_zero_stars": int((Nk == 0).sum()),
                       "zero_star_pixels_inside_3650_9800": int(((Nk == 0) & (OUT_GRID <= 9800)).sum())}
                for lab, sel in (("cool", cool), ("hot_rvs", hr), ("hot_sp", hs)):
                    ent[f"last_A_min_{lab}"] = float(np.nanmin(last[sel]))
                sup[f"{opt}_{conv}_h{h}"] = ent
                if conv == "relativistic":
                    curves[f"{opt}_h{h}"] = Nk
    R["support"] = sup
    R["support_notes"] = sorted(set(support_notes))
    np.savez(od / "04_support_curves.npz", grid=OUT_GRID, **curves)

    (od / "04_characterization.json").write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps({k: R[k] for k in ("grids", "masks", "coadd_resolution", "summary", "support")},
                     indent=1, default=float))
    if not a.no_plots:
        plots(S, man, comp, curves, od)
    return 0


def plots(S, man, comp, curves, od):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    reg = np.asarray(man["REGIME"]).astype(str)
    # support curves
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for k, v in curves.items():
        if k.startswith("A_"):
            ax[0].plot(OUT_GRID, v, lw=1, label=k)
            ax[1].plot(OUT_GRID, v, lw=1, label=k)
    ax[0].set(xlabel="rest wavelength [A]", ylabel="stars with paired support", title="Option A, relativistic")
    ax[1].set(xlim=(9700, 10000), xlabel="rest wavelength [A]", title="red end")
    ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(od / "04_paired_support.png", dpi=110); plt.close(fig)
    # hot_sp spectra: observed vs RVMOD vs SPMOD (B arm Balmer region), continuum-matched
    idx = np.nonzero(reg == "hot_sp")[0]
    fig, axs = plt.subplots(len(idx), 1, figsize=(10, 1.9 * len(idx)), sharex=True)
    for ax, i in zip(np.atleast_1d(axs), idx):
        s = S[i]
        w = s["coadd_B_WAVELENGTH"]; fl = s["coadd_B_FLUX"].astype(float)
        iv = np.where(s["coadd_B_MASK"] == 0, s["coadd_B_IVAR"], 0).astype(float)
        _, _, prv = fit_cont(fl, iv, s["rvmod_B_MODEL"], w)
        lag = comp[i].get("B_spmod_flx_lag_kms", np.nan)
        ws, fx = s["spmod_B_WAVELENGTH"], s["spmod_B_MODEL_flx"]
        good = np.isfinite(fx) & (fx != 0)
        sm = shift_model(ws[good], fx[good], w, lag if np.isfinite(lag) else 0)
        okm = np.isfinite(sm)
        _, _, psp = fit_cont(fl, np.where(okm, iv, 0), np.where(okm, sm, 0), w)
        sel = (w > 3750) & (w < 4500)
        norm = np.nanmedian(fl[sel])
        ax.plot(w[sel], fl[sel] / norm, color="0.6", lw=0.6, label="coadd")
        if prv is not None:
            ax.plot(w[sel], prv[sel] / norm, color="C0", lw=0.9, label="RVMOD")
        if psp is not None:
            ax.plot(w[sel], np.where(okm, psp, np.nan)[sel] / norm, color="C3", lw=0.9, label="SPMOD flx")
        ax.text(0.01, 0.8, f"P{int(man['PILOT_ID'][i])}  RVS {man['RVS_TEFF'][i]:.0f}/{man['RVS_LOGG'][i]:.2f}  "
                f"SP {man['SP_TEFF'][i]:.0f}/{man['SP_LOGG'][i]:.2f}  chi2r RV {comp[i].get('B_rvmod_chi2r', np.nan):.2f} "
                f"SP {comp[i].get('B_spmod_chi2r', np.nan):.2f}", transform=ax.transAxes, fontsize=7)
    np.atleast_1d(axs)[0].legend(fontsize=7, loc="upper right")
    np.atleast_1d(axs)[-1].set_xlabel("observed wavelength [A]")
    fig.tight_layout(); fig.savefig(od / "04_hot_sp_rvmod_vs_spmod.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
