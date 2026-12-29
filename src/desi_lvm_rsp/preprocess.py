"""Milestone 3 pilot preprocessing: approved per-star steps (user decisions 2026-11-14,
docs/DECISIONS.md "Milestone 3 - user decisions").

Order for each star (observed spectrum and its paired model are treated identically):
  1. per arm, on the native 0.8 A observed lattice: observed validity = MASK == 0 & IVAR > 0 &
     finite; paired model validity (RVMOD finite; SPMOD both bracketing samples valid);
     pair valid = both                                                    (D-11, D-14)
  2. SPMOD stars only: model = SPMOD fit x smoothed(coadd flux / SPMOD obs), SPMOD mapped to the
     observed frame with SP_RV_ADOP (relativistic)                         (D-31 A, D-33)
  3. arm combination at identical lattice pixels: inverse-variance weights from the observed
     arms, the same weights for the model and the LSF                      (D-13a)
  4. rest frame with the model-source velocity, relativistic               (D-09a, D-09b)
  5. vacuum -> air (IAU standard, Morton 2000)                             (D-10)
  6. flux-conserving bin-overlap resampling to the 0.5 A air grid from 3600 A (D-37; was the 1 A
     MaStar grid from 3650 A); an output pixel is valid
     only if it lies inside the input range and every overlapped input bin is valid; no
     convolution, no fill                                                  (D-13b, D-11, D-12)
  7. normalisation by the median of valid pixels in 5450-5550 A (rest, air); FNORM in
     erg s^-1 cm^-2 A^-1 (= median x 1e-17)                                 (D-15)
Nothing here clusters or writes libraries (see library.py).
"""
from __future__ import annotations

import numpy as np

C_KMS = 299792.458
LATTICE_START, LATTICE_STEP = 3600.0, 0.8
OUT_START, OUT_END, OUT_STEP = 3600.0, 10000.0, 0.5   # D-37 (user 2026-11-14): LVM DRP grid start and step
NORM_WINDOW = (5450.0, 5550.0)
FLUX_UNIT_CGS = 1e-17                       # coadd BUNIT 10**-17 erg/(s cm2 Angstrom)
SPMOD_RATIO_HALFWIDTH_A = 25.0              # D-33 continuum-ratio running median, +-25 A
ARMS = "BRZ"


# ----------------------------------------------------------------------------- wavelengths
def doppler_rest_factor(v_kms):
    """lambda_rest / lambda_obs, relativistic (D-09b)."""
    b = np.asarray(v_kms, float) / C_KMS
    return np.sqrt((1 - b) / (1 + b))


def vac_to_air(lam):
    """IAU standard vacuum -> air (Morton 2000, ApJS 130, 403); lam in Angstrom (vacuum)."""
    lam = np.asarray(lam, float)
    s2 = (1e4 / lam) ** 2
    return lam / (1 + 8.34254e-5 + 2.406147e-2 / (130 - s2) + 1.5998e-4 / (38.9 - s2))


def edges_from_centres(w):
    w = np.asarray(w, float)
    m = 0.5 * (w[1:] + w[:-1])
    return np.concatenate([[w[0] - (m[0] - w[0])], m, [w[-1] + (w[-1] - m[-1])]])


def lattice_index(w):
    k = (np.asarray(w, float) - LATTICE_START) / LATTICE_STEP
    ki = np.rint(k).astype(int)
    if np.max(np.abs(k - ki)) > 1e-6:
        raise ValueError("wavelengths are not on the 3600 + 0.8 k lattice")
    return ki


def output_grid():
    n = int(round((OUT_END - OUT_START) / OUT_STEP)) + 1
    c = OUT_START + OUT_STEP * np.arange(n)
    return c, np.concatenate([c - OUT_STEP / 2, [c[-1] + OUT_STEP / 2]])


# ----------------------------------------------------------------------------- LSF
def lsf_sigma_A(res, step=LATTICE_STEP):
    """Per-pixel LSF sigma [A] from DESI diagonal RESOLUTION data (ndiag, npix): second moment
    of each column.  Columns with zero sum (masked pixels) -> NaN."""
    nd = res.shape[0]
    h = nd // 2
    d = -np.arange(h, -h - 1, -1, dtype=float)[:, None]
    s0 = res.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = (res * d).sum(0) / s0
        var = (res * d ** 2).sum(0) / s0 - mu ** 2
    sig = np.sqrt(np.clip(var, 0, None)) * step
    sig[~(s0 > 0)] = np.nan
    return sig


# ----------------------------------------------------------------------------- SPMOD (D-33)
def running_median_valid(x, valid, halfwidth_px):
    out = np.full(x.size, np.nan)
    idx = np.nonzero(valid)[0]
    if idx.size == 0:
        return out
    xv = x[idx]
    lo = np.searchsorted(idx, np.arange(x.size) - halfwidth_px, side="left")
    hi = np.searchsorted(idx, np.arange(x.size) + halfwidth_px, side="right")
    for k in range(x.size):
        if hi[k] > lo[k]:
            out[k] = np.median(xv[lo[k]:hi[k]])
    return out


def low_weight(ivar, valid, frac, width=125):
    """D-52: True where a valid pixel has ivar < frac x the median valid ivar within +-width//2 pixels.
    Only pixels below frac x the arm maximum can fail, so the median is computed just there."""
    ivar, valid = np.asarray(ivar, float), np.asarray(valid, bool)
    out = np.zeros(ivar.size, bool)
    if not valid.any():
        return out
    h = width // 2
    for k in np.flatnonzero(valid & (ivar < frac * ivar[valid].max())):
        s = slice(max(0, k - h), k + h + 1)
        out[k] = ivar[k] < frac * np.median(ivar[s][valid[s]])
    return out


def spmod_on_arm(w_obs, flux, obs_valid, ws_rest, sp_obs, sp_err, sp_fit, v_sp_kms,
                 halfwidth_A=SPMOD_RATIO_HALFWIDTH_A, sp_linear=False):
    """SPMOD model in coadd flux units on a coadd arm grid (observed frame).

    SPMOD's grid is the SP_RV_ADOP rest frame (verified, reports/04_pilot_retrieval.md 3.2); it is
    mapped to the observed frame by 1/doppler_rest_factor, or with sp_linear (D-47) by the inverse of
    the pipeline's own mapping, w_sp = w_obs (1 - v/c).  obs and fit are linearly
    interpolated (both bracketing samples must be valid: finite, obs != 0, err > 0).
    continuum = running median (+-halfwidth_A, valid pixels only) of coadd flux / SPMOD obs;
    model = fit x continuum.  Returns (model, model_valid)."""
    ws_obs = np.asarray(ws_rest, float) / ((1.0 - v_sp_kms / C_KMS) if sp_linear else doppler_rest_factor(v_sp_kms))
    good = np.isfinite(sp_obs) & np.isfinite(sp_fit) & np.isfinite(sp_err) & (sp_obs != 0) & (sp_err > 0)
    j = np.searchsorted(ws_obs, w_obs)
    inside = (j > 0) & (j < ws_obs.size)
    jj = np.clip(j, 1, ws_obs.size - 1)
    mv = inside & good[jj - 1] & good[jj]
    t = (w_obs - ws_obs[jj - 1]) / (ws_obs[jj] - ws_obs[jj - 1])
    o = (1 - t) * sp_obs[jj - 1] + t * sp_obs[jj]
    f = (1 - t) * sp_fit[jj - 1] + t * sp_fit[jj]
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(mv & obs_valid, flux / o, np.nan)
    step = np.median(np.diff(w_obs))
    cont = running_median_valid(ratio, np.isfinite(ratio), int(round(halfwidth_A / step)))
    model = f * cont
    model_valid = mv & np.isfinite(model)
    return np.where(model_valid, model, np.nan), model_valid


# ----------------------------------------------------------------------------- arms (D-13a)
def combine_arms(arms):
    """arms: list of dicts with lattice index 'k', 'flux', 'ivar', 'valid', 'model', 'sigma'.
    Inverse-variance weights from the observed arm at identical lattice pixels; the model and LSF
    use the same weights.  Returns combined arrays on the full lattice span."""
    kmin = min(int(a["k"].min()) for a in arms)
    kmax = max(int(a["k"].max()) for a in arms)
    n = kmax - kmin + 1
    sw, swf, swm, sws = (np.zeros(n) for _ in range(4))
    for a in arms:
        i = a["k"] - kmin
        v = a["valid"] & (a["ivar"] > 0) & np.isfinite(a["model"]) & np.isfinite(a["sigma"])
        w = np.where(v, a["ivar"], 0.0)
        np.add.at(sw, i, w)
        np.add.at(swf, i, w * np.where(v, a["flux"], 0.0))
        np.add.at(swm, i, w * np.where(v, a["model"], 0.0))
        np.add.at(sws, i, w * np.where(v, a["sigma"], 0.0))
    valid = sw > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {"k": kmin + np.arange(n), "valid": valid, "ivar": sw,
               "flux": np.where(valid, swf / sw, np.nan), "model": np.where(valid, swm / sw, np.nan),
               "sigma": np.where(valid, sws / sw, np.nan)}
    out["wave"] = LATTICE_START + LATTICE_STEP * out["k"]
    return out


# ----------------------------------------------------------------------------- resampling (D-13b)
def overlap_matrix(e_in, e_out):
    """Sparse-like (rows, cols, overlap length) of input bins x output bins; edges increasing."""
    rows, cols, ov = [], [], []
    j0 = np.searchsorted(e_out, e_in[:-1], side="right") - 1
    j1 = np.searchsorted(e_out, e_in[1:], side="left")
    for i in range(e_in.size - 1):
        for j in range(max(j0[i], 0), min(j1[i], e_out.size - 1)):
            o = min(e_in[i + 1], e_out[j + 1]) - max(e_in[i], e_out[j])
            if o > 0:
                rows.append(i); cols.append(j); ov.append(o)
    return np.array(rows, int), np.array(cols, int), np.array(ov, float)


def resample_flux_conserving(e_obs, e_new, flux, var, model, sigma, valid, e_out):
    """Flux-conserving bin-overlap resampling.

    e_obs: input bin edges in the frame where flux is a density (observed vacuum A);
    e_new: the same edges transformed (rest-frame air A), strictly increasing;
    flux/var/model: densities per observed A; sigma: LSF sigma in observed A.
    Output densities per new-frame A on e_out.  An output bin is valid only if it lies inside
    [e_new[0], e_new[-1]] and every overlapping input bin is valid.  Invalid -> NaN (never filled).
    """
    if np.any(np.diff(e_new) <= 0) or np.any(np.diff(e_out) <= 0):
        raise ValueError("edges must increase")
    r, c, ov = overlap_matrix(e_new, e_out)
    din_obs = np.diff(e_obs)
    din_new = np.diff(e_new)
    dout = np.diff(e_out)
    m = e_out.size - 1
    frac = ov / din_new[r]                                  # fraction of input bin i in out bin j
    w = din_obs[r] * frac / dout[c]                         # flux weight
    f = np.zeros(m); vv = np.zeros(m); mo = np.zeros(m); sg = np.zeros(m); cov = np.zeros(m)
    bad = np.zeros(m, bool)
    vi = valid[r]
    np.add.at(bad, c, ~vi)
    np.add.at(f, c, np.where(vi, w * flux[r], 0.0))
    np.add.at(vv, c, np.where(vi, w ** 2 * var[r], 0.0))
    np.add.at(mo, c, np.where(vi, w * model[r], 0.0))
    np.add.at(sg, c, np.where(vi, ov * sigma[r] * din_new[r] / din_obs[r], 0.0))   # sigma in new frame
    np.add.at(cov, c, ov)
    inside = (e_out[:-1] >= e_new[0]) & (e_out[1:] <= e_new[-1])
    ok = inside & ~bad & np.isclose(cov, dout, rtol=0, atol=1e-9)
    with np.errstate(invalid="ignore", divide="ignore"):
        sig = sg / cov
    nan = np.full(m, np.nan)
    return {"flux": np.where(ok, f, nan), "var": np.where(ok, vv, nan), "model": np.where(ok, mo, nan),
            "sigma": np.where(ok, sig, nan), "valid": ok}


# ----------------------------------------------------------------------------- normalisation (D-15)
def normalise(wave, flux, valid, window=NORM_WINDOW):
    sel = valid & (wave >= window[0]) & (wave <= window[1])
    if not sel.any():
        return np.nan, 0
    return float(np.median(flux[sel])), int(sel.sum())


# ----------------------------------------------------------------------------- per star
def process_star(s, model_source, v_kms, a0=None, rv=3.1, ivar_floor=None, sp_linear=False):
    """Run steps 1-7 for one star.  s: dict of retrieved arrays (assemble_pilot npz);
    model_source: 'RVMOD' or 'SPMOD'; v_kms: the model-source velocity (D-09a).
    a0 (D-44, optional): Gaia GSP-Phot A0 [mag at 541.4 nm]; when given and finite, flux, error and
    model are dereddened with Fitzpatrick (1999), R_V = rv, on the output grid before normalisation
    (the law is evaluated at the rest-frame air wavelength; the Doppler/air difference is < 0.1 %).
    None (default) reproduces the earlier, non-dereddened products exactly.
    ivar_floor (D-52) and sp_linear (D-47): see low_weight and spmod_on_arm; the defaults reproduce D-48.
    Returns dict with output-grid arrays (normalised flux/err/model, sigma, valid) and scalars."""
    arms = []
    for arm in ARMS:
        w = s[f"coadd_{arm}_WAVELENGTH"]
        flux = s[f"coadd_{arm}_FLUX"].astype(float)
        ivar = s[f"coadd_{arm}_IVAR"].astype(float)
        ov = (s[f"coadd_{arm}_MASK"] == 0) & (ivar > 0) & np.isfinite(flux)
        if ivar_floor is not None:
            ov = ov & ~low_weight(ivar, ov, ivar_floor)
        sigma = lsf_sigma_A(s[f"coadd_{arm}_RESOLUTION"])
        if model_source == "RVMOD":
            model = s[f"rvmod_{arm}_MODEL"].astype(float)
            mv = np.isfinite(model)
        elif model_source == "SPMOD":
            model, mv = spmod_on_arm(w, flux, ov, s[f"spmod_{arm}_WAVELENGTH"], s[f"spmod_{arm}_MODEL_obs"],
                                     s[f"spmod_{arm}_MODEL_err"], s[f"spmod_{arm}_MODEL_fit"], v_kms,
                                     sp_linear=sp_linear)
        else:
            raise ValueError(model_source)
        arms.append({"k": lattice_index(w), "flux": flux, "ivar": ivar, "valid": ov & mv,
                     "model": model, "sigma": sigma})
    comb = combine_arms(arms)
    e_obs = edges_from_centres(comb["wave"])
    e_new = vac_to_air(e_obs * doppler_rest_factor(v_kms))
    with np.errstate(divide="ignore"):
        var = np.where(comb["valid"], 1.0 / comb["ivar"], np.nan)
    wout, eout = output_grid()
    r = resample_flux_conserving(e_obs, e_new, comb["flux"], var, comb["model"], comb["sigma"],
                                 comb["valid"], eout)
    a0_used = None
    if a0 is not None and np.isfinite(a0):
        from .dust import deredden_factor
        fac = deredden_factor(wout, a0, rv)
        r = {**r, "flux": r["flux"] * fac, "var": r["var"] * fac ** 2, "model": r["model"] * fac}
        a0_used = float(a0)
    nobs, nwin = normalise(wout, r["flux"], r["valid"])
    nmod, _ = normalise(wout, r["model"], r["valid"])
    return {"wave": wout, "flux": r["flux"] / nobs, "err": np.sqrt(r["var"]) / nobs,
            "model": r["model"] / nmod, "sigma": r["sigma"], "valid": r["valid"],
            "fnorm_obs": nobs * FLUX_UNIT_CGS, "fnorm_mod": nmod * FLUX_UNIT_CGS, "n_norm_pix": nwin,
            "n_lattice_valid": int(comb["valid"].sum()), "a0_dereddened": a0_used}
