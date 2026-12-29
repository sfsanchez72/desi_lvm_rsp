"""All-members versus constrained-best-subset comparison inside complete bins (D-39.6).

Definitions: reports/12_comparison_sample.md §3 (review COMP-R1/R2, COMP-F1).  Inputs per bin are the
members' normalised spectra on the common output grid: flux f (n, npix), variance v = err^2 (n, npix)
from the propagated IVAR (preprocess.process_star), and the validity mask (n, npix).  Templates stay
UNWEIGHTED means; the inverse-variance weighted level below is used only inside the scatter test.

Combinations: (a) all members, (b) the k_opt_min3 best by S/N, (c) the best single star.
Null for the scatter test: common signal, independent Gaussian errors with known variances v_i.
Caveats (stated, not solved): the propagated err ignores the normalisation uncertainty and the
pixel-to-pixel covariance from resampling; per-pixel tests are marginal, pixel counts are not
independent trials, so no global p-value over pixels is formed.
"""
import numpy as np
from scipy import stats

# non-overlapping analysis windows (A): split near the DESI arm overlaps (B/R ~5 800 A, R/Z ~7 600 A)
WINDOWS = {"blue": (3600.0, 5800.0), "red": (5800.0, 7600.0), "nir": (7600.0, 10000.0)}
Z_OUTLIER = 3.0


def _masked(f, v, valid):
    ok = np.asarray(valid, bool) & np.isfinite(f) & np.isfinite(v) & (v > 0)
    return np.where(ok, f, 0.0), np.where(ok, v, 0.0), ok


def unweighted_mean(f, v, valid):
    """Per-pixel unweighted mean of the valid members, its noise variance sum(v)/n^2, and n_valid.
    Pixels with n_valid = 0 give NaN."""
    f0, v0, ok = _masked(f, v, valid)
    n = ok.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, f0.sum(0) / n, np.nan)
        var_mean = np.where(n > 0, v0.sum(0) / n ** 2, np.nan)
    return mean, var_mean, n


def scatter_test(f, v, valid):
    """Calibrated heteroscedastic test (inverse-variance level fitted for the test only).
    Returns per-pixel Q, nu = n_valid - 1, PIT u = F_chi2(nu)(Q), the 99 % exceedance flag, and the
    excess-dispersion estimate sigma_int^2 = s^2(ddof=1, about the unweighted mean) - mean(v_i)
    (unbiased under the null; clipping at 0 is left to the summary).  nu < 1 -> NaN."""
    f0, v0, ok = _masked(f, v, valid)
    n = ok.sum(0)
    w = np.where(ok, 1.0 / np.where(ok, v0, 1.0), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu_w = (w * f0).sum(0) / w.sum(0)
        Q = np.where(ok, (f0 - mu_w) ** 2 * w, 0.0).sum(0)
        nu = n - 1
        good = nu >= 1
        Q = np.where(good, Q, np.nan)
        u = np.where(good, stats.chi2.cdf(Q, np.maximum(nu, 1)), np.nan)
        thr = np.where(good, stats.chi2.ppf(0.99, np.maximum(nu, 1)), np.nan)
        exceed = good & (Q > thr)
        mean_u = f0.sum(0) / n
        s2 = np.where(ok, (f0 - mean_u) ** 2, 0.0).sum(0) / nu
        mv = v0.sum(0) / n
        sig_int2 = np.where(good, s2 - mv, np.nan)
    return {"Q": Q, "nu": np.where(good, nu, -1), "u": u, "exceed": exceed, "sigma_int2": sig_int2,
            "n_valid": n}


def subset_difference(f, v, valid, subset):
    """D = mean_b - mean_a with the overlap covariance (b = subset rows, a = all rows).
    mean_a = (S_b + S_r)/n_a  ->  D = S_b (1/n_b - 1/n_a) - S_r/n_a,
    Var(D) = (1/n_b - 1/n_a)^2 sum_b v + sum_r v / n_a^2  (per pixel, valid contributors only).
    Pixels where every valid contributor is in both means (no valid rest, or n_b = n_a) are flagged
    'identical' (D = 0, Var = 0: no test, never 0/0).  Pixels with n_b = 0 are 'undefined'."""
    f0, v0, ok = _masked(f, v, valid)
    sub = np.zeros(f0.shape[0], bool)
    sub[np.asarray(subset, int)] = True
    okb, okr = ok & sub[:, None], ok & ~sub[:, None]
    nb, nr = okb.sum(0), okr.sum(0)
    na = nb + nr
    Sb, Sr = np.where(okb, f0, 0).sum(0), np.where(okr, f0, 0).sum(0)
    Vb, Vr = np.where(okb, v0, 0).sum(0), np.where(okr, v0, 0).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(nb > 0, 1.0 / nb - 1.0 / na, np.nan)
        D = np.where(nb > 0, Sb * c - Sr / na, np.nan)
        var = np.where(nb > 0, c ** 2 * Vb + Vr / na ** 2, np.nan)
    identical = (nb > 0) & (nr == 0)
    testable = (nb > 0) & (nr > 0) & (var > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(testable, D / np.sqrt(np.where(testable, var, 1.0)), np.nan)
    return {"D": D, "var": var, "z": z, "identical": identical, "undefined": nb == 0, "testable": testable}


def leave_one_out(f, v, valid):
    """d_j = f_j - mean of the other valid members; Var(d_j) = v_j + sum_{i!=j} v_i/(m-1)^2 with
    m = n_valid at the pixel (j valid).  z_j = d_j/sqrt(Var); NaN where j invalid or m < 2."""
    f0, v0, ok = _masked(f, v, valid)
    n = ok.sum(0)
    S, V = f0.sum(0), v0.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        others = (S - f0) / (n - 1)
        var = v0 + (V - v0) / (n - 1) ** 2
        z = np.where(ok & (n >= 2), (f0 - others) / np.sqrt(var), np.nan)
    return z


def window_masks(wave):
    """Arm windows plus 'full_grid' (every output pixel).  These are analysis supports, not the
    clustering-feature intersection (not yet defined for bin means); contributor counts are
    reported separately and are not the support definition (review ROUND minor point)."""
    return {k: (wave >= a) & (wave < b) for k, (a, b) in WINDOWS.items()} | {"full_grid": np.ones(wave.size, bool)}


def paired_noise_gain(vm_ref, n_ref, vm_c, n_c, m):
    """Noise improvement of combination c over the reference, on their COMMON valid support only
    (review ROUND-R1): per pixel sqrt(var_ref / var_c), summarised as the median and 16/84 %
    of the paired ratios, with the number of common pixels.  Pixels valid in only one of the two
    are excluded and counted.  This is a standard-error ratio; mean-flux differences between the
    combinations are reported separately (subset_difference), never folded into the gain."""
    a = m & (n_ref > 0) & (vm_ref > 0)
    b = m & (n_c > 0) & (vm_c > 0)
    common = a & b
    out = {"n_common_pix": int(common.sum()), "n_only_ref": int((a & ~b).sum()), "n_only_combo": int((b & ~a).sum())}
    if common.any():
        r = np.sqrt(vm_ref[common] / vm_c[common])
        out.update({"median_paired": float(np.median(r)), "p16": float(np.percentile(r, 16)),
                    "p84": float(np.percentile(r, 84))})
    return out


def _q(x, q):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if x.size else None


def summarise_scatter(T, m, var_mean):
    """Window summary of scatter_test output on pixel mask m."""
    g = m & (T["nu"] >= 1)
    if not g.any():
        return {"n_pix_tested": 0, "n_pix_nvalid_lt2": int((m & (T["nu"] < 1)).sum())}
    nu = T["nu"][g]
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.clip(T["sigma_int2"][g], 0, None) / var_mean[g]
    return {"n_pix_tested": int(g.sum()), "n_pix_nvalid_lt2": int((m & (T["nu"] < 1)).sum()),
            "frac_exceed_99": float(T["exceed"][g].mean()), "mean_Q_over_nu": float(np.mean(T["Q"][g] / nu)),
            "median_u": float(np.median(T["u"][g])), "frac_u_lt_0.01": float(np.mean(T["u"][g] < 0.01)),
            "frac_u_gt_0.99": float(np.mean(T["u"][g] > 0.99)),
            "median_sigma_int_over_sigma_mean_clipped": float(np.median(np.sqrt(ratio))),
            "frac_sigma_int2_negative": float(np.mean(T["sigma_int2"][g] < 0)),
            "nu_median": float(np.median(nu))}


def order_by_sn(sn, tid):
    """Member order: descending S/N, ties by TARGETID (as scripts/propose_binning.py)."""
    return np.lexsort((np.asarray(tid), -np.asarray(sn, float)))


def bin_statistics(wave, f, v, valid, sn, tid, k_opt_min3):
    """All metrics for one complete bin.  f, v, valid: (n, npix); sn, tid: (n,)."""
    order = order_by_sn(sn, tid)
    n = f.shape[0]
    combos = {"all": np.arange(n), "kopt_min3": order[:k_opt_min3], "best_single": order[:1]}
    W = window_masks(wave)
    out = {"n_members": int(n), "k_opt_min3": int(k_opt_min3), "windows": {}}
    means = {c: unweighted_mean(f[i], v[i], valid[i]) for c, i in combos.items()}
    T = scatter_test(f, v, valid)
    Dk = subset_difference(f, v, valid, combos["kopt_min3"])
    Ds = subset_difference(f, v, valid, combos["best_single"])
    L = leave_one_out(f, v, valid)
    for wn, m in W.items():
        w = {}
        snr = {}
        for c, (mu, vm, nv) in means.items():
            g = m & (nv > 0) & (vm > 0)
            snr[c] = _q(np.abs(mu[g]) / np.sqrt(vm[g]), 50)
        w["median_snr_descriptive_own_support"] = snr        # each on its own valid pixels; not divided
        b_mu, b_vm, b_n = means["best_single"]
        w["noise_gain_all_vs_best"] = paired_noise_gain(b_vm, b_n, means["all"][1], means["all"][2], m)
        w["noise_gain_kopt_vs_best"] = paired_noise_gain(b_vm, b_n, means["kopt_min3"][1], means["kopt_min3"][2], m)
        w["noise_gain_kopt_vs_all"] = paired_noise_gain(means["all"][1], means["all"][2],
                                                        means["kopt_min3"][1], means["kopt_min3"][2], m)
        w["scatter"] = summarise_scatter(T, m, means["all"][1])
        for lab, D in (("kopt_min3_vs_all", Dk), ("best_single_vs_all", Ds)):
            t = m & D["testable"]
            w[lab] = {"n_pix_testable": int(t.sum()), "n_pix_identical": int((m & D["identical"]).sum()),
                      "rms_z": float(np.sqrt(np.mean(D["z"][t] ** 2))) if t.any() else None,
                      "frac_abs_z_gt_2.576": float(np.mean(np.abs(D["z"][t]) > 2.576)) if t.any() else None}
        zl = L[:, m]
        w["loo_frac_abs_z_gt_3_per_member"] = [float(np.mean(np.abs(r[np.isfinite(r)]) > Z_OUTLIER))
                                               if np.isfinite(r).any() else None for r in zl]
        out["windows"][wn] = w
    out["identical_bin_kopt_min3"] = bool(k_opt_min3 == n)
    return out


# ------------------------------------------------------------------ pure-noise calibration
def simulate_null(v, valid, rng, signal=1.0):
    """Pure-noise members with the bin's own variances and masks around a common signal."""
    f0, v0, ok = _masked(np.zeros_like(v), v, valid)
    return np.where(ok, signal + rng.normal(size=v.shape) * np.sqrt(v0), np.nan), ok


def calibrate_bin(wave, v, valid, n_real=20, seed=42):
    """Run the scatter test on n_real pure-noise realisations of one bin (actual v and masks).
    Targets under a correct null: frac_exceed_99 ~ 0.01, mean_Q_over_nu ~ 1, median_u ~ 0.5.
    The window values are pooled over realisations; the same masked mixture of n_valid applies to
    the real data, so these (not a fixed-n value) are the comparison reference."""
    rng = np.random.default_rng(seed)
    W = window_masks(wave)
    acc = {k: [] for k in W}
    for _ in range(n_real):
        f, ok = simulate_null(v, valid, rng)
        T = scatter_test(f, v, ok)
        mean, vm, _ = unweighted_mean(f, v, ok)
        for k, m in W.items():
            acc[k].append(summarise_scatter(T, m, vm))
    out = {}
    for k, L in acc.items():
        L = [x for x in L if x.get("n_pix_tested", 0) > 0]
        if not L:
            out[k] = {"n_pix_tested": 0}
            continue
        out[k] = {key: float(np.mean([x[key] for x in L])) for key in
                  ("frac_exceed_99", "mean_Q_over_nu", "median_u", "frac_u_lt_0.01", "frac_u_gt_0.99",
                   "frac_sigma_int2_negative")}
        out[k]["n_pix_tested_per_realisation"] = L[0]["n_pix_tested"]
        out[k]["n_realisations"] = len(L)
    return out
