"""Comparison statistics (reports/12_comparison_sample.md §3): heteroscedastic null, overlap
variance, identical membership, leave-one-out variance, excess-dispersion convention, calibration."""
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from desi_lvm_rsp import bincompare as bc      # noqa: E402

RNG_SEED = 42


def _null(var_list, npix, rng, signal=1.0):
    v = np.repeat(np.asarray(var_list, float)[:, None], npix, 1)
    f = signal + rng.normal(size=v.shape) * np.sqrt(v)
    return f, v, np.ones_like(v, bool)


# ------------------------------------------------------------------ 1. unequal-noise (heteroscedastic) null
def test_weighted_scatter_test_is_calibrated_for_unequal_variances():
    rng = np.random.default_rng(RNG_SEED)
    f, v, ok = _null([1.0, 1.0, 100.0], 200_000, rng)
    T = bc.scatter_test(f, v, ok)
    assert abs(T["exceed"].mean() - 0.01) < 0.0015          # 1 % under the null
    assert abs(np.mean(T["Q"] / T["nu"]) - 1.0) < 0.02        # mean of reduced chi2 is 1
    assert abs(np.median(T["u"]) - 0.5) < 0.01                 # PIT uniform
    # the median of Q/nu is NOT 1 for small nu (review COMP-F1): chi2.ppf(0.5, 2)/2 = 0.693
    assert abs(np.median(T["Q"] / T["nu"]) - stats.chi2.ppf(0.5, 2) / 2) < 0.01


def test_unweighted_quadratic_form_is_not_chi2_with_unequal_variances():
    """Documents why the unweighted form is not used (review COMP-R1 counterexample)."""
    rng = np.random.default_rng(RNG_SEED)
    f, v, ok = _null([1.0, 1.0, 100.0], 200_000, rng)
    mu = f.mean(0)
    Qu = ((f - mu) ** 2 / v).sum(0)
    n = 3
    expected = (n - 2 + v[:, 0].sum() * (1 / v[:, 0]).sum() / n ** 2) / (n - 1)
    assert abs(expected - 11.89) < 1e-9
    assert abs(Qu.mean() / 2 - expected) < 0.1
    assert (Qu > stats.chi2.ppf(0.99, 2)).mean() > 0.5


def test_excess_dispersion_unbiased_with_ddof1_and_detects_true_scatter():
    rng = np.random.default_rng(RNG_SEED)
    f, v, ok = _null([0.5, 2.0, 4.0, 1.5], 200_000, rng)
    T = bc.scatter_test(f, v, ok)
    assert abs(np.mean(T["sigma_int2"])) < 0.02                # unbiased: E[s2] = mean(v)
    f2 = f + rng.normal(scale=1.0, size=f.shape)        # add intrinsic sigma 1
    T2 = bc.scatter_test(f2, v, ok)
    assert abs(np.mean(T2["sigma_int2"]) - 1.0) < 0.03
    assert T2["exceed"].mean() > 0.05


def test_scatter_test_requires_two_valid_members():
    f = np.array([[1.0, 2.0], [1.5, np.nan]])
    v = np.ones_like(f)
    T = bc.scatter_test(f, v, np.isfinite(f))
    assert np.isnan(T["Q"][1]) and T["nu"][1] == -1 and not T["exceed"][1]
    assert T["nu"][0] == 1


# ------------------------------------------------------------------ 2. overlap-variance formula
def test_subset_difference_variance_matches_monte_carlo():
    rng = np.random.default_rng(RNG_SEED)
    var = [0.2, 0.5, 1.0, 3.0, 8.0]
    f, v, ok = _null(var, 400_000, rng)
    D = bc.subset_difference(f, v, ok, [0, 1, 2])
    nb, na = 3, 5
    analytic = (1 / nb - 1 / na) ** 2 * sum(var[:3]) + sum(var[3:]) / na ** 2
    assert np.allclose(D["var"], analytic)
    direct = f[[0, 1, 2]].mean(0) - f.mean(0)
    assert np.allclose(D["D"], direct)
    assert abs(D["D"].var() / analytic - 1) < 0.01
    assert abs(np.mean(D["z"] ** 2) - 1) < 0.01


def test_subset_difference_respects_masks():
    rng = np.random.default_rng(RNG_SEED)
    f, v, ok = _null([1.0, 2.0, 3.0, 4.0], 10, rng)
    ok[3, :5] = False                       # the only rest member invalid on the first five pixels
    D = bc.subset_difference(f, v, ok, [0, 1, 2])
    assert D["identical"][:5].all() and not D["identical"][5:].any()
    assert np.allclose(D["D"][:5], 0) and np.allclose(D["var"][:5], 0)
    assert np.isnan(D["z"][:5]).all() and np.isfinite(D["z"][5:]).all()


# ------------------------------------------------------------------ 3. identical membership
def test_identical_membership_is_flagged_not_divided():
    rng = np.random.default_rng(RNG_SEED)
    f, v, ok = _null([1.0, 2.0, 3.0], 50, rng)
    with np.errstate(all="raise"):
        D = bc.subset_difference(f, v, ok, [0, 1, 2])     # k_opt_min3 = n
    assert D["identical"].all() and not D["testable"].any()
    assert np.allclose(D["D"], 0) and np.allclose(D["var"], 0) and np.isnan(D["z"]).all()
    s = bc.bin_statistics(np.linspace(4000, 9000, 50), f, v, ok, np.array([30, 20, 10.]), np.arange(3), 3)
    assert s["identical_bin_kopt_min3"]
    assert s["windows"]["full_grid"]["kopt_min3_vs_all"]["rms_z"] is None
    assert s["windows"]["full_grid"]["kopt_min3_vs_all"]["n_pix_identical"] == 50


# ------------------------------------------------------------------ leave-one-out and bin wrapper
def test_leave_one_out_variance():
    rng = np.random.default_rng(RNG_SEED)
    f, v, ok = _null([0.5, 1.0, 4.0], 300_000, rng)
    z = bc.leave_one_out(f, v, ok)
    for j in range(3):
        assert abs(np.var(z[j]) - 1) < 0.01


def test_bin_statistics_orders_by_sn_and_reports_gains():
    rng = np.random.default_rng(RNG_SEED)
    f, v, ok = _null([1.0, 1.0, 100.0], 2000, rng, signal=5.0)
    wave = np.linspace(3600, 9800, 2000)
    s = bc.bin_statistics(wave, f, v, ok, np.array([10.0, 10.0, 1.0]), np.array([3, 2, 1]), 2)
    w = s["windows"]["full_grid"]
    assert w["noise_gain_kopt_vs_best"]["median_paired"] > w["noise_gain_all_vs_best"]["median_paired"]
    assert w["noise_gain_kopt_vs_all"]["median_paired"] > 1      # the low-S/N member hurts the mean
    assert set(s["windows"]) == {"blue", "red", "nir", "full_grid"}


# ------------------------------------------------------------------ pure-noise calibration
def test_calibrate_bin_meets_null_targets_with_masks_and_mixed_nvalid():
    rng = np.random.default_rng(RNG_SEED)
    wave = np.linspace(3600, 9800, 3000)
    v = rng.uniform(0.001, 0.05, size=(6, 3000))
    valid = rng.random((6, 3000)) > 0.15              # scattered masks -> n_valid varies per pixel
    c = bc.calibrate_bin(wave, v, valid, n_real=40, seed=RNG_SEED)["full_grid"]
    assert abs(c["frac_exceed_99"] - 0.01) < 0.003
    assert abs(c["mean_Q_over_nu"] - 1.0) < 0.02
    assert abs(c["median_u"] - 0.5) < 0.01


def test_noise_gain_uses_common_support_review_round_r1():
    """review ROUND-R1 counterexample: identical spectra, signal [1, 1, 100, 100], unit variance,
    the best-ranked star masked on the last two pixels.  On the shared pixels the all-member mean
    improves the noise by exactly sqrt(3); the old ratio of unlike-support medians gave 71.6."""
    f = np.tile([1.0, 1.0, 100.0, 100.0], (3, 1))
    v = np.ones_like(f)
    valid = np.ones_like(f, bool)
    valid[0, 2:] = False                                   # star 0 has the highest S/N rank
    wave = np.array([4000.0, 4001.0, 4002.0, 4003.0])
    s = bc.bin_statistics(wave, f, v, valid, np.array([30.0, 20.0, 10.0]), np.arange(3), 3)
    g = s["windows"]["blue"]["noise_gain_all_vs_best"]
    assert g["n_common_pix"] == 2 and g["n_only_combo"] == 2 and g["n_only_ref"] == 0
    assert abs(g["median_paired"] - np.sqrt(3)) < 1e-12
    # wavelength-dependent signal does not enter the noise gain
    f2 = f * np.array([1.0, 3.0, 50.0, 7.0])
    s2 = bc.bin_statistics(wave, f2, v, valid, np.array([30.0, 20.0, 10.0]), np.arange(3), 3)
    assert abs(s2["windows"]["blue"]["noise_gain_all_vs_best"]["median_paired"] - np.sqrt(3)) < 1e-12
