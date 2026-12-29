"""D-44 Fitzpatrick (1999) extinction for dereddening."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from desi_lvm_rsp import dust     # noqa: E402


def test_normalised_at_a0_wavelength_and_monotonic():
    assert abs(dust.a_lambda_over_a0(np.array([5414.0]))[0] - 1.0) < 1e-12
    w = np.linspace(3600, 10000, 500)
    r = dust.a_lambda_over_a0(w)
    assert np.all(np.diff(r) < 0)                       # extinction decreases with wavelength


def test_standard_band_ratios_r31():
    # F99, R_V = 3.1, monochromatic: A_B/A_V ~ 1.32 (4400 A), A_I/A_V ~ 0.59 (8000 A), relative to 5470 A
    r = dust.a_lambda_over_a0(np.array([4400.0, 5470.0, 8000.0]))
    rel = r / r[1]
    assert 1.28 < rel[0] < 1.36
    assert 0.55 < rel[2] < 0.63


def test_deredden_factor_and_range_guard():
    f = dust.deredden_factor(np.array([5414.0, 9000.0]), 0.5)
    assert abs(f[0] - 10 ** 0.2) < 1e-12 and 1 < f[1] < f[0]
    assert np.allclose(dust.deredden_factor(np.array([4000.0]), 0.0), 1.0)
    with pytest.raises(ValueError):
        dust.a_lambda_over_a0(np.array([2000.0]))


def test_process_star_dereddening_is_optional_and_consistent():
    """a0=None reproduces the old output; a0>0 multiplies flux, error and model by the same factor
    (then each is renormalised), so the obs/model ratio and S/N are unchanged."""
    import glob
    from desi_lvm_rsp import preprocess as pp
    root = Path(__file__).resolve().parents[1]
    files = sorted(glob.glob(str(root / "data/interim/pilot_spectra/pilot_0*.npz")))
    if not files:
        pytest.skip("pilot spectra not available")
    s = dict(np.load(files[0]))
    a = pp.process_star(s, "RVMOD", 0.0)
    b = pp.process_star(s, "RVMOD", 0.0, a0=None)
    c = pp.process_star(s, "RVMOD", 0.0, a0=0.5)
    for k in ("flux", "err", "model", "valid"):
        assert np.array_equal(a[k], b[k], equal_nan=True)
    v = a["valid"] & c["valid"]
    assert c["a0_dereddened"] == 0.5 and a["a0_dereddened"] is None
    # blue gains relative to red after dereddening
    w = a["wave"]
    blue, red = v & (w < 4500), v & (w > 8000)
    assert np.median(c["flux"][blue]) / np.median(c["flux"][red]) > np.median(a["flux"][blue]) / np.median(a["flux"][red])
    assert np.allclose((c["flux"] / c["err"])[v], (a["flux"] / a["err"])[v])


def test_neighbour_a0_median_radius_growth_and_distance_window():
    rng = np.random.default_rng(42)
    n = 4000
    ra = rng.uniform(0, 10, n); dec = rng.uniform(-5, 5, n)
    d = 10 ** rng.uniform(2.5, 3.5, n)
    a0 = 0.1 * d / 1000.0                       # extinction grows with distance
    # star 1: dense field, d = 1 kpc -> ~0.1; star 2: far from any reference -> NaN
    est, sc, nn, rad = dust.neighbour_a0([5.0, 100.0], [0.0, 60.0], [1000.0, 1000.0], ra, dec, d, a0)
    assert abs(est[0] - 0.1) < 0.01 and nn[0] >= 20 and rad[0] == 1.0
    assert np.isnan(est[1]) and np.isnan(rad[1])
    # distance outside the reference range -> no neighbours in the distance window
    est2, *_ = dust.neighbour_a0([5.0], [0.0], [50.0], ra, dec, d, a0)
    assert np.isnan(est2[0])


def test_d45_policy_sources_and_no_fallback():
    rng = np.random.default_rng(42)
    n = 4000
    rra = rng.uniform(0, 10, n); rdec = rng.uniform(-5, 5, n)
    rd = 10 ** rng.uniform(2.5, 3.5, n)
    ref = (rra, rdec, rd, 0.1 * rd / 1000.0)
    # 0 cool 4000 K (bad GSP-Phot 0.7) dense field 1 kpc -> EMPIRICAL ~0.1
    # 1 cool 4000 K at 50 pc (no references) -> NONE/NO_NEIGHBOURS, never GSP-Phot 0.7
    # 2 cool 4000 K without usable parallax -> NONE/NO_DISTANCE
    # 3 cool 5500 K -> GSPPHOT 0.3 ; 4 hot with A0 -> GSPPHOT ; 5 hot without A0 -> EMPIRICAL
    # 6 cool 5500 K without A0 -> NONE/NO_GSPPHOT
    reg = ["cool", "cool", "cool", "cool", "hot_rvs", "hot_sp", "cool"]
    teff = [4000, 4000, 4000, 5500, 9000, 20000, 5500]
    ag = [0.7, 0.7, 0.7, 0.3, 0.2, np.nan, np.nan]
    plx = [1.0, 20.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    ple = [0.05, 0.05, 0.5, 0.05, 0.05, 0.05, 0.05]
    ra = [5.0] * 7; dec = [0.0] * 7
    o = dust.d45_a0(reg, teff, ag, plx, ple, ra, dec, ref)
    assert list(o["SOURCE"]) == ["EMPIRICAL", "NONE", "NONE", "GSPPHOT", "GSPPHOT", "EMPIRICAL", "NONE"]
    assert list(o["STATUS"]) == ["CORRECTED", "NO_NEIGHBOURS", "NO_DISTANCE", "CORRECTED", "CORRECTED",
                                 "CORRECTED", "NO_GSPPHOT"]
    assert abs(o["A0"][0] - 0.1) < 0.01 and abs(o["A0"][5] - 0.1) < 0.01
    assert np.all(np.isnan(o["A0"][[1, 2, 6]]))
    assert o["A0"][3] == 0.3 and o["A0"][4] == 0.2
    assert o["NNB"][0] >= 20 and o["RADIUS"][0] == 1.0 and np.isfinite(o["SCATTER"][0])
    assert o["NNB"][3] == 0 and np.isnan(o["SCATTER"][3])
    # reference selection
    r = dust.d45_reference(["cool", "cool", "hot_rvs", "cool"], [5500, 4000, 6000, 6500], [0.1, 0.1, 0.1, np.nan],
                           [1.0] * 4, [0.05] * 4, [0.0] * 4, [0.0] * 4)
    assert r[0].size == 1 and abs(r[2][0] - 1000.0) < 1e-9
