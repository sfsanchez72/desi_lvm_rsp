"""Pilot preprocessing steps (synthetic data)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import preprocess as pp     # noqa: E402


def test_doppler_relativistic_and_vac_to_air_reference_values():
    assert pp.doppler_rest_factor(0.0) == 1.0
    # review DOP-R2: tolerance tight enough to separate the conventions (relativistic vs optical
    # differ by ~5e-7 at 300 km/s).  Convention source: RVSpecFit 4611b33 spec_fit.py L478-479
    # evaluates templates at lam * sqrt((1-beta)/(1+beta))
    for v in (300.0, -300.0, 584.21):
        b = v / pp.C_KMS
        f = pp.doppler_rest_factor(v)
        assert np.isclose(f, np.sqrt((1 - b) / (1 + b)), rtol=1e-14, atol=0)
        assert not np.isclose(f, 1 / (1 + b), rtol=1e-9, atol=0)          # not the optical factor
        assert not np.isclose(f, 1 - b, rtol=1e-9, atol=0)                # not the radio factor
        assert np.isclose(f * pp.doppler_rest_factor(-v), 1.0, rtol=1e-15, atol=0)   # roundtrip
    assert pp.doppler_rest_factor(300.0) < 1 < pp.doppler_rest_factor(-300.0)       # recession shortens
    # equivalent optical velocity reproduces the same factor exactly
    b = 300.0 / pp.C_KMS
    z = np.sqrt((1 + b) / (1 - b)) - 1
    assert np.isclose(pp.doppler_rest_factor(300.0), 1 / (1 + z), rtol=1e-14, atol=0)
    # H-alpha 6564.61 vac -> 6562.80 air (standard tables, +-0.01 A)
    assert abs(pp.vac_to_air(6564.61) - 6562.80) < 0.01
    assert abs(pp.vac_to_air(8544.44) - 8542.09) < 0.01


def test_lsf_sigma_gaussian_and_masked_columns():
    offs = np.arange(5, -6, -1)
    col = np.exp(-0.5 * (offs / 1.2) ** 2); col /= col.sum()
    res = np.repeat(col[:, None], 20, axis=1); res[:, 7] = 0
    s = pp.lsf_sigma_A(res)
    assert np.isnan(s[7]) and np.allclose(np.delete(s, 7), 1.2 * 0.8, atol=1e-3)


def test_combine_arms_inverse_variance_and_same_weights_for_model():
    a = {"k": np.array([0, 1, 2]), "flux": np.array([1., 2., 3.]), "ivar": np.array([1., 1., 1.]),
         "valid": np.array([True, True, True]), "model": np.array([10., 20., 30.]), "sigma": np.ones(3)}
    b = {"k": np.array([2, 3]), "flux": np.array([6., 4.]), "ivar": np.array([2., 1.]),
         "valid": np.array([True, False]), "model": np.array([60., 40.]), "sigma": np.array([2., 2.])}
    c = pp.combine_arms([a, b])
    assert c["valid"].tolist() == [True, True, True, False]
    assert np.isclose(c["flux"][2], (3 * 1 + 6 * 2) / 3) and np.isclose(c["model"][2], (30 + 120) / 3)
    assert np.isclose(c["sigma"][2], (1 + 4) / 3) and np.isnan(c["flux"][3])
    with pytest.raises(ValueError):
        pp.lattice_index(np.array([3600.1]))


def test_resampling_conserves_flux_and_propagates_invalid():
    e = np.linspace(5000, 5100, 126)                     # 0.8 A bins
    f = 2.0 + np.sin(e[:-1] / 7.0)
    valid = np.ones(f.size, bool)
    eo = np.arange(5005.5, 5095.6, 1.0)
    r = pp.resample_flux_conserving(e, e, f, np.ones(f.size), f, np.ones(f.size), valid, eo)
    # integral over the covered range is conserved
    inside = (e[:-1] >= eo[0]) & (e[1:] <= eo[-1])
    tot_in = np.sum(f[inside] * np.diff(e)[inside])
    assert r["valid"].all()
    part = np.sum(r["flux"] * np.diff(eo))
    # boundary bins partially overlap; compare with exact overlap integral
    ref = sum(f[i] * max(0, min(e[i + 1], eo[-1]) - max(e[i], eo[0])) for i in range(f.size))
    assert np.isclose(part, ref)
    # a constant density stays constant under a stretch of the frame (flux conserving density)
    e2 = e * 0.999
    r2 = pp.resample_flux_conserving(e, e2, np.ones(f.size), np.ones(f.size), np.ones(f.size),
                                     np.ones(f.size), valid, np.arange(5000.5, 5090.6, 1.0))
    assert np.allclose(r2["flux"][r2["valid"]], 1 / 0.999)
    v = valid.copy(); v[60] = False                      # 5048.0-5048.8
    r3 = pp.resample_flux_conserving(e, e, f, np.ones(f.size), f, np.ones(f.size), v, eo)
    lost = (eo[:-1] + 0.5)[~r3["valid"]]
    assert set(lost.tolist()) <= {5048.0, 5049.0} and len(lost) >= 1
    assert np.isnan(r3["flux"][~r3["valid"]]).all()
    assert not pp.resample_flux_conserving(e, e, f, np.ones(f.size), f, np.ones(f.size), valid,
                                           np.array([4990.0, 4991.0, 4992.0]))["valid"].any()


def test_spmod_on_arm_reconstructs_flux_units():
    w = 3600 + 0.8 * np.arange(500)
    cont = 50 + 0.01 * (w - 3600)
    line = 1 - 0.4 * np.exp(-0.5 * ((w - 3800) / 1.5) ** 2)
    flux = cont * line
    v = 40.0
    ws_rest = np.arange(3570.0, 4020.0, 0.5)
    ws_obs = ws_rest / pp.doppler_rest_factor(v)
    norm_line = 1 - 0.4 * np.exp(-0.5 * ((ws_obs - 3800) / 1.5) ** 2)
    model, mv = pp.spmod_on_arm(w, flux, np.ones(w.size, bool), ws_rest, norm_line, np.full(ws_rest.size, 0.01),
                                norm_line, v)
    assert mv[10:-10].all()
    hw = 32                                               # +-25 A running-median half-window in px
    inner = mv.copy(); inner[:hw] = inner[-hw:] = False
    # linear interpolation of the 0.5 A SPMOD grid: <= 1 % at the core of a sigma = 1.5 A line
    assert np.allclose(model[inner], flux[inner], rtol=1e-2)
    assert np.median(np.abs(model[inner] / flux[inner] - 1)) < 1e-4
    # within one half-window of the arm ends the running median is biased for a sloped continuum
    edge = mv & ~inner
    assert np.max(np.abs(model[edge] / flux[edge] - 1)) < 0.005
    bad = norm_line.copy(); bad[200] = 0.0                # SPMOD masked sample -> unsupported
    _, mv2 = pp.spmod_on_arm(w, flux, np.ones(w.size, bool), ws_rest, bad, np.full(ws_rest.size, 0.01), norm_line, v)
    assert (~mv2).sum() >= 1 and (~mv2).sum() <= 4


def test_normalise_median_window():
    w = np.arange(5400.0, 5600.0)
    f = np.where((w >= 5450) & (w <= 5550), 3.0, 100.0)
    val = np.ones(w.size, bool); val[60] = False
    m, n = pp.normalise(w, f, val)
    assert m == 3.0 and n == 100


def test_low_weight_rejects_only_negligible_ivar():
    iv = np.full(400, 0.1); iv[200:203] = [1e-9, 1e-12, 5e-5]; iv[300] = 1e-3; iv[350] = 0.0
    v = iv > 0
    assert np.flatnonzero(pp.low_weight(iv, v, 1e-3)).tolist() == [200, 201, 202]
    ramp = np.geomspace(1e-5, 1.0, 400)                   # a smooth throughput drop is not rejected
    assert not pp.low_weight(ramp, ramp > 0, 1e-3).any()


def test_spmod_linear_mapping_matches_pipeline_grid():
    v = 200.0
    w = 3600 + 0.8 * np.arange(500)
    cen = 3800.0
    ws = np.arange(3560.0, 4040.0, 0.5)                   # pipeline grid: w_sp = w_obs (1 - v/c)
    line = 1 - 0.4 * np.exp(-0.5 * ((ws / (1 - v / pp.C_KMS) - cen) / 1.5) ** 2)
    m, mv = pp.spmod_on_arm(w, np.ones(w.size), np.ones(w.size, bool), ws, np.ones(ws.size), np.full(ws.size, 0.01),
                            line, v, sp_linear=True)
    core = mv & (np.abs(w - cen) < 6)
    assert abs(np.sum(w[core] * (1 - m[core])) / np.sum(1 - m[core]) - cen) < 0.01
