"""Helpers of scripts/characterize_pilot.py (synthetic data only)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for d in ("src", "scripts"):
    sys.path.insert(0, str(ROOT / d))
import characterize_pilot as ch     # noqa: E402


def gauss_res(n, sig, nd=11):
    h = nd // 2
    offs = np.arange(h, -h - 1, -1)
    col = np.exp(-0.5 * (offs / sig) ** 2)
    col /= col.sum()
    return np.repeat(col[:, None], n, axis=1), offs


def test_apply_resolution_matches_scipy_dia_convention():
    from scipy.sparse import dia_matrix
    rng = np.random.default_rng(1)
    n = 40
    res = rng.uniform(size=(11, n))
    offs = np.arange(5, -6, -1)                       # desispec Resolution offsets
    m = rng.normal(size=n)
    ref = dia_matrix((res, offs), shape=(n, n)) @ m
    assert np.allclose(ch.apply_resolution(res, m), ref)


def test_lsf_sigma_recovers_gaussian_width():
    res, _ = gauss_res(30, 1.3)
    sig, s0 = ch.lsf_sigma_pix(res)
    assert np.allclose(s0, 1) and np.allclose(sig, 1.3, atol=0.01)


def test_erode_grows_invalid_and_trims_edges():
    v = np.ones(20, bool); v[10] = False
    e = ch.erode(v, 2)
    assert not e[8:13].any() and e[2:8].all() and e[13:18].all()
    assert not e[:2].any() and not e[-2:].any()
    assert np.array_equal(ch.erode(v, 0), v)


def test_best_lag_recovers_shift_and_fit_cont_is_scale_free():
    w = np.linspace(5000, 5200, 800)
    m = 1 - 0.5 * np.exp(-0.5 * ((w - 5100) / 0.8) ** 2) - 0.3 * np.exp(-0.5 * ((w - 5050) / 0.6) ** 2)
    obs = 3.0 * (1 + 1e-4 * (w - 5100)) * ch.shift_model(w, m, w, 12.0)
    iv = np.where(np.isfinite(obs), 1e4, 0.0)
    obs = np.nan_to_num(obs)
    v, _ = ch.best_lag(obs, iv, w, w, m, np.arange(-30, 30.01, 0.5))
    assert abs(v - 12.0) < 0.3
    chi2, dof, _ = ch.fit_cont(obs, iv, ch.shift_model(w, m, w, 12.0), w)
    assert chi2 / dof < 1e-6


def test_spmod_interior_gap_propagates_to_support():
    # RET-R2: a model gap inside the SPMOD range must not be bridged; unknown lag -> unsupported
    ws = np.arange(5000.0, 5100.0, 0.5)
    good = np.ones(ws.size, bool); good[100:104] = False          # 5050.0-5051.5 invalid
    w = np.arange(5010.0, 5090.0, 0.8)
    mvalid = ch.spmod_valid_on(w, ws, good, 0.0)
    lost = w[~mvalid]
    assert lost.size > 0 and lost.min() > 5049.5 and lost.max() < 5052.0
    m2 = ch.spmod_valid_on(w, ws, good, 300.0)                    # shifted by +5 A
    assert w[~m2].min() > 5054.5 and w[~m2].max() < 5057.1
    assert not ch.spmod_valid_on(w, ws, good, np.nan).any()
