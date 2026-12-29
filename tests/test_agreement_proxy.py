"""Gaia gravity proxy of scripts/agreement_study.py: documented BC_G branch only (review REC-R2)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import agreement_study as ag      # noqa: E402


def test_bc_domain_boundaries():
    T = np.array([3999.0, 4000.0, 6000.0, 8000.0, 8001.0])
    lg = ag.logg_astro(T, np.full(5, 12.0), np.full(5, 2.0), np.zeros(5))
    assert np.isnan(lg[0]) and np.isnan(lg[4])
    assert np.isfinite(lg[1:4]).all()
    assert ag.BC_DOMAIN == (4000.0, 8000.0)


def test_mass_and_zero_point_sensitivity():
    one = ag.logg_astro(np.array([4500.0]), np.array([12.0]), np.array([1.0]), np.array([0.1]))
    heavy = ag.logg_astro(np.array([4500.0]), np.array([12.0]), np.array([1.0]), np.array([0.1]), mass=1.5)
    assert abs(heavy[0] - one[0] - np.log10(1.5)) < 1e-12
    zp = ag.logg_astro(np.array([4500.0]), np.array([12.0]), np.array([1.0]), np.array([0.1]), plx_zp=0.017)
    assert abs(zp[0] - one[0] - 2 * np.log10(1.017)) < 1e-12      # 0.4 * 5 log10(plx ratio)


def test_solar_values_near_4p44():
    # the Sun at 10 pc: G ~ 4.67, BC_G(5772) = 0.06 -> M_bol ~ 4.73 -> log g ~ 4.43
    lg = ag.logg_astro(np.array([5772.0]), np.array([4.67]), np.array([100.0]), np.array([0.0]))
    assert abs(lg[0] - 4.438) < 0.02
