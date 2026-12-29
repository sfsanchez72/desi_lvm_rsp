"""D-42 per-star PDF mixtures (RVS, SP, Gaia log g) and weighted map_den."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from desi_lvm_rsp import library as lib          # noqa: E402
from desi_lvm_rsp import pdf_mixture as pm       # noqa: E402


def _stars():
    n = 4
    s = {"REGIME": np.array(["cool", "cool", "cool", "hot_sp"])}
    for p, v, e in (("TEFF", 4500.0, 50.0), ("LOGG", 3.3, 0.05), ("FEH", -0.5, 0.03), ("ALPHAFE", 0.1, 0.02)):
        s[f"FINAL_{p}"], s[f"FINAL_{p}_ERR"] = np.full(n, v), np.full(n, e)
        s[f"SP_{p}"], s[f"SP_{p}_ERR"] = np.full(n, v * (0.9 if p == "TEFF" else 1) - (0.8 if p == "LOGG" else 0)), np.full(n, e)
    s["SP_FEH"][1] = -10.0                       # sentinel -> no SP component
    s["GAIA_LOGG"] = np.array([2.4, np.nan, 2.5, 2.6])
    s["GAIA_LOGG_ERR"] = np.array([0.15, np.nan, 0.15, 0.15])
    return s


def test_components_and_weights():
    c = pm.components(_stars())
    comp = {(int(st), k) for st, k in zip(c["STAR"], c["COMPONENT"])}
    assert comp == {(0, "RVS"), (0, "SP"), (0, "GAIA"), (1, "RVS"), (2, "RVS"), (2, "SP"), (2, "GAIA"), (3, "RVS")}
    for col in ("W", "W_NOGRAV"):
        w = {}
        for st, x in zip(c["STAR"], c[col]):
            w[int(st)] = w.get(int(st), 0) + x
        assert all(abs(v - 1) < 1e-12 for v in w.values())      # each star sums to one in both
    g = c["COMPONENT"] == "GAIA"
    assert np.all(c["W_NOGRAV"][g] == 0)                          # Gaia never enters chemistry/Teff-only maps
    assert sorted(zip(c["STAR"][g].tolist(), np.round(c["LOGG"][g], 6).tolist())) == [(0, 2.4), (0, 2.4), (2, 2.5), (2, 2.5)]
    assert np.allclose(c["TEFF"][c["COMPONENT"] == "RVS"], np.log10(4500.0))


def _pdf_one_star(gaia):
    s = {"REGIME": np.array(["cool"])}
    for p, v, e in (("TEFF", 5000.0, 30.0), ("LOGG", 4.0, 0.05), ("FEH", -2.0, 0.05), ("ALPHAFE", 0.3, 0.03)):
        s[f"FINAL_{p}"], s[f"FINAL_{p}_ERR"] = np.array([v]), np.array([e])
    sp = {"TEFF": 5200.0, "LOGG": 3.5, "FEH": 0.0, "ALPHAFE": 0.0}
    for p in sp:
        s[f"SP_{p}"], s[f"SP_{p}_ERR"] = np.array([sp[p]]), s[f"FINAL_{p}_ERR"].copy()
    s["GAIA_LOGG"], s["GAIA_LOGG_ERR"] = (np.array([2.0]), np.array([0.15])) if gaia else (np.array([np.nan]),) * 2
    c = pm.components(s)
    return c, lib.pdf_cubes(c, np.zeros(c["STAR"].size, int), limits=lib.DESI_PDF_LIMITS,
                            zero_width_fallback=True, weights=pm.projection_weights(c))


def _marg(cube, coord):
    """map_den layout: axis 0 runs along the y column, axis 1 along the x column."""
    return cube.sum(axis=0) if coord == "x" else cube.sum(axis=1)


def _mean(cube, coord, lim):
    p = _marg(cube, coord)
    x = lim[0] + (np.arange(p.size) + 0.5) * (lim[1] - lim[0]) / p.size
    return float((p * x).sum() / p.sum())


def test_gaia_does_not_change_chemistry_and_preserves_companion_marginals():
    """review TS-R1: RVS [Fe/H] -2, SP 0; adding a Gaia log g must not move any projection without
    log g, nor the companion-coordinate marginal of the log g projections."""
    c0, p0 = _pdf_one_star(False)
    c1, p1 = _pdf_one_star(True)
    for idx, xc, yc in lib.PDF_CUBES:
        a, b = p0[idx][0], p1[idx][0]
        if "LOGG" not in (xc, yc):
            assert np.allclose(a, b, rtol=0, atol=1e-15)
        else:
            comp = "x" if yc == "LOGG" else "y"
            assert np.allclose(_marg(a, comp), _marg(b, comp), rtol=0, atol=1e-12)
            assert not np.allclose(a, b)                      # the gravity distribution does change
    met = _mean(p1[7][0], "x", lib.DESI_PDF_LIMITS["MET"])
    assert abs(met - (-1.0)) < 0.03                          # RVS and SP chemistry at equal weight
    # log g marginal: RVS 4.0, SP 3.5, Gaia 2.0 at 1/3 each
    lg = _mean(p1[4][0], "y", lib.DESI_PDF_LIMITS["LOGG"])
    assert abs(lg - (4.0 + 3.5 + 2.0) / 3) < 0.05


def test_weighted_map_den_matches_duplication():
    lims = ((3.0, 4.5), (-0.5, 9.0))
    x, sx, y, sy = np.array([3.6, 3.7]), np.array([0.02, 0.02]), np.array([2.0, 4.0]), np.array([0.2, 0.2])
    a = lib.map_den(x, sx, y, sy, *lims, weights=np.array([2.0, 1.0]))
    b = lib.map_den(np.r_[x, x[:1]], np.r_[sx, sx[:1]], np.r_[y, y[:1]], np.r_[sy, sy[:1]], *lims)
    assert np.allclose(a, b)
    assert np.allclose(lib.map_den(x, sx, y, sy, *lims), lib.map_den(x, sx, y, sy, *lims, weights=np.ones(2)))


def test_gaia_logg_domain_and_sigma():
    lg, s = pm.gaia_logg(np.array([3900.0, 4500.0, 4500.0]), np.full(3, 50.0), np.full(3, 12.0),
                         np.array([1.0, 1.0, 1.0]), np.array([0.05, 0.05, 0.2]), np.zeros(3))
    assert np.isnan(lg[0]) and np.isfinite(lg[1]) and np.isnan(lg[2])     # BC domain; plx/err = 5 < 10
    assert s[1] > pm.MASS_SIGMA_DEX and s[1] < 0.3


def test_hierarchical_weights_equal_bins():
    comp_star = np.array([0, 1, 2, 2])
    star_bin = np.array([10, 10, 20])
    tmpl, w = pm.hierarchical_weights(comp_star, star_bin, {10: 0, 20: 0})
    assert np.allclose(w, [0.25, 0.25, 0.5, 0.5])                      # bin 10: 2 stars; bin 20: 1 star
