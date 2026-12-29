"""D-41 adaptive SP-RVS consistency (quality_selection.adaptive_consistency)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from desi_lvm_rsp import quality_selection as qs      # noqa: E402


def _man(n, rng, teff, logg, feh, alpha, offs):
    man = {}
    for p, x in (("TEFF", teff), ("LOGG", logg), ("FEH", feh), ("ALPHAFE", alpha)):
        man[f"RVS_{p}"] = x
        man[f"RVS_{p}_ERR"] = np.full(n, 0.01)
        sd = 50.0 if p == "TEFF" else 0.05
        man[f"SP_{p}"] = x + offs[p] + rng.normal(scale=sd, size=n)
        man[f"SP_{p}_ERR"] = np.full(n, 0.01)
    return man


def test_local_offsets_removed_and_outliers_rejected():
    rng = np.random.default_rng(42)
    n = 4000
    giant = np.arange(n) < n // 2
    teff = np.where(giant, 4600.0, 5800.0) + rng.uniform(-50, 50, n)
    logg = np.where(giant, 2.6, 4.4) + rng.uniform(-0.05, 0.05, n)
    feh = rng.uniform(-0.5, -0.4, n)
    alpha = rng.uniform(0.10, 0.15, n)
    offs = {"TEFF": 0.0, "LOGG": 0.0, "FEH": 0.0, "ALPHAFE": 0.0}
    man = _man(n, rng, teff, logg, feh, alpha, offs)
    man["SP_LOGG"] = man["SP_LOGG"] + np.where(giant, -0.9, 0.0)      # giants: systematic SP-RVS offset
    man["SP_LOGG"][5] += 1.0                                          # one extreme outlier among giants
    calib = np.ones(n, bool)
    res, tab = qs.adaptive_consistency(man, calib, 2.0, 30)
    t, ok, z, m, s, lvl = res["LOGG"]
    assert abs(np.median(m[giant]) + 0.9) < 0.02 and abs(np.median(m[~giant])) < 0.02
    assert (lvl >= 0).all()
    frac = ok[giant].mean()
    assert 0.93 < frac < 0.97                       # ~95 % within 2 sigma for a Gaussian core
    assert not ok[5]
    # D-27-style zero-centred test would reject almost every giant
    assert (np.abs(man["SP_LOGG"] - man["RVS_LOGG"])[giant] <= 3 * np.hypot(0.01, 0.01)).mean() < 0.01
    assert any(r["level"] == -1 and r["parameter"] == "LOGG" for r in tab)


def test_sparse_cells_fall_back_to_global_and_invalid_rows_fail():
    rng = np.random.default_rng(1)
    n = 200
    teff = rng.uniform(3500, 7500, n)                # spread thin: few cells reach min_n
    logg = rng.uniform(0, 5, n)
    man = _man(n, rng, teff, logg, rng.uniform(-2, 0, n), rng.uniform(0, 0.4, n),
               {"TEFF": 30.0, "LOGG": 0.1, "FEH": 0.0, "ALPHAFE": 0.0})
    man["SP_FEH"][0] = np.nan
    man["RVS_ALPHAFE_ERR"][1] = 0.0
    res, tab = qs.adaptive_consistency(man, np.ones(n, bool), 2.0, 1000)
    for p in ("TEFF", "LOGG"):
        t, ok, z, m, s, lvl = res[p]
        assert (lvl == -1).all()                     # no cell reaches 1000 -> global offset
        assert np.allclose(m, np.median((man[f"SP_{p}"] - man[f"RVS_{p}"])))
    assert not res["FEH"][0][0] and not res["FEH"][1][0]
    assert not res["ALPHAFE"][0][1] and not res["ALPHAFE"][1][1]


def test_calibration_rows_only_define_offsets():
    rng = np.random.default_rng(2)
    n = 1000
    man = _man(n, rng, np.full(n, 5000.0), np.full(n, 4.0), np.full(n, -0.5), np.full(n, 0.1),
               {"TEFF": 0.0, "LOGG": 0.0, "FEH": 0.0, "ALPHAFE": 0.0})
    calib = np.zeros(n, bool)
    calib[:500] = True
    man["SP_LOGG"][500:] += 5.0                      # non-calibration rows are wild
    res, _ = qs.adaptive_consistency(man, calib, 2.0, 30)
    t, ok, z, m, s, lvl = res["LOGG"]
    assert abs(m[0]) < 0.01 and ok[:500].mean() > 0.9 and not ok[500:].any()


def test_no_calibration_rows_fail_everyone_without_error():
    rng = np.random.default_rng(3)
    n = 10
    man = _man(n, rng, np.full(n, 5000.0), np.full(n, 4.0), np.full(n, -0.5), np.full(n, 0.1),
               {"TEFF": 0.0, "LOGG": 0.0, "FEH": 0.0, "ALPHAFE": 0.0})
    res, tab = qs.adaptive_consistency(man, np.zeros(n, bool), 2.0, 30)
    assert not any(res[p][1].any() for p in res)
    assert all(r["n"] == 0 for r in tab)
