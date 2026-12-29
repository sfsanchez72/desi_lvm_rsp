"""Coefficient-weighted PDF parameters (desi_lvm_rsp.pdf_propagation)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from desi_lvm_rsp import library as lib            # noqa: E402
from desi_lvm_rsp import pdf_propagation as pp     # noqa: E402

LIM = lib.DESI_PDF_LIMITS


def _cubes(params, errs):
    org = {k: np.array(v, float) for k, v in params.items()}
    org.update({"e_" + k: np.array(v, float) for k, v in errs.items()})
    return lib.pdf_cubes(org, np.arange(len(params["TEFF"])), limits=LIM)


def test_single_template_recovers_its_gaussian():
    c = _cubes({"TEFF": [3.75], "LOGG": [4.0], "MET": [-1.0], "ALPHAM": [0.2]},
               {"TEFF": [0.02], "LOGG": [0.3], "MET": [0.2], "ALPHAM": [0.1]})
    st = pp.marginal_stats(pp.mixture(c, [1.0]), LIM)
    # map_den uses sigma_c = 2 * sigma / range (notebook cell 9): the stored width is 2 sigma
    for p, mu, s in (("TEFF", 3.75, 0.04), ("LOGG", 4.0, 0.6), ("MET", -1.0, 0.4), ("ALPHAM", 0.2, 0.2)):
        assert abs(st[p]["mean"] - mu) < 0.01 * (LIM[p][1] - LIM[p][0])
        assert abs(st[p]["std"] - s) < 0.15 * s


def test_two_templates_mean_and_spread_follow_coefficients():
    c = _cubes({"TEFF": [3.6, 3.9], "LOGG": [4.5, 2.5], "MET": [0.0, -2.0], "ALPHAM": [0.0, 0.4]},
               {"TEFF": [0.01] * 2, "LOGG": [0.1] * 2, "MET": [0.05] * 2, "ALPHAM": [0.03] * 2})
    st = pp.marginal_stats(pp.mixture(c, [3.0, 1.0]), LIM)
    assert abs(st["MET"]["mean"] - (-0.5)) < 0.03 and abs(st["LOGG"]["mean"] - 4.0) < 0.05
    # mixture spread ~ sqrt(w1 w2) * separation for narrow components
    assert abs(st["MET"]["std"] - np.sqrt(0.75 * 0.25) * 2.0) < 0.05
    mc = pp.coefficient_mc(c, [3.0, 1.0], [0.3, 0.3], LIM, n=100)
    assert 0 < mc["MET"] < st["MET"]["std"]
