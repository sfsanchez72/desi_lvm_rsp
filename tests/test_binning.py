"""Stage-1 parameter binning (D-39): faithful port of the MaStar reference, S/N model."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from desi_lvm_rsp import binning as b          # noqa: E402


def test_find_bins_fix_matches_reference_logic_including_first_bin_quirk():
    data = np.array([0.0, 0.05, 0.1, 0.12, 0.3, 0.31, 0.6])
    # min_points 2: edges added only once i >= 2 and width >= 0.1 from the previous edge
    assert b.find_bins_fix(data, 2, 0.1) == [0.0, 0.1, 0.3, 0.6, 0.6]
    # quirk: min_points is the global index, so with min_points 0 every width-step adds an edge
    assert b.find_bins_fix(data, 0, 0.1) == [0.0, 0.1, 0.3, 0.6, 0.6]
    # a large min_points suppresses all interior edges
    assert b.find_bins_fix(data, 100, 0.1) == [0.0, 0.6]


def test_open_edges_and_min_max_membership():
    e = b.open_edges(np.array([0.0, 0.05, 0.1, 0.12, 0.3, 0.31, 0.6]), 0.1, min_points=2)
    assert e[0] == -1000 and e[-1] == 1000
    # (min, max]: a value equal to an interior edge belongs to the lower bin
    j = b.assign(np.array([-5.0, 0.1, 0.1000001, 0.3, 999.0, 2000.0]), e)
    assert j.tolist() == [0, 0, 1, 1, 3, -1]


def test_bin_stars_counts_and_invalid():
    rng = np.random.default_rng(0)
    p = {k: rng.normal(size=500) for k in b.MIN_WIDTH}
    p["FEH"][0] = np.nan
    edges, idx, flat, ids, counts = b.bin_stars(p)
    assert flat[0] == -1 and counts.sum() == 499
    assert set(np.unique(flat[flat >= 0])) == set(ids)


def test_unweighted_mean_threshold_sqrt3():
    # adding a second star helps iff SN2 > SN1/sqrt(3)
    hi = b.sn_of_mean_topk([100.0, 100 / np.sqrt(3) + 1])
    lo = b.sn_of_mean_topk([100.0, 100 / np.sqrt(3) - 1])
    assert hi[1] > hi[0] and lo[1] < lo[0]
    # equal S/N: sqrt(k) gain
    assert np.allclose(b.sn_of_mean_topk([20.0] * 4), 20 * np.sqrt(np.arange(1, 5)))


def test_bin_sn_metrics():
    m = b.bin_sn_metrics([10.0, 100.0, 90.0])
    assert m["k_opt"] == 2 and m["sn_max"] == 100.0
    assert m["sn_all"] < m["sn_kopt"] and m["sn_weighted"] >= m["sn_max"]


def test_constrained_kopt_is_not_clipped_unrestricted_optimum():
    """review BIN-R1 counterexample: SN(k) is non-monotonic; clipping k_opt=1 to 3 is wrong."""
    m = b.bin_sn_metrics([100.0] + [30.0] * 9)
    assert m["k_opt"] == 1 and m["k_opt_min3"] == 10
    curve = b.sn_of_mean_topk([100.0] + [30.0] * 9)
    assert round(curve[2], 4) == 62.2543 and round(m["sn_kopt_min3"], 4) == 99.5037
    # fewer than three members: no constrained optimum
    assert b.bin_sn_metrics([50.0, 40.0])["k_opt_min3"] is None
