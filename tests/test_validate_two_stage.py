"""Rejection tests for the two-stage validator acceptance checks (review VAL-R1, VAL-R2; D-46)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import validate_two_stage as v                 # noqa: E402


def _nc():
    return np.array([[3, 3, 2, 3, 3, 3], [1, 1, 1, 1, 1, 1]], np.int32), np.array([3, 1])


def test_ncontrib_valid_array_passes():
    nc, n_inp = _nc()
    assert v.ncontrib_problems(nc, n_inp, 0, 0) == []


def test_ncontrib_zero_support_rejected():               # review VAL-R2 counterexample
    nc, n_inp = _nc()
    nc[0, 2] = 0
    P = v.ncontrib_problems(nc, n_inp, 0, 0)
    assert any("NGAPPX" in p for p in P)


def test_ncontrib_d46_documented_gap_accepted_and_limits_enforced():
    nc, n_inp = _nc()
    nc[0, 2:4] = 0
    assert v.ncontrib_problems(nc, n_inp, 2, 1) == []
    assert any("NGAPTPL" in p for p in v.ncontrib_problems(nc, n_inp, 2, 2))
    end = nc.copy(); end[0, 2:4] = 3; end[1, 0] = 0
    assert any("grid end" in p for p in v.ncontrib_problems(end, n_inp, 1, 1))
    assert any("limit" in p for p in v.ncontrib_problems(nc, n_inp, 2, 1, max_gap=1))


def test_gap_exception_only_for_the_approved_set():
    assert v.gap_limit("d57tsnowd", 342) == 5
    for label, n in (("d57tsnowd", 108), ("d57ts", 342), ("d56tsnowd", 342), ("d48ts", 342)):
        assert v.gap_limit(label, n) == v.lib.D46_MAX_GAP_PX == 4
    nc, n_inp = np.ones((2, 12), int), np.array([1, 1])
    nc[0, 3:8] = 0
    assert v.ncontrib_problems(nc, n_inp, 5, 1, v.gap_limit("d57tsnowd", 342)) == []
    assert any("limit" in p for p in v.ncontrib_problems(nc, n_inp, 5, 1, v.gap_limit("d57ts", 342)))
    nc[0, 3:9] = 0
    assert any("limit" in p for p in v.ncontrib_problems(nc, n_inp, 6, 1, v.gap_limit("d57tsnowd", 342)))


def test_ncontrib_shape_dtype_and_excess_rejected():
    nc, n_inp = _nc()
    assert v.ncontrib_problems(nc[:1], n_inp, 0, 0)
    assert v.ncontrib_problems(nc.astype(float), n_inp, 0, 0)
    nc[1, 3] = 2                                          # template 1 has one input
    assert any("exceed" in p for p in v.ncontrib_problems(nc, n_inp, 0, 0))


def test_star_sets_consistent_pass_and_row_order_reported():
    a = np.array([[1, 10], [2, 20], [3, 30]])
    P, info = v.star_set_problems({4: a, 12: a[::-1]}, a, smoke=False)
    assert P == [] and info["same_row_order_all_n"] is False


def test_star_sets_differing_between_n_rejected():       # review VAL-R1 counterexample
    a = np.array([[1, 10], [2, 20], [3, 30]])
    b = a.copy(); b[0, 0] = 99
    P, _ = v.star_set_problems({4: a, 12: b}, a, smoke=False)
    assert any("differs from n=4" in p for p in P)


def test_star_sets_vs_manifest_production_and_smoke():
    man = np.array([[1, 10], [2, 20], [3, 30]])
    sub = man[:2]
    P, _ = v.star_set_problems({4: sub, 12: sub}, man, smoke=False)
    assert any("missing" in p for p in P)
    assert v.star_set_problems({4: sub, 12: sub}, man, smoke=True)[0] == []
    bad = np.array([[1, 10], [7, 70]])
    assert v.star_set_problems({4: bad}, man, smoke=True)[0]
    dup = np.array([[1, 10], [1, 10], [2, 20]])
    assert any("duplicated" in p for p in v.star_set_problems({4: dup}, None, smoke=True)[0])
