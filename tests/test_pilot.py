"""Tests for the PROPOSED coverage selection / pilot design (src/desi_lvm_rsp/pilot.py)."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for d in ("src", "scripts"):
    sys.path.insert(0, str(ROOT / d))

from desi_lvm_rsp import catalog as cat     # noqa: E402
from desi_lvm_rsp import pilot as pl        # noqa: E402


def test_farthest_point_picks_extremes_first_and_is_deterministic():
    z = np.array([[0, 0], [10, 0], [0, 10], [10, 10], [5, 5], [5.1, 5], [4.9, 5]], float)
    sel, rad, curve = pl.farthest_point(z, 5)
    # seed: farthest from the median (5, 5): the four corners tie -> lowest index 0
    assert sel[0] == 0
    assert set(sel[:4].tolist()) == {0, 1, 2, 3}          # all corners before the centre
    assert sel[4] == 4                                    # centre next (ties -> lowest index)
    assert np.all(np.diff(rad[1:]) <= 1e-12)              # selection radii non-increasing
    assert np.all(np.diff(curve) <= 1e-12)                # covering radius non-increasing
    s2, r2, c2 = pl.farthest_point(z, 5)
    assert np.array_equal(sel, s2) and np.array_equal(curve, c2)


def test_farthest_point_rejects_bad_input():
    with pytest.raises(ValueError):
        pl.farthest_point(np.array([[0.0, np.nan]]), 1)
    with pytest.raises(ValueError):
        pl.farthest_point(np.zeros((3, 2)), 4)


def test_covering_radius_matches_bruteforce():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(300, 4))
    sel, _, curve = pl.farthest_point(z, 20, curve_to=40)
    for m in (1, 5, 20):
        d = pl.nearest_distance(z, z[sel[:m]])
        assert np.isclose(d.max(), curve[m - 1])


def test_nearest_distance_bruteforce():
    rng = np.random.default_rng(0)
    z, p = rng.normal(size=(200, 4)), rng.normal(size=(70, 4))
    ref = np.sqrt(((z[:, None] - p[None]) ** 2).sum(-1)).min(1)
    assert np.allclose(pl.nearest_distance(z, p), ref)


def test_dense_cell_picks_highest_sn_then_lowest_row_and_exclusion():
    z = np.array([[0.01, 0], [0.02, 0], [0.03, 0], [0.5, 0], [0.51, 0], [0.9, 0]])
    sn = np.array([10.0, 30.0, 30.0, 5.0, 6.0, 1.0])
    rows = np.array([7, 9, 8, 1, 2, 3])
    picks, _ = pl.dense_cell_picks(z, 2, 0.1, sn, rows)
    assert picks.tolist() == [2, 4]          # densest cell: SN tie 30 -> lower row (8, idx 2)
    picks, _ = pl.dense_cell_picks(z, 2, 0.1, sn, rows, exclude=[0])
    assert picks.tolist() == [4, 5]          # first cell excluded


def synthetic_final(n_cool=400, n_hr=30, n_hs=15, seed=5):
    rng = np.random.default_rng(seed)
    n = n_cool + n_hr + n_hs
    reg = np.array(["cool"] * n_cool + ["hot_rvs"] * n_hr + ["hot_sp"] * n_hs)
    teff = np.where(reg == "cool", rng.uniform(3500, 7000, n),
                    np.where(reg == "hot_rvs", rng.uniform(10000, 15000, n), rng.uniform(15000, 25000, n)))
    m = {"REGIME": reg, "MWSALL_ROW": np.arange(n) * 3 + 11,
         "FINAL_TEFF": teff, "FINAL_LOG10_TEFF": np.log10(teff),
         "FINAL_LOGG": np.where(reg == "hot_sp", rng.uniform(7, 8.5, n), rng.uniform(1.5, 5.2, n)),
         "FINAL_FEH": rng.uniform(-3.5, 0.5, n), "FINAL_ALPHAFE": rng.uniform(-0.2, 1.1, n),
         "SN_B": rng.uniform(5, 100, n), "SN_R": rng.uniform(50, 200, n), "SN_Z": rng.uniform(60, 250, n)}
    return m


def test_select_pilot_roles_regimes_and_uniqueness():
    m = synthetic_final()
    cfg = pl.PilotConfig(n_cool=40, n_hot_rvs=8, n_hot_sp=6, n_common=6)
    s = pl.select_pilot(m, cfg)
    idx, role = s["idx"], s["role"]
    assert idx.size == cfg.total == np.unique(idx).size
    reg = m["REGIME"][idx]
    assert set(reg[role == "cool_fps"]) == {"cool"} and set(reg[role == "common_dense"]) == {"cool"}
    assert set(reg[role == "hot_rvs_fps"]) == {"hot_rvs"} and set(reg[role == "hot_sp_fps"]) == {"hot_sp"}
    assert (role == "hot_sp_fps").sum() == 6


def test_hot_selection_ignores_doubtful_abundances_and_input_untouched():
    m = synthetic_final()
    cfg = pl.PilotConfig(n_cool=30, n_hot_rvs=8, n_hot_sp=6, n_common=5)
    before = {k: np.array(v, copy=True) for k, v in m.items()}
    s1 = pl.select_pilot(m, cfg)
    m2 = {k: np.array(v, copy=True) for k, v in m.items()}
    hot = m2["REGIME"] != "cool"
    m2["FINAL_FEH"][hot] = np.random.default_rng(9).uniform(-4, 1, hot.sum())
    m2["FINAL_ALPHAFE"][hot] = np.random.default_rng(10).uniform(-0.4, 1.2, hot.sum())
    s2 = pl.select_pilot(m2, cfg)
    for r in ("hot_rvs_fps", "hot_sp_fps"):
        assert np.array_equal(s1["idx"][s1["role"] == r], s2["idx"][s2["role"] == r])
    for k in m:
        assert np.array_equal(m[k], before[k])


def test_select_pilot_deterministic():
    m = synthetic_final()
    cfg = pl.PilotConfig(n_cool=25, n_hot_rvs=5, n_hot_sp=5, n_common=5)
    a, b = pl.select_pilot(m, cfg), pl.select_pilot(m, cfg)
    assert np.array_equal(a["idx"], b["idx"]) and np.array_equal(a["role"], b["role"])


def test_cli_end_to_end(tmp_path):
    import propose_pilot as pp
    m = synthetic_final()
    n = len(m["REGIME"])
    rng = np.random.default_rng(1)
    full = dict(m)
    for k in pp.KEEP:
        if k in full:
            continue
        if k in ("SURVEY",):
            full[k] = np.array(["main"] * n)
        elif k in ("PROGRAM",):
            full[k] = np.array(["bright"] * n)
        elif k in ("HEALPIX", "TARGETID", "GAIA_SOURCE_ID", "SP_SUCCESS"):
            full[k] = np.arange(n, dtype=np.int64) + 1000
        elif k.endswith("_SOURCE"):
            full[k] = np.array(["RVS"] * n)
        elif k in ("HOT_BY", "SP_BESTGRID"):
            full[k] = np.array(["x"] * n)
        else:
            full[k] = rng.normal(size=n)
    prov = {"manifest_sha256_content": cat.manifest_digest(full)}
    ip = tmp_path / "final.parquet"
    cat.write_manifest(full, prov, ip)
    before = cat.sha256_file(ip)
    rc = pp.main(["--input", str(ip), "--out-dir", str(tmp_path / "o"),
                  "--manifest-parquet", str(tmp_path / "p.parquet"), "--no-plots"])
    assert rc == 0 and cat.sha256_file(ip) == before
    rows = list(csv.DictReader(open(tmp_path / "o" / "03_pilot_manifest_proposed.csv")))
    assert len(rows) == pl.PilotConfig().total
    assert all(r["COADD_RELPATH"].startswith("spectro/redux/iron/healpix/main/bright/") for r in rows)
    assert {r["ABUNDANCES_USED_FOR_COVERAGE"] for r in rows if r["REGIME"] != "cool"} == {"False"}


def test_farthest_point_repeated_coordinates_gives_distinct_rows():
    # review PILOT-R3 reproduction: previously returned [2, 0, 0]
    sel, rad, curve = pl.farthest_point(np.array([[0., 0.], [0., 0.], [1., 1.]]), 3)
    assert sel.tolist() == [2, 0, 1]
    assert rad[2] == 0.0 and curve[-1] == 0.0
    z = np.array([[1., 1.]] * 4 + [[3., 3.]] * 3)
    sel, rad, curve = pl.farthest_point(z, 7)
    assert sorted(sel.tolist()) == list(range(7))                 # every row exactly once
    assert sel[:2].tolist() == [4, 0] and sel[2:].tolist() == [1, 2, 3, 5, 6]   # zero ties -> lowest row
    assert np.all(curve[1:] == 0.0)


def test_select_pilot_hot_pool_with_repeated_coordinates():
    m = synthetic_final(n_hs=12)
    hs = np.nonzero(m["REGIME"] == "hot_sp")[0]
    m["FINAL_TEFF"][hs] = 20000.0                                 # all hot_sp at one (Teff, log g)
    m["FINAL_LOG10_TEFF"][hs] = np.log10(20000.0)
    m["FINAL_LOGG"][hs] = 8.0
    s = pl.select_pilot(m, pl.PilotConfig(n_cool=20, n_hot_rvs=5, n_hot_sp=10, n_common=5))
    pick = s["idx"][s["role"] == "hot_sp_fps"]
    assert pick.size == 10 == np.unique(pick).size
    assert pick.tolist() == hs[:10].tolist()                       # lowest rows, deterministic


def test_rest_frame_support_red_end_shrinks_for_positive_velocity():
    # PILOT-R1: nominal Z-arm grid 7520-9824 A (0.8 A centres), 1 A output centres to 9824
    cen = 7520.0 + 0.8 * np.arange(2881)
    edges = np.concatenate([cen - 0.4, [cen[-1] + 0.4]])
    out = np.arange(7530.0, 9824.0 + 1.0) - 0.5
    out = np.concatenate([out, [out[-1] + 1.0]])                 # edges of centres 7530..9824
    ok = np.ones(cen.size, bool)
    for conv in ("first_order", "relativistic"):
        s0 = pl.rest_frame_support(edges, ok, 0.0, out, conv)
        # even at v = 0 the 1 A bin centred on 9824 (to 9824.5) overruns the last 0.8 A input
        # edge (9824.4): a 9824 A endpoint is not supported without measured bin edges
        assert (~s0).sum() == 1 and not s0[-1]
        s = pl.rest_frame_support(edges, ok, 274.31, out, conv)   # largest pilot velocity
        assert (~s).sum() == 10 and s[:-10].all()                 # last supported centre 9814 A
        sn = pl.rest_frame_support(edges, ok, -362.43, out, conv)
        assert sn.all()                                           # negative v: red end extends
    bad = ok.copy(); bad[1000] = False
    s = pl.rest_frame_support(edges, bad, 0.0, out, "first_order")
    lost = np.nonzero(~s & s0)[0]                                 # beyond the v = 0 edge loss
    assert lost.size in (1, 2) and np.all(np.abs(7530 + lost - cen[1000]) <= 1.0)   # only bins touching it
    with pytest.raises(ValueError):
        pl.rest_frame_support(edges, ok, 10.0, out, "optical")
