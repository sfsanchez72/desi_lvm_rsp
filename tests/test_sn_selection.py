"""Milestone 2 D-01 tests: approved S/N criterion
finite(SN_B,SN_R,SN_Z) & max > 50 (strict) & min >= 5 (inclusive), applied to the parent manifest.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from desi_lvm_rsp import catalog as cat          # noqa: E402
from desi_lvm_rsp import coverage as cov         # noqa: E402
from desi_lvm_rsp import sn_selection as sns     # noqa: E402
from test_catalog import make_catalog            # noqa: E402

CRIT = sns.SNCriterion()                         # defaults 50 / 5
f32 = np.float32
UP = lambda v: np.nextafter(f32(v), f32(np.inf))     # next float32 above v (stored dtype)
DN = lambda v: np.nextafter(f32(v), f32(-np.inf))


def ok(b, r, z, crit=CRIT):
    return bool(sns.sn_criterion_pass(np.array([b], f32), np.array([r], f32), np.array([z], f32), crit)[0])


# ----------------------------------------------------------------------------- boundaries
def test_defaults_are_the_approved_values():
    assert (CRIT.max_threshold, CRIT.min_threshold) == (50.0, 5.0)
    conf = yaml.safe_load(open(ROOT / "config" / "project.yaml"))["selection"]
    assert sns.SNCriterion.from_config(conf) == CRIT


@pytest.mark.parametrize("perm", [(0, 1, 2), (1, 0, 2), (2, 1, 0)])   # each arm takes each role
def test_max_boundary_at_50_strict(perm):
    def arms(mx):
        v = [mx, 10.0, 10.0]
        return [v[i] for i in perm]
    assert not ok(*arms(50.0))                 # exactly 50 fails (strict)
    assert not ok(*arms(DN(50.0)))
    assert ok(*arms(UP(50.0)))                 # next float32 above 50 passes
    assert ok(*arms(50.0 + 1e-3))


@pytest.mark.parametrize("perm", [(0, 1, 2), (1, 0, 2), (2, 1, 0)])
def test_min_boundary_at_5_inclusive(perm):
    def arms(mn):
        v = [mn, 60.0, 30.0]
        return [v[i] for i in perm]
    assert ok(*arms(5.0))                      # exactly 5 passes (inclusive)
    assert ok(*arms(UP(5.0)))
    assert not ok(*arms(DN(5.0)))              # next float32 below 5 fails
    assert not ok(*arms(5.0 - 1e-3))


def test_both_boundaries_together_and_float64_inputs():
    assert ok(UP(50.0), 5.0, 5.0)
    assert not ok(50.0, 5.0, 5.0)
    # float64 inputs immediately around the thresholds
    b = np.array([np.nextafter(50.0, 99), 50.0, 60.0, 60.0])
    m = np.array([5.0, 5.0, 5.0, np.nextafter(5.0, 0)])
    got = sns.sn_criterion_pass(b, m, m, CRIT)
    assert got.tolist() == [True, False, True, False]


@pytest.mark.parametrize("arm", [0, 1, 2])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_in_any_arm_fails(arm, bad):
    v = [60.0, 60.0, 60.0]
    assert ok(*v)
    v[arm] = bad
    assert not ok(*v)                          # +inf would otherwise satisfy max > 50
    fin, mx, mn = sns.sn_extrema(*[np.array([x]) for x in v])
    assert not fin[0] and np.isnan(mx[0]) and np.isnan(mn[0])


def test_thresholds_configurable():
    c = sns.SNCriterion(max_threshold=30.0, min_threshold=10.0)
    assert ok(UP(30.0), 10.0, 10.0, c) and not ok(30.0, 10.0, 10.0, c)
    assert not ok(40.0, DN(10.0), 20.0, c)
    with pytest.raises(ValueError):
        sns.SNCriterion.from_config({"sn_criterion": {"arms": ["SN_R"], "max_threshold": 50, "min_threshold": 5}})
    with pytest.raises(KeyError):
        sns.SNCriterion.from_config({})


# ----------------------------------------------------------------------------- parent containment
def _prov(**kw):
    p = {"sn_threshold": 20.0, "sn_comparison": ">", "sn_definitions": list(cat.SN_DEFINITIONS),
         "rows_scanned": 10, "max_rows": None}
    p.update(kw)
    return p


def test_parent_containment_checks():
    sns.check_parent_contains(_prov(), CRIT)
    sns.check_parent_contains(_prov(sn_comparison=">="), CRIT)
    sns.check_parent_contains(_prov(sn_threshold=50.0), CRIT)          # x > 50 implies x > 50
    with pytest.raises(ValueError, match="rescan"):
        sns.check_parent_contains(_prov(sn_threshold=60.0), CRIT)
    with pytest.raises(ValueError, match="pilot"):
        sns.check_parent_contains(_prov(max_rows=5), CRIT)
    sns.check_parent_contains(_prov(max_rows=5), CRIT, allow_partial=True)
    with pytest.raises(ValueError, match="single-arm"):
        sns.check_parent_contains(_prov(sn_definitions=["SN_MIN_BRZ"]), CRIT)
    with pytest.raises(ValueError, match="lacks"):
        sns.check_parent_contains({"sn_threshold": 20.0}, CRIT)


# ----------------------------------------------------------------------------- applied to a manifest
def make_sn_catalog(path):
    """Synthetic catalogue (real formats) with S/N rows placed at and around 50 and 5."""
    make_catalog(path)
    with fits.open(path, mode="update") as h:
        rv = h["RVTAB"].data
        rows = {20: (50.0, 30.0, 30.0), 21: (UP(50.0), 30.0, 30.0), 22: (60.0, 5.0, 40.0),
                23: (60.0, DN(5.0), 40.0), 24: (np.nan, 70.0, 70.0), 25: (70.0, 70.0, np.inf),
                26: (5.0, 10.0, UP(50.0)), 27: (40.0, 45.0, 49.9), 28: (4.0, 4.0, 200.0),
                29: (UP(50.0), -np.inf, 60.0), 30: (55.0, 55.0, 55.0)}
        for r, (b, rr, z) in rows.items():
            rv["SN_B"][r], rv["SN_R"][r], rv["SN_Z"][r] = b, rr, z
    expect = {20: False, 21: True, 22: True, 23: False, 24: False, 25: False, 26: True,
              27: False, 28: False, 29: False, 30: True}
    return path, expect


@pytest.fixture
def parent(tmp_path):
    path, expect = make_sn_catalog(tmp_path / "mwsall.fits")
    man, prov, _ = cat.scan(cat.ScanConfig(str(path)), log=lambda s: None)
    prov["manifest_sha256_content"] = cat.manifest_digest(man)
    mp = tmp_path / "parent.parquet"
    cat.write_manifest(man, prov, mp)
    return path, mp, expect


def test_apply_boundaries_and_equals_direct_catalogue_evaluation(parent):
    path, mp, expect = parent
    man, prov = cat.read_manifest(mp)
    child, cprov, okm = sns.apply(man, prov, CRIT, parent_path=mp)
    sel = set(child["MWSALL_ROW"].tolist())
    for r, e in expect.items():
        assert (r in sel) == e, r
    # filtering the parent == applying D-01 to every catalogue row (no rescan needed)
    with fits.open(path) as h:
        rv = h["RVTAB"].data
        direct = np.nonzero(sns.sn_criterion_pass(rv["SN_B"], rv["SN_R"], rv["SN_Z"], CRIT))[0]
    assert child["MWSALL_ROW"].tolist() == direct.tolist()


def test_child_preserves_parent_columns_order_and_provenance(parent):
    path, mp, _ = parent
    before = cat.sha256_file(mp)
    man, prov = cat.read_manifest(mp)
    child, cprov, okm = sns.apply(man, prov, CRIT, parent_path=mp)
    idx = np.nonzero(okm)[0]
    for k, v in man.items():                                     # every parent column, unchanged
        a, b = np.asarray(v)[idx], child[k]
        if a.dtype.kind == "f":
            assert np.array_equal(a, b, equal_nan=True), k
        else:
            assert np.array_equal(a, b), k
    assert np.all(np.diff(child["MWSALL_ROW"]) > 0)              # parent (catalogue) order
    assert set(child) - set(man) == {"SN_MAX_BRZ", "SN_MIN_BRZ", "RVS_COORD4D_USABLE", "SP_COORD4D_USABLE"}
    assert np.all(child["SN_MAX_BRZ"] > 50) and np.all(child["SN_MIN_BRZ"] >= 5)
    assert cprov["parent_manifest_file_sha256"] == before
    assert cprov["parent_manifest_content_digest"] == prov["manifest_sha256_content"]
    assert cprov["parent_provenance"] == prov
    assert cprov["sn_criterion"]["max_threshold"] == 50.0 and cprov["sn_criterion"]["min_threshold"] == 5.0
    assert "intermediate" in cprov["sample_type"]
    assert cprov["manifest_sha256_content"] == cat.manifest_digest(child)
    assert cat.sha256_file(mp) == before                        # parent file untouched


def test_digest_mismatch_refused(parent):
    _, mp, _ = parent
    man, prov = cat.read_manifest(mp)
    man["SN_R"] = man["SN_R"].copy()
    man["SN_R"][0] += 1
    with pytest.raises(ValueError, match="digest"):
        sns.apply(man, prov, CRIT)


def test_no_other_cut_applied(parent):
    """Rows that fail flags, duplicates, Gaia fill, non-STAR, bad params are all retained."""
    _, mp, _ = parent
    man, prov = cat.read_manifest(mp)
    child, _, okm = sns.apply(man, prov, CRIT)
    direct = sns.sn_criterion_pass(man["SN_B"], man["SN_R"], man["SN_Z"], CRIT)
    assert np.array_equal(okm, direct)
    assert len(child["TARGETID"]) == int(direct.sum())


def test_coord4d_usable_recorded_for_teff0(tmp_path):
    path = make_catalog(tmp_path / "c.fits")
    with fits.open(path, mode="update") as h:
        rv = h["RVTAB"].data
        rv["SN_B"][11], rv["SN_R"][11], rv["SN_Z"][11] = 60.0, 60.0, 60.0
    man, prov, _ = cat.scan(cat.ScanConfig(str(path)), log=lambda s: None)
    child, _, _ = sns.apply(man, prov, CRIT)
    i = int(np.nonzero(child["MWSALL_ROW"] == 11)[0][0])
    assert child["RVS_TEFF"][i] == 0.0 and not child["RVS_COORD4D_USABLE"][i]   # kept, unusable
    assert np.array_equal(child["RVS_COORD4D_USABLE"], cov.usable_4d(child, "RVS"))


def test_cli_end_to_end(parent, tmp_path):
    import apply_sn_selection as app
    _, mp, expect = parent
    out = tmp_path / "child.parquet"
    rc = app.main(["--parent", str(mp), "--out", str(out), "--out-dir", str(tmp_path / "d")])
    assert rc == 0
    child, cprov = cat.read_manifest(out)
    s = json.load(open(tmp_path / "d" / "02_sn_selected_summary_full.json"))
    assert s["counts"]["selected_rows"] == len(child["TARGETID"]) == cprov["n_selected_rows"]
    assert {r for r, e in expect.items() if e} <= set(child["MWSALL_ROW"].tolist())
    c = s["counts"]
    assert c["parent_rows"] == (c["selected_rows"] + c["parent_any_arm_nonfinite"]
                                + c["parent_finite_max_le_max_threshold"]
                                + c["parent_finite_max_gt_but_min_lt_min_threshold"])
    assert (tmp_path / "d" / "02_coverage_sn_selected_RVS.png").stat().st_size > 0
    with pytest.raises(SystemExit):
        app.main(["--parent", str(mp), "--out", str(mp), "--no-plots"])   # parent never overwritten


def test_empty_selection_reported_not_crashing(parent, tmp_path):
    """M2-F1: a legitimately empty selection gives zero counts, no percentiles and no stale plots."""
    import apply_sn_selection as app
    _, mp, _ = parent
    d = tmp_path / "d"
    rc = app.main(["--parent", str(mp), "--out", str(tmp_path / "c.parquet"), "--out-dir", str(d)])
    assert rc == 0 and (d / "02_coverage_sn_selected_RVS.png").exists()       # earlier non-empty run
    conf = yaml.safe_load(open(ROOT / "config" / "project.yaml"))
    conf["selection"]["sn_criterion"]["max_threshold"] = 1.0e6
    cp = tmp_path / "conf.yaml"
    yaml.safe_dump(conf, open(cp, "w"))
    rc = app.main(["--config", str(cp), "--parent", str(mp), "--out", str(tmp_path / "e.parquet"),
                   "--out-dir", str(d)])
    assert rc == 0
    child, prov = cat.read_manifest(tmp_path / "e.parquet")
    assert len(child["TARGETID"]) == 0 and prov["n_selected_rows"] == 0
    s = json.load(open(d / "02_sn_selected_summary_full.json"))
    assert s["empty_sample"] is True and s["counts"]["selected_rows"] == 0
    assert all(v is None for v in s["selected_sn_percentiles_p0.5_p50_p99.5"].values())
    assert s["selected_sample_counts"]["rows"] == 0 and "not produced" in s["plots"]
    assert not (d / "02_coverage_sn_selected_RVS.png").exists()                # stale figure removed
    assert not (d / "02_coverage_sn_selected_SP.png").exists()
