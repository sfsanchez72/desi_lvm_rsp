"""Milestone 2 tests: approved quality / Gaia / SP-RVS-consistency selection (D-02, D-03, D-04,
D-26, D-27) applied to the D-01 S/N-selected sample."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
for d in ("src", "scripts", "tests"):
    sys.path.insert(0, str(ROOT / d))

from desi_lvm_rsp import catalog as cat                 # noqa: E402
from desi_lvm_rsp import quality_selection as qs        # noqa: E402
from desi_lvm_rsp import sn_selection as sns            # noqa: E402
from test_catalog import make_catalog                   # noqa: E402

QC = qs.QualityConfig()
UP = lambda v: np.nextafter(float(v), np.inf)
DN = lambda v: np.nextafter(float(v), -np.inf)


# ----------------------------------------------------------------------------- unit: helpers
def base(n=1):
    """A manifest/gaia pair of n rows that passes every requirement."""
    m = {"RVS_WARN": np.zeros(n, int), "RR_SPECTYPE": np.array(["STAR"] * n), "PRIMARY": np.ones(n, bool),
         "SP_SUCCESS": np.ones(n, int)}
    for p, v, e in (("TEFF", 5800.0, 50.0), ("LOGG", 4.4, 0.1), ("FEH", -0.2, 0.05), ("ALPHAFE", 0.5, 0.04)):
        m[f"RVS_{p}"], m[f"RVS_{p}_ERR"] = np.full(n, v), np.full(n, e)
        m[f"SP_{p}"], m[f"SP_{p}_ERR"] = np.full(n, v), np.full(n, e)
    g = {"DISTANCE_GSPPHOT": np.full(n, 500.0), "AG_GSPPHOT": np.full(n, 0.1)}
    return m, g


def passes(m, g, qc=QC):
    masks, _ = qs.evaluate(m, g, qc)
    return qs.counts(masks)[1]


def test_config_values_are_the_approved_ones():
    sel = yaml.safe_load(open(ROOT / "config" / "project.yaml"))["selection"]
    qc = qs.QualityConfig.from_config(sel)
    # D-41 (user 2026-11-15) supersedes D-27 for cool stars: adaptive mode, k = 2, min_n = 30;
    # every other field is the approved D-02..D-30 value (the dataclass defaults keep D-27 for unit tests)
    from dataclasses import replace
    assert qc == replace(QC, consistency_mode="adaptive_plane", adaptive_k=2.0, adaptive_min_n=30)
    assert (qc.n_sigma, qc.teff_test_below_k, qc.distance_gt, qc.ag_ge) == (3.0, 10000.0, 0.0, 0.0)
    bad = dict(sel, parameter_source="SP")
    with pytest.raises(ValueError):
        qs.QualityConfig.from_config(bad)


def test_baseline_row_passes():
    m, g = base()
    assert passes(m, g).tolist() == [True]


# ----------------------------------------------------------------------------- three-sigma boundary
# exactly representable 3-4-5 cases: hypot(eR, eS) and 3*hypot are exact in binary floating point
# (|d| = |SP - RVS| is computed exactly when RVS = 0, and for TEFF because 4850..5150 are within a
# factor of two of 5000, Sterbenz)
EXACT = {"LOGG": (0.0, 0.375, 0.5), "FEH": (0.0, 0.375, 0.5), "ALPHAFE": (0.0, 0.1875, 0.25),
         "TEFF": (5000.0, 30.0, 40.0)}


@pytest.mark.parametrize("p", ["LOGG", "FEH", "ALPHAFE", "TEFF"])
def test_three_sigma_boundary(p):
    x, ex, ey = EXACT[p]
    lim = 3.0 * np.hypot(ex, ey)
    assert (x + lim) - x == lim and x - (x - lim) == lim          # construction is exact
    assert abs(UP(x + lim) - x) > lim and abs(DN(x - lim) - x) > lim
    m, g = base(6)
    m[f"RVS_{p}"], m[f"RVS_{p}_ERR"], m[f"SP_{p}_ERR"] = np.full(6, x), np.full(6, ex), np.full(6, ey)
    m[f"SP_{p}"] = np.array([x + lim, x - lim, UP(x + lim), DN(x - lim), DN(x + lim), UP(x - lim)])
    assert passes(m, g).tolist() == [True, True, False, False, True, True]   # inclusive at 3 sigma


def test_sigma_consistency_inclusive_exact():
    t, ok, z = qs.sigma_consistency([0.0], [3.0], [15.0], [4.0], 3.0)      # hypot = 5, 3*5 = 15
    assert t[0] and ok[0] and z[0] == 3.0
    t, ok, z = qs.sigma_consistency([0.0], [3.0], [UP(15.0)], [4.0], 3.0)
    assert t[0] and not ok[0]


@pytest.mark.parametrize("p", ["LOGG", "FEH", "ALPHAFE", "TEFF"])
@pytest.mark.parametrize("field,val", [("RVS_{p}", np.nan), ("SP_{p}", np.nan), ("SP_{p}", np.inf),
                                       ("RVS_{p}_ERR", np.nan), ("SP_{p}_ERR", np.nan),
                                       ("RVS_{p}_ERR", 0.0), ("SP_{p}_ERR", 0.0),
                                       ("RVS_{p}_ERR", -1.0), ("SP_{p}_ERR", -1.0),
                                       ("SP_{p}_ERR", np.inf)])
def test_missing_or_invalid_values_and_errors_fail(p, field, val):
    m, g = base()
    m[field.format(p=p)] = np.array([val])
    assert not passes(m, g)[0]


def test_large_errors_are_not_capped():
    """No uncertainty threshold: a huge but valid error makes the test easy to pass."""
    m, g = base()
    m["SP_LOGG"], m["SP_LOGG_ERR"] = np.array([2.0]), np.array([5.0])
    assert passes(m, g)[0]


# ----------------------------------------------------------------------------- Teff boundary
def test_teff_boundary_at_10000K():
    m, g = base(5)
    m["RVS_TEFF"] = np.array([DN(10000.0), 10000.0, UP(10000.0), 25000.0, np.nan])
    m["SP_TEFF"] = np.full(5, 20000.0)            # wildly inconsistent with every RVS value
    m["SP_SUCCESS"] = np.zeros(5, int)            # failed SP fit: SP Teff cannot make a star hot
    got = passes(m, g)
    assert got.tolist() == [False, True, True, True, False]
    _, extra = qs.evaluate(m, g, QC)
    assert extra["teff_test_applied"].tolist() == [True, False, False, False, False]


def test_hot_rvs_star_skips_all_consistency_tests_but_needs_valid_rvs():
    """D-28 option 1: hot stars are exempt from every SP-RVS test; final RVS values must be valid."""
    m, g = base(4)
    m["RVS_TEFF"] = np.full(4, 12000.0)
    m["SP_TEFF"], m["SP_TEFF_ERR"] = np.full(4, np.nan), np.array([np.nan, -1.0, np.nan, np.nan])
    m["SP_FEH"] = np.array([-0.2, -0.2, 1.0, 1.0])     # inconsistent [Fe/H]: irrelevant for hot stars
    m["SP_LOGG"] = np.full(4, 9.0)
    m["RVS_TEFF_ERR"][3] = np.nan                      # invalid final (RVS) Teff error
    assert passes(m, g).tolist() == [True, True, True, False]
    reg, _ = qs.regimes(m, QC)
    assert reg.tolist() == ["hot_rvs"] * 4


def test_cool_star_with_consistent_teff_passes_and_inconsistent_fails():
    m, g = base(2)
    m["RVS_TEFF"] = np.array([9999.0, 9999.0])
    m["SP_TEFF"] = np.array([9999.0 + 3 * np.hypot(50, 50), 9999.0 + 3 * np.hypot(50, 50) + 1])
    m["SP_SUCCESS"] = np.zeros(2, int)     # otherwise SP Teff >= 10 000 K would make these hot (D-28)
    assert passes(m, g).tolist() == [True, False]


# ----------------------------------------------------------------------------- flag and Gaia cuts
@pytest.mark.parametrize("field,val,ok", [
    ("RVS_WARN", 8, False), ("RVS_WARN", 0, True),
    ("RR_SPECTYPE", "GALAXY", False), ("RR_SPECTYPE", "QSO", False), ("RR_SPECTYPE", "STAR", True),
    ("PRIMARY", False, False), ("PRIMARY", True, True)])
def test_flag_cuts(field, val, ok):
    m, g = base()
    m[field] = np.array([val])
    assert passes(m, g)[0] == ok


@pytest.mark.parametrize("dist,ag,ok", [
    (500.0, 0.0, True), (np.nextafter(0.0, 1.0), 0.0, True), (0.0, 0.1, False), (-10.0, 0.1, False),
    (np.nan, 0.1, False), (np.inf, 0.1, False), (500.0, np.nextafter(0.0, -1.0), False),
    (500.0, -0.01, False), (500.0, np.nan, False), (500.0, 5.0, True)])
def test_gaia_distance_and_attenuation(dist, ag, ok):
    m, g = base()
    g["DISTANCE_GSPPHOT"], g["AG_GSPPHOT"] = np.array([dist]), np.array([ag])
    assert passes(m, g)[0] == ok


def test_no_unapproved_cuts():
    """SP_SUCCESS, log g/Teff grid edges, parallax quality and duplicate Gaia sources are not
    requirements ([Fe/H]/[a/Fe] edges are, D-29, tested separately)."""
    m, g = base(3)
    m["SP_SUCCESS"] = np.array([0, 0, 1])
    m["RVS_FEH"] = m["SP_FEH"] = np.array([-3.99, -3.99, 0.99])          # near but not at D-29 bounds
    m["RVS_LOGG"] = m["SP_LOGG"] = np.array([6.5, 6.5, 6.5])            # RVS log g grid edge: kept
    assert passes(m, g).all()
    masks, _ = qs.evaluate(m, g, QC)
    assert len(masks) == 14 and not any("PARALLAX" in k for k in masks)
    assert not any("SUCCESS" in k for k in masks if not k.startswith("RVS_WARN"))


def test_sequential_and_individual_counts():
    m, g = base(6)
    m["RVS_WARN"][0] = 1                       # fails warn only
    m["PRIMARY"][1] = False; m["RVS_WARN"][1] = 1   # fails warn and primary
    g["DISTANCE_GSPPHOT"][2] = np.nan          # fails distance only
    m["SP_LOGG"][3] = 99.0                     # fails logg only
    masks, _ = qs.evaluate(m, g, QC)
    cnt, final = qs.counts(masks)
    assert final.tolist() == [False, False, False, False, True, True]
    W = next(k for k in masks if k.startswith("RVS_WARN"))
    seq = {s["requirement"]: s for s in cnt["sequential"]}
    assert seq[W]["rejected"] == 2 and seq["PRIMARY"]["rejected"] == 0
    assert cnt["sequential"][-1]["remaining"] == 2
    assert sum(s["rejected"] for s in cnt["sequential"]) == 4
    ind = cnt["individual"]
    assert ind[W] == {"fail_individually": 2, "fail_only_this": 1}
    assert ind["PRIMARY"] == {"fail_individually": 1, "fail_only_this": 0}


def test_duplicate_report_counts_but_does_not_remove():
    man = {"TARGETID": np.array([1, 2, 3, 4]), "GAIA_SOURCE_ID_VALID": np.array([True, True, True, False]),
           "GAIA_SOURCE_ID": np.array([7, 7, 8, 999999])}
    r = qs.duplicate_report(man, np.ones(4, bool))
    assert r["real_source_ids_with_multiple_rows"] == 1 and r["rows_in_duplicated_real_source_ids"] == 2
    assert r["rows_without_valid_gaia_source_id"] == 1 and r["rows"] == 4


# ----------------------------------------------------------------------------- D-28 hot regime
def test_regime_classification_boundaries():
    m, _ = base(8)
    m["RVS_TEFF"] = np.array([9999.0, 10000.0, 6000.0, 6000.0, 6000.0, 6000.0, 6000.0, np.nan])
    m["SP_TEFF"] = np.array([9999.0, 9999.0, 10000.0, DN(10000.0), 15000.0, DN(15000.0), 30000.0, 20000.0])
    m["SP_SUCCESS"] = np.array([1, 1, 1, 1, 1, 1, 0, 1])
    reg, by = qs.regimes(m, QC)
    assert reg.tolist() == ["cool", "hot_rvs", "hot_rvs", "cool", "hot_sp", "hot_rvs", "cool", "hot_sp"]
    assert by.tolist() == ["", "RVS", "SP", "", "SP", "SP", "", "SP"]


def test_hot_sp_parameters_and_sources():
    m, g = base(1)
    m["RVS_TEFF"], m["RVS_LOGG"], m["RVS_WARN"] = np.array([14000.0]), np.array([6.5]), np.array([8])
    m["SP_TEFF"], m["SP_TEFF_ERR"] = np.array([25000.0]), np.array([300.0])
    m["SP_LOGG"], m["SP_LOGG_ERR"] = np.array([8.0]), np.array([0.05])
    m["SP_FEH"], m["SP_ALPHAFE"] = np.array([-10.0]), np.array([np.nan])     # SP sentinel
    g["DISTANCE_GSPPHOT"], g["AG_GSPPHOT"] = np.array([np.nan]), np.array([np.nan])
    assert passes(m, g)[0]                       # RVS_WARN replaced by SP_SUCCESS; no Gaia, no tests
    reg, _ = qs.regimes(m, QC)
    f = qs.final_parameters(m, reg, QC)
    assert (f["FINAL_TEFF"][0], f["FINAL_TEFF_ERR"][0], f["FINAL_LOGG"][0]) == (25000.0, 300.0, 8.0)
    assert (f["FINAL_FEH"][0], f["FINAL_ALPHAFE"][0]) == (m["RVS_FEH"][0], m["RVS_ALPHAFE"][0])
    assert [f[f"{p}_SOURCE"][0] for p in qs.FINAL_PARAMS] == ["SP", "SP", "RVS", "RVS"]
    assert np.isclose(f["FINAL_LOG10_TEFF"][0], np.log10(25000.0))


@pytest.mark.parametrize("field,val", [("SP_TEFF_ERR", np.nan), ("SP_LOGG_ERR", 0.0), ("SP_LOGG", np.nan),
                                       ("RVS_FEH", np.nan), ("RVS_ALPHAFE_ERR", -1.0),
                                       ("RR_SPECTYPE", "GALAXY"), ("PRIMARY", False)])
def test_hot_sp_still_requires_valid_final_values_star_primary(field, val):
    m, g = base(1)
    m["SP_TEFF"], m["SP_LOGG"] = np.array([25000.0]), np.array([8.0])
    m[field] = np.array([val])
    assert not passes(m, g)[0]


def test_hot_sp_requires_sp_success():
    m, g = base(1)
    m["SP_TEFF"], m["SP_LOGG"], m["SP_SUCCESS"] = np.array([25000.0]), np.array([8.0]), np.array([0])
    assert qs.regimes(m, QC)[0][0] == "cool" and not passes(m, g)[0]   # stays cool, fails tests


def test_gaia_required_only_for_cool_stars():
    m, g = base(2)
    m["RVS_TEFF"] = np.array([6000.0, 11000.0])
    m["SP_TEFF"] = np.array([6000.0, 11000.0])
    g["DISTANCE_GSPPHOT"], g["AG_GSPPHOT"] = np.array([np.nan, np.nan]), np.array([np.nan, -1.0])
    assert passes(m, g).tolist() == [False, True]


def test_hot_rvs_requires_rvs_warn():
    m, g = base(1)
    m["RVS_TEFF"], m["SP_TEFF"], m["RVS_WARN"] = np.array([12000.0]), np.array([12000.0]), np.array([8])
    assert not passes(m, g)[0]


def test_config_rejects_unapproved_hot_options():
    sel = yaml.safe_load(open(ROOT / "config" / "project.yaml"))["selection"]
    for k, v in (("gaia_required", True), ("consistency_required", True), ("teff_k", 9000.0),
                 ("sp_sourced_params_from_sp", ["LOGG"])):
        bad = {**sel, "hot_regime": {**sel["hot_regime"], k: v}}
        with pytest.raises(ValueError):
            qs.QualityConfig.from_config(bad)


# ----------------------------------------------------------------------------- D-29 edge cut
@pytest.mark.parametrize("feh,afe,ok", [
    (-3.999, 0.1, False), (UP(-3.999), 0.1, True), (DN(-3.999), 0.1, False), (-4.0000002, 0.1, False),
    (0.999, 0.1, False), (DN(0.999), 0.1, True), (1.0000001, 0.1, False),
    (-0.2, 1.15, True), (-0.2, UP(1.15), False), (-0.2, 1.2, False),
    (-0.2, -0.39, True), (-0.2, DN(-0.39), False), (-0.2, -0.4, False)])
def test_final_edge_cut_boundaries(feh, afe, ok):
    """D-29: [Fe/H] bounds inclusive (<=, >=), [a/Fe] bounds strict (>, <); SP equal to RVS so the
    cool-star consistency tests pass."""
    m, g = base(1)
    m["RVS_FEH"] = m["SP_FEH"] = np.array([feh])
    m["RVS_ALPHAFE"] = m["SP_ALPHAFE"] = np.array([afe])
    assert passes(m, g)[0] == ok


@pytest.mark.parametrize("regime", ["hot_rvs", "hot_sp"])
def test_final_edge_cut_applies_to_hot_stars(regime):
    m, g = base(2)
    m["RVS_TEFF"] = np.full(2, 12000.0)
    if regime == "hot_sp":
        m["SP_TEFF"], m["SP_LOGG"] = np.full(2, 25000.0), np.full(2, 8.0)
    m["RVS_ALPHAFE"] = np.array([0.3, 1.2])          # final [a/Fe] comes from RVS in both regimes
    assert qs.regimes(m, QC)[0].tolist() == [regime] * 2
    assert passes(m, g).tolist() == [True, False]


def test_final_edge_cut_config_values():
    sel = yaml.safe_load(open(ROOT / "config" / "project.yaml"))["selection"]
    qc = qs.QualityConfig.from_config(sel)
    assert (qc.edge_feh_le, qc.edge_feh_ge, qc.edge_alphafe_gt, qc.edge_alphafe_lt) == (-3.999, 0.999, 1.15, -0.39)


# ----------------------------------------------------------------------------- D-30 hot low-alpha cut
@pytest.mark.parametrize("teff,afe,ok", [
    (12000.0, 0.29, False), (12000.0, DN(0.3), False), (12000.0, 0.3, True), (12000.0, 0.8, True),
    (10000.0, 0.1, True), (UP(10000.0), 0.1, False), (9999.0, 0.1, True)])
def test_hot_low_alpha_boundaries(teff, afe, ok):
    """D-30: reject FINAL Teff > 10000 (strict) and FINAL [a/Fe] < 0.3 (strict).  Hot RVS stars
    skip the consistency tests; the 9999 K case is cool and passes them (SP == RVS)."""
    m, g = base(1)
    m["RVS_TEFF"] = m["SP_TEFF"] = np.array([teff])
    m["RVS_ALPHAFE"] = m["SP_ALPHAFE"] = np.array([afe])
    assert passes(m, g)[0] == ok


def test_hot_low_alpha_uses_final_sp_teff_for_hot_sp():
    m, g = base(2)
    m["RVS_TEFF"] = np.array([7000.0, 7000.0])          # RVS cool, but SP makes them hot_sp
    m["SP_TEFF"], m["SP_LOGG"] = np.array([25000.0, 25000.0]), np.array([8.0, 8.0])
    m["RVS_ALPHAFE"] = np.array([0.1, 0.5])
    assert qs.regimes(m, QC)[0].tolist() == ["hot_sp", "hot_sp"]
    assert passes(m, g).tolist() == [False, True]


def test_hot_low_alpha_config_values():
    sel = yaml.safe_load(open(ROOT / "config" / "project.yaml"))["selection"]
    qc = qs.QualityConfig.from_config(sel)
    assert (qc.hotlow_teff_gt, qc.hotlow_alphafe_lt) == (10000.0, 0.3)


# ----------------------------------------------------------------------------- FINAL-R1
def test_sp_triggered_hot_star_with_nonpositive_rvs_teff_rejected():
    """review FINAL-R1 reproduction: SP makes the star hot_rvs, RVS TEFF = 0 is finite with a valid
    error, so the RVS validity check passes; the undefined final log10 Teff must still reject it."""
    m, g = base()
    m["RVS_TEFF"][0] = 0.0
    m["SP_TEFF"][0] = 11000.0
    masks, extra = qs.evaluate(m, g, QC)
    assert qs.regimes(m, QC)[0][0] == "hot_rvs"
    assert not qs.counts(masks)[1][0]
    assert np.isnan(extra["final"]["FINAL_LOG10_TEFF"][0]) and extra["final_log10_teff_undefined"][0]
    assert m["RVS_TEFF"][0] == 0.0                         # original value untouched


@pytest.mark.parametrize("teff", [0.0, -50.0])
def test_cool_star_with_nonpositive_teff_rejected_even_if_consistent(teff):
    m, g = base()
    m["RVS_TEFF"][0] = m["SP_TEFF"][0] = teff              # SP == RVS: consistency test passes
    m["SP_SUCCESS"][0] = 0
    masks, _ = qs.evaluate(m, g, QC)
    assert qs.regimes(m, QC)[0][0] == "cool" and not qs.counts(masks)[1][0]
    k = "final log10 Teff defined (FINAL_TEFF > 0, error > 0)"
    assert not masks[k][0]


# ----------------------------------------------------------------------------- end to end
def add_gaia_columns(path, dist, ag):
    """Extend a synthetic catalogue with GSP-Phot, astrometry and FIBERMAP EBV/REF_EPOCH."""
    with fits.open(path) as h:
        hdus = [h[0].copy()]
        for e in h[1:]:
            cols = list(e.columns)
            n = e.header["NAXIS2"]
            if e.name == "GAIA":
                ra = np.asarray(h["RVTAB"].data["TARGET_RA"], float)
                de = np.asarray(h["RVTAB"].data["TARGET_DEC"], float)
                extra = {"RA": ra, "DEC": de, "REF_EPOCH": np.full(n, 2016.0), "PMRA": np.zeros(n),
                         "PMDEC": np.zeros(n), "EBV": np.full(n, 0.03),
                         "DISTANCE_GSPPHOT": dist, "DISTANCE_GSPPHOT_LOWER": dist * 0.9,
                         "DISTANCE_GSPPHOT_UPPER": dist * 1.1, "AG_GSPPHOT": ag,
                         "AG_GSPPHOT_LOWER": ag - 0.01, "AG_GSPPHOT_UPPER": ag + 0.01}
                cols += [fits.Column(k, "D", array=v) for k, v in extra.items()]
            if e.name == "FIBERMAP":
                cols += [fits.Column("EBV", "E", array=np.full(n, 0.03)),
                         fits.Column("REF_EPOCH", "E", array=np.full(n, 2015.5))]
            new = fits.BinTableHDU.from_columns(cols, name=e.name)
            for k in ("TDIM9", "TDIM10"):
                if k in e.header:
                    new.header[k] = e.header[k]
            hdus.append(new)
    fits.HDUList(hdus).writeto(path, overwrite=True)


@pytest.fixture
def pipeline(tmp_path):
    path = make_catalog(tmp_path / "mwsall.fits")
    n = 40
    dist = np.full(n, 800.0); dist[25] = np.nan; dist[26] = 0.0; dist[[30, 31, 32]] = np.nan
    ag = np.full(n, 0.2); ag[27] = -0.1
    add_gaia_columns(path, dist, ag)
    with fits.open(path, mode="update") as h:          # make most rows pass D-01
        rv = h["RVTAB"].data
        rv["SN_B"][:] = 30.0; rv["SN_R"][:] = 60.0; rv["SN_Z"][:] = 60.0
        rv["SN_B"][39] = 1.0                            # fails D-01 (min < 5)
        sp = h["SPTAB"].data
        rv["TEFF"][30] = 12000.0                        # hot_rvs (no Gaia distance below)
        rv["TEFF"][31], rv["RVS_WARN"][31] = 7000.0, 8  # hot_sp: RVS_WARN must not matter
        sp["TEFF"][31], sp["LOGG"][31] = 25000.0, 8.0
        sp["TEFF"][32] = 12000.0                        # hot by SP only (SP_SUCCESS==1), hot_rvs
        sp["TEFF"][35] = 30000.0                        # SP_SUCCESS==0 (35 % 5 == 0): stays cool
        for r in (31, 32, 35):
            sp["PARAM"][r, 3], sp["PARAM"][r, 4] = sp["TEFF"][r], sp["LOGG"][r]
    man, prov, _ = cat.scan(cat.ScanConfig(str(path)), log=lambda s: None)
    prov["manifest_sha256_content"] = cat.manifest_digest(man)
    pp = tmp_path / "parent.parquet"
    cat.write_manifest(man, prov, pp)
    child, cprov, _ = sns.apply(man, prov, sns.SNCriterion(), parent_path=pp)
    sp = tmp_path / "sn.parquet"
    cat.write_manifest(child, cprov, sp)
    return path, sp


def test_end_to_end_cli(pipeline, tmp_path):
    import apply_quality_selection as app
    path, sp = pipeline
    before = cat.sha256_file(sp)
    d = tmp_path / "diag"
    rc = app.main(["--catalog", str(path), "--input", str(sp), "--out", str(tmp_path / "q.parquet"),
                   "--flags-out", str(tmp_path / "f.parquet"), "--out-dir", str(d)])
    assert rc == 0
    assert cat.sha256_file(sp) == before                               # input preserved
    sn, _ = cat.read_manifest(sp)
    q, qprov = cat.read_manifest(tmp_path / "q.parquet")
    f, _ = cat.read_manifest(tmp_path / "f.parquet")
    assert len(f["MWSALL_ROW"]) == len(sn["MWSALL_ROW"]) and np.array_equal(f["MWSALL_ROW"], sn["MWSALL_ROW"])
    # brute-force expectation from the catalogue itself
    with fits.open(path) as h:
        g = h["GAIA"].data
        rows = sn["MWSALL_ROW"]
        dist, ag = np.asarray(g["DISTANCE_GSPPHOT"])[rows], np.asarray(g["AG_GSPPHOT"])[rows]
    rt, st, spok = sn["RVS_TEFF"], sn["SP_TEFF"], sn["SP_SUCCESS"] == 1
    hot = (rt >= 10000) | (spok & (st >= 10000))
    hsp = spok & (st >= 15000)
    v = lambda a, e: np.isfinite(a) & np.isfinite(e) & (e > 0)
    flags_ok = (sn["RR_SPECTYPE"] == "STAR") & sn["PRIMARY"] & (hsp | (sn["RVS_WARN"] == 0))
    gaia_ok = np.isfinite(dist) & (dist > 0) & np.isfinite(ag) & (ag >= 0)
    cons = np.ones(len(rt), bool)
    for p in ("LOGG", "FEH", "ALPHAFE", "TEFF"):
        x, ex, y, ey = sn[f"RVS_{p}"], sn[f"RVS_{p}_ERR"], sn[f"SP_{p}"], sn[f"SP_{p}_ERR"]
        with np.errstate(invalid="ignore"):
            ok = v(x, ex) & v(y, ey) & (np.abs(y - x) <= 3 * np.sqrt(ex ** 2 + ey ** 2))
        cons &= ok
    rvs_valid = np.all([v(sn[f"RVS_{p}"], sn[f"RVS_{p}_ERR"]) for p in ("TEFF", "LOGG", "FEH", "ALPHAFE")], axis=0)
    hsp_valid = v(sn["SP_TEFF"], sn["SP_TEFF_ERR"]) & v(sn["SP_LOGG"], sn["SP_LOGG_ERR"]) \
        & v(sn["RVS_FEH"], sn["RVS_FEH_ERR"]) & v(sn["RVS_ALPHAFE"], sn["RVS_ALPHAFE_ERR"])
    exp = flags_ok & np.where(~hot, gaia_ok & cons, np.where(hsp, hsp_valid, rvs_valid))
    ff, fa = sn["RVS_FEH"], sn["RVS_ALPHAFE"]                 # final [Fe/H], [a/Fe] are RVS in all regimes
    exp &= ~((ff <= -3.999) | (ff >= 0.999) | (fa > 1.15) | (fa < -0.39))
    fteff = np.where(hsp, sn["SP_TEFF"], sn["RVS_TEFF"])
    exp &= ~((fteff > 10000) & (fa < 0.3))
    fterr = np.where(hsp, sn["SP_TEFF_ERR"], sn["RVS_TEFF_ERR"])
    exp &= (fteff > 0) & np.isfinite(fterr) & (fterr > 0)
    assert {30, 31, 32}.issubset(set(rows[exp].tolist())) and 35 not in set(rows[exp].tolist())
    assert q["MWSALL_ROW"].tolist() == rows[exp].tolist()
    assert {25, 26, 27, 39}.isdisjoint(q["MWSALL_ROW"].tolist())        # Gaia / D-01 failures
    reg = dict(zip(q["MWSALL_ROW"].tolist(), q["REGIME"].tolist()))
    assert (reg[30], reg[31], reg[32]) == ("hot_rvs", "hot_sp", "hot_rvs")
    i31 = q["MWSALL_ROW"].tolist().index(31)
    assert q["FINAL_TEFF"][i31] == 25000.0 and q["FINAL_LOGG"][i31] == 8.0 and q["FEH_SOURCE"][i31] == "RVS"
    assert q["FINAL_FEH"][i31] == q["RVS_FEH"][i31]
    # original values, identifiers and Gaia fields carried unchanged
    idx = np.nonzero(exp)[0]
    for k in sn:
        a, b = np.asarray(sn[k])[idx], q[k]
        assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), k
    assert np.array_equal(q["GAIA_DISTANCE_GSPPHOT"], dist[exp], equal_nan=True)
    assert np.array_equal(q["GAIA_AG_GSPPHOT"], ag[exp], equal_nan=True)
    sep, v = q["GAIA_TARGET_SEP_PM_ARCSEC"], q["GAIA_SOURCE_ID_VALID"]
    assert np.all(sep[v] < 1e-6) and np.all(np.isnan(sep[~v]))      # NaN only without a Gaia source
    assert qprov["input_manifest_file_sha256"] == before and "RVS" in qprov["final_parameters"]
    assert qprov["gaia_association_check"]["source_id_equals_manifest"] is True
    s = json.load(open(d / "02_quality_selected_summary.json"))
    assert s["counts"]["n_final"] == int(exp.sum()) and s["empty_sample"] is False
    for name in ("02_coverage_quality_selected.png", "02_quality_selection_checks.png", "02_final_param_distribution.png"):
        assert (d / name).exists()


def test_association_guard_detects_wrong_rows(pipeline):
    path, sp = pipeline
    sn, _ = cat.read_manifest(sp)
    gaia, _ = qs.read_gaia_rows(path, sn["MWSALL_ROW"] + 0)
    qs.gaia_association(sn, gaia)                                      # correct rows: ok
    shifted = np.minimum(sn["MWSALL_ROW"] + 1, 39)
    _, keep = np.unique(shifted, return_index=True)
    sn2 = {k: np.asarray(v)[keep] for k, v in sn.items()}
    gaia2, _ = qs.read_gaia_rows(path, shifted[keep])
    with pytest.raises(ValueError, match="SOURCE_ID"):
        qs.gaia_association(sn2, gaia2)


def test_rejects_wrong_input_type(pipeline):
    path, sp = pipeline
    sn, prov = cat.read_manifest(sp)
    gaia, meta = qs.read_gaia_rows(path, sn["MWSALL_ROW"])
    assoc, sep = qs.gaia_association(sn, gaia)
    with pytest.raises(ValueError, match="S/N-selected"):
        qs.apply(sn, {"sample_type": "parent"}, gaia, meta, assoc, sep, QC)
    sn["SN_R"] = sn["SN_R"].copy(); sn["SN_R"][0] += 1
    with pytest.raises(ValueError, match="digest"):
        qs.apply(sn, prov, gaia, meta, assoc, sep, QC)


def test_empty_selection_reported(pipeline, tmp_path):
    import apply_quality_selection as app
    path, sp = pipeline
    d = tmp_path / "diag"
    assert app.main(["--catalog", str(path), "--input", str(sp), "--out", str(tmp_path / "q.parquet"),
                     "--flags-out", str(tmp_path / "f.parquet"), "--out-dir", str(d)]) == 0
    assert (d / "02_quality_selection_checks.png").exists()
    conf = yaml.safe_load(open(ROOT / "config" / "project.yaml"))
    conf["selection"]["quality_policy"]["rr_spectype"] = "NO_SUCH_CLASS"     # every row fails
    cp = tmp_path / "c.yaml"
    yaml.safe_dump(conf, open(cp, "w"))
    assert app.main(["--config", str(cp), "--catalog", str(path), "--input", str(sp),
                     "--out", str(tmp_path / "q2.parquet"), "--flags-out", str(tmp_path / "f2.parquet"),
                     "--out-dir", str(d)]) == 0
    s = json.load(open(d / "02_quality_selected_summary.json"))
    assert s["empty_sample"] is True and s["counts"]["n_final"] == 0 and "not produced" in s["plots"]
    assert not (d / "02_quality_selection_checks.png").exists()
    assert not (d / "02_coverage_quality_selected.png").exists()
    assert not (d / "02_final_param_distribution.png").exists()
