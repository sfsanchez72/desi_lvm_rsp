"""Milestone 2 tests: catalogue reading, S/N selection, parameter validity, reproducibility,
identifier preservation, duplicates, NaNs and boundary values.

Synthetic catalogues reproduce the column formats of mwsall-pix-iron.fits (RVTAB/SPTAB/
FIBERMAP/SCORES/GAIA, GAIA.SOURCE_ID with TNULL=999999).  The optional real-catalogue test
needs DESI_MWSALL and is skipped (not passed) without it.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from desi_lvm_rsp import catalog as cat      # noqa: E402
from desi_lvm_rsp import coverage as cov     # noqa: E402

THR = 20.0


def make_catalog(path, n=40, seed=1, misalign=False, sp_misalign=False):
    rng = np.random.default_rng(seed)
    tid = np.arange(1000, 1000 + n, dtype=np.int64)
    tid[5] = tid[4]                                   # duplicate TARGETID (two surveys)
    sn_r = rng.uniform(1, 60, n).astype(np.float32)
    sn_b = (sn_r * 0.6).astype(np.float32)
    sn_z = (sn_r * 1.2).astype(np.float32)
    sn_r[0], sn_b[0], sn_z[0] = 20.0, 5.0, 5.0        # exactly at threshold: must NOT pass
    sn_r[1], sn_b[1], sn_z[1] = np.nextafter(np.float32(20), np.float32(30)), 1.0, 1.0
    sn_r[2], sn_b[2], sn_z[2] = np.nan, 30.0, 30.0    # NaN SN_R, B/Z pass
    sn_r[3], sn_b[3], sn_z[3] = 10.0, 10.0, 25.0      # only Z passes
    for k in (4, 5, 6, 7, 8, 9):
        sn_r[k], sn_b[k], sn_z[k] = 50.0, 40.0, 45.0
    teff = rng.uniform(3500, 9000, n)
    logg = rng.uniform(0, 5, n)
    feh = rng.uniform(-2.5, 0.4, n)
    afe = rng.uniform(-0.2, 0.6, n)
    teff[6] = np.nan                                  # invalid parameter
    logg[7] = -0.5; logg[8] = 6.5                     # catalogue extremes (grid edges)
    feh[9] = 1.0; feh[10] = -4.0
    teff[11] = 0.0                                    # non-physical, log10 undefined
    err = lambda: rng.uniform(0.01, 0.2, n)
    teff_err = rng.uniform(10, 200, n)
    teff_err[12] = np.nan
    surveys = np.array(["main"] * n, dtype="U7"); surveys[5] = "sv3"
    progs = np.array(["bright"] * n, dtype="U6"); progs[3] = "dark"
    prim = np.ones(n, bool); prim[5] = False
    rv = [fits.Column("VRAD", "D", array=rng.normal(0, 50, n), unit="km s-1"),
          fits.Column("VRAD_ERR", "D", array=np.full(n, 1.0)),
          fits.Column("LOGG", "D", array=logg), fits.Column("TEFF", "D", array=teff, unit="K"),
          fits.Column("ALPHAFE", "D", array=afe), fits.Column("FEH", "D", array=feh),
          fits.Column("LOGG_ERR", "D", array=err()), fits.Column("TEFF_ERR", "D", array=teff_err, unit="K"),
          fits.Column("ALPHAFE_ERR", "D", array=err()), fits.Column("FEH_ERR", "D", array=err()),
          fits.Column("VSINI", "D", array=np.zeros(n)),
          fits.Column("RVS_WARN", "K", array=np.where(np.arange(n) % 7 == 0, 8, 0)),
          fits.Column("REF_ID", "K", array=tid * 10), fits.Column("REF_CAT", "2A", array=["G2"] * n),
          fits.Column("TARGET_RA", "D", array=rng.uniform(0, 360, n)),
          fits.Column("TARGET_DEC", "D", array=rng.uniform(-10, 60, n)),
          fits.Column("TARGETID", "K", array=tid),
          fits.Column("SN_B", "E", array=sn_b), fits.Column("SN_R", "E", array=sn_r),
          fits.Column("SN_Z", "E", array=sn_z), fits.Column("SUCCESS", "L", array=np.ones(n, bool)),
          fits.Column("RR_SPECTYPE", "6A", array=["STAR"] * (n - 1) + ["QSO"]),
          fits.Column("HEALPIX", "K", array=np.full(n, 10813)),
          fits.Column("SURVEY", "7A", array=surveys), fits.Column("PROGRAM", "6A", array=progs),
          fits.Column("PRIMARY", "L", array=prim)]
    sp_par = np.column_stack([feh, afe, np.zeros(n), teff, logg])
    cov_ = np.zeros((n, 5, 5))
    for i, s in enumerate([0.05, 0.03, 0.04, 25.0, 0.07]):
        cov_[:, i, i] = s ** 2
    cov_[13, 3, 3] = -1.0                             # negative variance -> invalid SP error
    sp_tid = tid.copy()
    if sp_misalign:
        sp_tid[[20, 21]] = sp_tid[[21, 20]]
    sp = [fits.Column("SUCCESS", "K", array=np.where(np.arange(n) % 5 == 0, 0, 1)),
          fits.Column("TARGETID", "K", array=sp_tid),
          fits.Column("BESTGRID", "8A", array=["m_rdesi1"] * n),
          fits.Column("TEFF", "D", array=teff, unit="K"), fits.Column("LOGG", "D", array=logg),
          fits.Column("FEH", "D", array=feh), fits.Column("ALPHAFE", "D", array=afe),
          fits.Column("LOG10MICRO", "D", array=np.zeros(n)),
          fits.Column("PARAM", "5D", array=sp_par), fits.Column("COVAR", "25D", array=cov_.reshape(n, 25)),
          fits.Column("SNR_MED", "D", array=sn_r.astype(float)),
          fits.Column("RV_ADOP", "D", array=np.zeros(n)), fits.Column("RV_ERR", "D", array=np.ones(n))]
    fm_tid = tid.copy()
    if misalign:
        fm_tid[[10, 11]] = fm_tid[[11, 10]]
    fm = [fits.Column("TARGETID", "K", array=fm_tid), fits.Column("COADD_FIBERSTATUS", "J", array=np.zeros(n))]
    sc = [fits.Column("TARGETID", "K", array=tid)] + [
        fits.Column(f"MEDIAN_COADD_SNR_{a}", "E", array=sn_r) for a in "BRZ"]
    src = tid * 7 + 3
    src[[14, 15]] = 999999                            # Gaia fill value
    src[16] = src[17]                                 # same Gaia source, two PRIMARY rows
    ga = [fits.Column("SOURCE_ID", "K", array=src, null=999999)]
    hdus = [fits.PrimaryHDU()]
    for name, cols in (("RVTAB", rv), ("SPTAB", sp), ("FIBERMAP", fm), ("SCORES", sc), ("GAIA", ga)):
        h = fits.BinTableHDU.from_columns(cols, name=name)
        if name == "SPTAB":
            h.header["TDIM9"] = "(5)"
            h.header["TDIM10"] = "(5,5)"
        hdus.append(h)
    fits.HDUList(hdus).writeto(path)
    return path


@pytest.fixture
def catpath(tmp_path):
    return make_catalog(tmp_path / "mwsall.fits")


def run(path, **kw):
    return cat.scan(cat.ScanConfig(catalog_path=str(path), **kw), log=lambda s: None)


# ----------------------------------------------------------------------------- reading
def test_reads_all_extensions_and_rows(catpath):
    h, n = cat.open_catalog(catpath)
    h.close()
    assert n == 40


def test_missing_extension_raises(tmp_path):
    p = tmp_path / "bad.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(
        [fits.Column("TARGETID", "K", array=[1])], name="RVTAB")]).writeto(p)
    with pytest.raises(KeyError, match="SPTAB"):
        cat.open_catalog(p)


@pytest.mark.parametrize("kw", [{"misalign": True}, {"sp_misalign": True}])
def test_row_misalignment_raises(tmp_path, kw):
    p = make_catalog(tmp_path / "mis.fits", **kw)
    with pytest.raises(ValueError, match="row-aligned"):
        run(p)


@pytest.mark.parametrize("chunk", [1, 3, 7, 40, 1000])
def test_chunk_size_invariance(catpath, chunk):
    ref, _, _ = run(catpath, chunk_rows=1000)
    man, _, _ = run(catpath, chunk_rows=chunk)
    assert cat.manifest_digest(man) == cat.manifest_digest(ref)


def test_pilot_max_rows(catpath):
    man, prov, _ = run(catpath, max_rows=10)
    assert prov["rows_scanned"] == 10 and man["MWSALL_ROW"].max() < 10


# ----------------------------------------------------------------------------- S/N
def test_sn_threshold_is_strict_and_superset(catpath):
    man, _, _ = run(catpath, sn_threshold=THR)
    rows = set(man["MWSALL_ROW"].tolist())
    assert 0 not in rows                      # SN_R == 20 exactly, B/Z below: excluded
    assert 1 in rows                          # next float above 20 passes
    i1 = int(np.nonzero(man["MWSALL_ROW"] == 1)[0][0])
    assert man["PASS_SN_R"][i1] and not man["PASS_SN_MIN_BRZ"][i1]
    i2 = int(np.nonzero(man["MWSALL_ROW"] == 2)[0][0])
    assert not man["PASS_SN_R"][i2] and man["PASS_SN_B"][i2] and not man["PASS_SN_MIN_BRZ"][i2]
    i3 = int(np.nonzero(man["MWSALL_ROW"] == 3)[0][0])
    assert man["PASS_SN_Z"][i3] and not man["PASS_SN_R"][i3]
    any_pass = man["PASS_SN_B"] | man["PASS_SN_R"] | man["PASS_SN_Z"]
    assert any_pass.all()                     # every manifest row passes some definition


def test_sn_rows_match_bruteforce(catpath):
    with fits.open(catpath) as h:
        rv = h["RVTAB"].data
        exp = np.nonzero((rv["SN_B"] > THR) | (rv["SN_R"] > THR) | (rv["SN_Z"] > THR))[0]
        snr = np.asarray(rv["SN_R"])
    man, _, _ = run(catpath, sn_threshold=THR)
    np.testing.assert_array_equal(man["MWSALL_ROW"], exp)
    np.testing.assert_array_equal(man["PASS_SN_R"], snr[exp] > THR)


def test_sn_threshold_configurable_and_comparison(catpath):
    a, _, _ = run(catpath, sn_threshold=40.0)
    b, _, _ = run(catpath, sn_threshold=20.0)
    assert len(a["TARGETID"]) < len(b["TARGETID"])
    ge, _, _ = run(catpath, sn_threshold=20.0, sn_comparison=">=")
    assert 0 in set(ge["MWSALL_ROW"].tolist())
    with pytest.raises(ValueError):
        cat.sn_pass([1.0], [1.0], [1.0], 20, "<")


def test_sn_min_brz_requires_all_arms_finite():
    p = cat.sn_pass([30, 30, np.nan], [30, 10, 30], [30, 30, 30], 20)
    assert p["SN_MIN_BRZ"].tolist() == [True, False, False]


# ----------------------------------------------------------------------------- parameter validity
def _row(man, r):
    return int(np.nonzero(man["MWSALL_ROW"] == r)[0][0])


def test_invalid_parameters_flagged_not_removed(catpath):
    man, _, _ = run(catpath)
    i = _row(man, 6)                                       # NaN TEFF
    assert np.isnan(man["RVS_TEFF"][i])                    # preserved as NaN, not imputed
    assert man["RVS_PARAM_FLAGS"][i] & (1 << (cat.FLAG_NONFINITE + 0))
    assert np.isnan(man["RVS_LOG10_TEFF"][i])


def test_bad_errors_flagged(catpath):
    man, _, _ = run(catpath, sn_threshold=0.0)
    i = _row(man, 12)
    assert man["RVS_PARAM_FLAGS"][i] & (1 << (cat.FLAG_BADERR + 0))
    j = _row(man, 13)                                      # negative SP variance
    assert np.isnan(man["SP_TEFF_ERR"][j]) and man["SP_PARAM_FLAGS"][j] & (1 << (cat.FLAG_BADERR + 0))


def test_nonphysical_teff_log_undefined(catpath):
    man, _, _ = run(catpath, sn_threshold=0.0)
    i = _row(man, 11)
    assert man["RVS_TEFF"][i] == 0.0 and np.isnan(man["RVS_LOG10_TEFF"][i])


def test_undefined_log10_teff_not_a_4d_coverage_candidate(catpath):
    """M2-R2: finite raw TEFF <= 0 passes the raw-value flags but has no 4-D coordinate."""
    man, _, _ = run(catpath, sn_threshold=0.0)
    n = len(man["TARGETID"])
    i = _row(man, 11)
    for src in ("RVS", "SP"):
        assert man[f"{src}_TEFF"][i] == 0.0                         # value preserved
        assert (man[f"{src}_PARAM_FLAGS"][i] & cat.VALUE_ERROR_FLAGS_MASK) == 0  # raw inputs finite
        assert not cov.usable_4d(man, src)[i]                       # but not a 4-D candidate
        assert np.isnan(man[f"{src}_LOG10_TEFF_ERR"][i])
    assert len(man["TARGETID"]) == n and 11 in set(man["MWSALL_ROW"])   # row kept
    u = cov.usable_4d(man, "RVS")
    assert np.all(np.isfinite(cov.dims_array(man, "RVS", u)))         # usable => finite coords
    # an otherwise valid row is usable; a negative finite TEFF behaves like 0
    j = _row(man, 20)
    assert u[j]
    m2 = dict(man); m2["RVS_TEFF"] = man["RVS_TEFF"].copy(); m2["RVS_LOG10_TEFF"] = man["RVS_LOG10_TEFF"].copy()
    m2["RVS_TEFF"][j] = -100.0; m2["RVS_LOG10_TEFF"][j] = np.nan
    assert not cov.usable_4d(m2, "RVS")[j]


def test_boundary_values_kept_and_reported_not_flagged(catpath):
    """Grid-edge values are kept unmodified; proximity is a diagnostic (D-05), not a flag."""
    man, prov, _ = run(catpath, sn_threshold=0.0)
    assert prov["extremes"]["RVS_LOGG"] == (-0.5, 6.5)
    for r in (7, 8, 9, 10):
        i = _row(man, r)
        assert (man["RVS_PARAM_FLAGS"][i] & 0xFF) == 0, r      # valid values, not flagged
    assert man["RVS_LOGG"][_row(man, 7)] == -0.5 and man["RVS_FEH"][_row(man, 9)] == 1.0
    e = cat.edge_proximity(man["RVS_LOGG"], (1e-6, 0.1))
    assert e["min"] == -0.5 and e["near_min"]["1e-06"] == 1 and e["near_max"]["1e-06"] == 1


def test_sp_errors_from_covar_diagonal_in_param_order(catpath):
    man, _, _ = run(catpath, sn_threshold=0.0)
    i = _row(man, 20)
    assert np.isclose(man["SP_TEFF_ERR"][i], 25.0) and np.isclose(man["SP_FEH_ERR"][i], 0.05)
    assert np.isclose(man["SP_ALPHAFE_ERR"][i], 0.03) and np.isclose(man["SP_LOGG_ERR"][i], 0.07)


def test_log10_teff_and_error_propagation(catpath):
    man, _, _ = run(catpath)
    ok = np.isfinite(man["RVS_TEFF"]) & (man["RVS_TEFF"] > 0)
    np.testing.assert_allclose(man["RVS_LOG10_TEFF"][ok], np.log10(man["RVS_TEFF"][ok]))
    np.testing.assert_allclose(man["RVS_LOG10_TEFF_ERR"][ok],
                               man["RVS_TEFF_ERR"][ok] / (man["RVS_TEFF"][ok] * np.log(10)))
    assert np.all(man["RVS_TEFF"][ok] > 100)               # linear K preserved


# ----------------------------------------------------------------------------- identifiers / duplicates
def test_identifiers_preserved_against_catalogue(catpath):
    man, _, _ = run(catpath, sn_threshold=0.0)
    r = man["MWSALL_ROW"]
    with fits.open(catpath) as h:
        rv, ga = h["RVTAB"].data, h["GAIA"].data
        np.testing.assert_array_equal(man["TARGETID"], rv["TARGETID"][r])
        np.testing.assert_array_equal(man["HEALPIX"], rv["HEALPIX"][r])
        assert man["SURVEY"].tolist() == [s.strip() for s in rv["SURVEY"][r]]
        assert man["PROGRAM"].tolist() == [s.strip() for s in rv["PROGRAM"][r]]
        np.testing.assert_array_equal(man["REF_ID"], rv["REF_ID"][r])
        np.testing.assert_array_equal(man["GAIA_SOURCE_ID"], np.asarray(ga["SOURCE_ID"])[r])
        np.testing.assert_array_equal(man["RVS_TEFF"], rv["TEFF"][r])


def test_duplicates_preserved_and_counted(catpath):
    man, _, _ = run(catpath, sn_threshold=0.0)
    i4, i5 = _row(man, 4), _row(man, 5)
    assert man["TARGETID"][i4] == man["TARGETID"][i5]
    assert man["TARGETID_NROWS"][i4] == man["TARGETID_NROWS"][i5] == 2
    assert man["PRIMARY"][i4] and not man["PRIMARY"][i5]
    assert man["SURVEY"][i5] == "sv3"                   # both observations kept
    i16 = _row(man, 16)
    assert man["SOURCE_ID_N_PRIMARY"][i16] == 2


def test_gaia_fill_value_not_valid(catpath):
    man, prov, _ = run(catpath, sn_threshold=0.0)
    assert prov["gaia_source_id_tnull"] == 999999
    for r in (14, 15):
        i = _row(man, r)
        assert man["GAIA_SOURCE_ID"][i] == 999999 and not man["GAIA_SOURCE_ID_VALID"][i]
        assert man["SOURCE_ID_N_PRIMARY"][i] == 0       # fill values never counted as a shared source


def test_spectra_paths():
    p = cat.spectra_relpaths(["main", "sv3"], ["bright", "dark"], [10813, 574])
    assert p["coadd"][0] == "spectro/redux/iron/healpix/main/bright/108/10813/coadd-main-bright-10813.fits"
    assert p["rvmod"][0] == ("vac/dr1/mws/iron/v1.0/rv_output/240520/healpix/main/bright/108/10813/"
                             "rvmod_coadd-main-bright-10813.fits")
    assert p["spmod"][1] == ("vac/dr1/mws/iron/v1.0/sp_output/230211/healpix/sv3/dark/5/574/"
                             "spmod_coadd-sv3-dark-574.fits")


def test_tutorial_flags_recorded_not_applied(catpath):
    man, _, _ = run(catpath)
    assert not man["TUTORIAL_EXAMPLE_FLAGS"].all()       # rows failing the example flags are kept
    assert (~man["PRIMARY"]).any() and (man["RVS_WARN"] != 0).any()


# ----------------------------------------------------------------------------- reproducibility / IO
def test_reproducible_and_parquet_roundtrip(catpath, tmp_path):
    a, pa_, _ = run(catpath)
    b, _, _ = run(catpath)
    assert cat.manifest_digest(a) == cat.manifest_digest(b)
    out = cat.write_manifest(a, pa_, tmp_path / "m.parquet")
    r, prov = cat.read_manifest(out)
    assert cat.manifest_digest(r) == cat.manifest_digest(a)
    assert prov["sn_threshold"] == 20.0 and prov["n_manifest_rows"] == len(a["TARGETID"])


def test_sha256_verification(catpath):
    good = cat.sha256_file(catpath)
    _, prov, _ = run(catpath, verify_sha256=good)
    assert prov["catalog_sha256_verified"] == good
    with pytest.raises(ValueError, match="sha256"):
        run(catpath, verify_sha256="0" * 64)


# ----------------------------------------------------------------------------- coverage diagnostics
def test_occupancy_counts():
    x = np.array([[0.1, 0.1, 0.1, 0.1], [0.2, 0.2, 0.2, 0.2], [1.5, 0.1, 0.1, 0.1],
                  [np.nan, 0, 0, 0]])
    o = cov.occupancy(x, [1, 1, 1, 1])
    assert o["n_cells"] == 2 and o["max_per_cell"] == 2 and o["n_excluded_nonfinite"] == 1


def test_coverage_stats_and_cli(catpath, tmp_path):
    import select_catalog as sc
    rc = sc.main(["--catalog", str(catpath), "--out-manifest", str(tmp_path / "m.parquet"),
                  "--out-dir", str(tmp_path / "diag"), "--chunk-rows", "7"])
    assert rc == 0
    import json
    s = json.load(open(tmp_path / "diag" / "02_catalog_summary_full.json"))
    assert s["by_sn_definition"]["SN_R"]["rows"] == int((cat.read_manifest(tmp_path / "m.parquet")[0]["PASS_SN_R"]).sum())
    assert (tmp_path / "diag" / "02_coverage_RVS.png").stat().st_size > 0
    st = s["coverage"]["RVS"]["all_catalogue_rows"]["LOG10_TEFF"]
    assert st["n_nonfinite"] == 2                       # NaN TEFF and TEFF=0
    assert s["rvs_success_equals_rvs_warn_0"] is False  # synthetic: SUCCESS all True, some WARN=8
    assert s["edge_proximity_PASS_SN_R"]["RVS_LOGG"]["n"] > 0
    # M2-R2: rows with finite raw values but undefined log10 Teff are never reported as usable
    man = cat.read_manifest(tmp_path / "m.parquet")[0]
    d = s["by_sn_definition"]["SN_R"]
    assert d["RVS_4D_coordinates_usable"] == int((man["PASS_SN_R"] & cov.usable_4d(man, "RVS")).sum())
    assert d["RVS_4D_coordinates_usable"] + d["RVS_valid_raw_but_log10_teff_undefined"] == d["RVS_params_and_errors_valid"]
    teff0 = int((man["PASS_SN_R"] & (man["RVS_TEFF"] == 0)).sum())
    assert d["RVS_valid_raw_but_log10_teff_undefined"] == teff0
    assert s["illustrative_occupancy"]["RVS"]["k=2"]["n_points"] == d["RVS_4D_coordinates_usable"]


# ----------------------------------------------------------------------------- real catalogue (optional)
@pytest.mark.skipif(not os.environ.get("DESI_MWSALL"), reason="DESI_MWSALL not set")
def test_real_catalogue_pilot():
    man, prov, _ = run(os.environ["DESI_MWSALL"], max_rows=200_000, chunk_rows=50_000)
    assert prov["rows_scanned"] == 200_000
    with fits.open(os.environ["DESI_MWSALL"], memmap=True) as h:
        rv = h["RVTAB"].data[:200_000]
        exp = np.nonzero((rv["SN_B"] > 20) | (rv["SN_R"] > 20) | (rv["SN_Z"] > 20))[0]
        np.testing.assert_array_equal(man["MWSALL_ROW"], exp)
        np.testing.assert_array_equal(man["TARGETID"], rv["TARGETID"][exp])
    assert np.all(man["RVS_TEFF"][np.isfinite(man["RVS_TEFF"])] > 1000)   # linear K
