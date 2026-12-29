"""Tests for the Milestone-1 read-only inventory (scripts/inspect_inputs.py).

Data-dependent tests use only files inside the repository (references/), except
optional ones that need external paths given by environment variables:
  MASTAR_INPUT   path to mstar-stlib-n1235-SN5.fits.gz (MaStar clustering input)
  DESI_MWSALL    path to mwsall-pix-iron.fits
They are skipped (not passed) when those variables are unset.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import inspect_inputs as ii  # noqa: E402
from mastar_notebook_oracle import LIMITS, map_den  # noqa: E402

REF = ROOT / "references" / "mstar-stlib-cl-12.fits.gz"
NB_CL = ROOT / "references" / "MaStar_Clustering.ipynb"
NB_DR1 = ROOT / "references" / "DR1_tutorial.ipynb"
NB_DAP = ROOT / "references" / "MaStar_DAP_fitting_results.ipynb"


# ----------------------------------------------------------------- synthetic RSP writer (tests only)
def _write_rsp(path, n=3, nwave=20, wavenorm=True, teff_log=True, nan=False):
    rng = np.random.default_rng(42)
    spec = (1 + 0.1 * rng.standard_normal((n, nwave))).astype(np.float32)
    if nan:
        spec[0, 3] = np.nan
    h0 = fits.PrimaryHDU(spec)
    h0.header.update(CRVAL1=3650.0, CDELT1=1.0, CRPIX1=1, CTYPE1="wavelength")
    if wavenorm:
        h0.header["WAVENORM"] = 3660.0
    teff = np.log10([4000.0, 5000.0, 6000.0])[:n] if teff_log else np.array([4000.0, 5000.0, 6000.0])[:n]
    cols = [fits.Column(name="TEFF", format="E", array=teff),
            fits.Column(name="LOGG", format="E", array=np.full(n, 4.0)),
            fits.Column(name="MET", format="E", array=np.zeros(n)),
            fits.Column(name="ALPHAM", format="E", array=np.zeros(n)),
            fits.Column(name="FNORM", format="E", array=np.full(n, 1e-14))]
    fits.HDUList([h0, fits.BinTableHDU.from_columns(cols, name="PARAMETERS")]).writeto(path)
    return path


# ----------------------------------------------------------------- reference structure
def test_reference_hdu_layout():
    desc = ii.describe_fits(REF)
    assert [d["name"] for d in desc] == ii.REFERENCE_HDU_ORDER
    assert desc[0]["shape"] == [12, 6351] and desc[0]["bitpix"] == -32
    assert desc[2]["shape"] == [12, 6351] and desc[2]["bitpix"] == -32
    for d in desc[4:]:
        assert d["shape"] == [12, 100, 100] and d["bitpix"] == -64
    assert desc[1]["nrows"] == 12 and desc[3]["nrows"] == 1235
    assert [c[0] for c in desc[1]["columns"]] == ii.PARAM_COLUMNS
    assert desc[1]["columns"][0] == ("N_ST", "D")
    assert desc[3]["columns"][0] == ("N_ST", "K") and desc[3]["columns"][-1] == ("cluster", "J")
    w = desc[0]["wcs"]
    assert (w["CRVAL1"], w["CDELT1"], w["CRPIX1"], w["WAVENORM"]) == (3650.0, 1.0, 1, 5500.0)


def test_reference_satisfies_lvmdap_contract():
    assert ii.check_lvmdap_contract(REF) == []


@pytest.mark.parametrize("kw,expect", [({"wavenorm": False}, "WAVENORM"),
                                        ({"nan": True}, "non-finite")])
def test_lvmdap_contract_detects_violations(tmp_path, kw, expect):
    p = _write_rsp(tmp_path / "bad.fits", **kw)
    probs = ii.check_lvmdap_contract(p)
    assert any(expect in s for s in probs), probs


def test_synthetic_good_file_passes(tmp_path):
    p = _write_rsp(tmp_path / "ok.fits")
    assert ii.check_lvmdap_contract(p) == [] and ii.lvmdap_contract_warnings(p) == []


@pytest.mark.parametrize("col", ["TEFF", "LOGG", "MET", "ALPHAM"])
def test_contract_reports_nonfinite_atmospheric_parameters(tmp_path, col):
    """review R3: NaN parameters must be reported (not imputed or filtered)."""
    p = _write_rsp(tmp_path / "nanpar.fits")
    with fits.open(p, mode="update") as h:
        h[1].data[col][1] = np.nan
    probs = ii.check_lvmdap_contract(p)
    assert any(s.startswith(col + " has 1 non-finite") for s in probs), probs
    with fits.open(p) as h:                      # file content unchanged apart from our edit
        assert np.isnan(h[1].data[col][1])


def test_linear_teff_is_a_warning_not_a_contract_violation(tmp_path):
    """review R4: the [3,5] log10 interval is a heuristic, not a reader requirement."""
    lin = _write_rsp(tmp_path / "lin.fits", teff_log=False)
    assert ii.check_lvmdap_contract(lin) == []
    assert any("linear K" in w for w in ii.lvmdap_contract_warnings(lin))
    p = _write_rsp(tmp_path / "low.fits")
    with fits.open(p, mode="update") as h:
        h[1].data["TEFF"][0] = 2.99              # finite log10 value below the heuristic
    assert ii.check_lvmdap_contract(p) == []
    assert ii.lvmdap_contract_warnings(p)
    assert ii.lvmdap_contract_warnings(REF) == []


# ----------------------------------------------------------------- reference semantics (actual behaviour)
def test_parameters_are_plain_member_means_including_NST_and_errors():
    r = ii.check_reference_semantics(REF)
    assert r["hdu_order_matches_reference"]
    assert r["labels_contiguous_0_to_n_minus_1"]
    assert all(r["parameters_equal_member_mean"].values())
    # Documented notebook bug: N_ST is overwritten by the mean of input N_ST.
    assert not r["N_ST_equals_member_count"]
    assert r["members_per_cluster"] == [494, 97, 186, 153, 8, 68, 9, 32, 30, 63, 90, 5]
    assert r["error_shape_equals_spectra"] and not r["error_has_zero"]
    assert r["wavelength_first_last"] == [3650.0, 10000.0]


def test_pdf_cubes_normalised_and_mislabelled_hdu_documented():
    pdf = ii.check_reference_semantics(REF)["pdf"]
    for name, d in pdf.items():
        assert d["max_abs_sum_minus_1"] < 1e-9 and not d["negative_values"], name
    bad = [n for n, d in pdf.items() if not d["header_matches_content"]]
    assert bad == ["PDF_LOGG_MET"]
    assert (pdf["PDF_LOGG_MET"]["header_X"], pdf["PDF_LOGG_MET"]["header_Y"]) == ("MET", "LOGG")


@pytest.mark.parametrize("name", list(ii._pdf_pairs()))
def test_pdf_cubes_reproduce_from_org_param_with_notebook_map_den(name):
    """Pins axis order: data[cluster, y, x]; PDF_LOGG_MET is LOGG(x) x ALPHAM(y)."""
    px, py = ii._pdf_pairs()[name]
    with fits.open(REF) as h:
        org, cube = h["ORG_PARAM"].data, h[name].data
        lab = org["cluster"]
        for k in range(cube.shape[0]):
            m = lab == k
            r = map_den(org[px][m], org["e_" + px][m], org[py][m], org["e_" + py][m],
                        xLims=LIMITS[px], yLims=LIMITS[py])
            assert np.max(np.abs(r - cube[k])) / cube[k].max() < 1e-4


def test_pdf_logg_met_is_not_met_logg():
    with fits.open(REF) as h:
        org, cube = h["ORG_PARAM"].data, h["PDF_LOGG_MET"].data
        m = org["cluster"] == 0
        r = map_den(org["MET"][m], org["e_MET"][m], org["LOGG"][m], org["e_LOGG"][m],
                    xLims=LIMITS["MET"], yLims=LIMITS["LOGG"])
        assert np.max(np.abs(r - cube[0])) / cube[0].max() > 0.1


# ----------------------------------------------------------------- notebooks
def test_notebook_inventory_locates_clustering_cells():
    inv = ii.notebook_inventory(NB_CL)
    assert inv["n_cells"] == 64
    m = inv["matches"]
    assert [c[0] for c in m["spectral_clustering"]] == [34]
    assert [c[0] for c in m["map_den_definition"]] == [9]
    assert [c[0] for c in m["cluster_aggregation"]] == [50]
    assert 58 in [c[0] for c in m["fits_writeto"]]


def test_clustering_cell_parameters_and_input_verbatim():
    import json
    nb = json.load(NB_CL.open())
    src34 = "".join(nb["cells"][34]["source"])
    assert "n_neighbors=3" in src34 and "affinity='nearest_neighbors'" in src34
    assert "fit_predict(hdu_few[0].data)" in src34
    assert "random_state" not in src34          # labels not seeded in the reference run
    active = [ln for ln in src34.splitlines() if ln.startswith("n_clusters=")]
    assert active == ["n_clusters=108"]          # saved source != 12-cluster reference file
    src17 = "".join(nb["cells"][17]["source"])
    assert 'MaStar_file_few="mstar-stlib-n1235-SN5.fits.gz"' in src17
    # The pairwise distance cells are markdown (inactive), not used by the clustering.
    assert nb["cells"][29]["cell_type"] == "markdown"


def test_other_notebooks_inventory():
    dr1 = ii.notebook_inventory(NB_DR1)["matches"]
    assert [c[0] for c in dr1["desi_selection_example"]][0] == 7
    assert dr1["rvmod_access"]
    dap = ii.notebook_inventory(NB_DAP)["matches"]
    assert dap["dap_results_read"]


# ----------------------------------------------------------------- LVM-DAP actual reader
def test_actual_lvmdap_reader_loads_reference():
    ing = pytest.importorskip("lvmdap.modelling.ingredients")
    m = ing.StellarModels(str(REF))
    assert (m.n_models, m.n_wave) == (12, 6351)
    assert m.wavelength[0] == 3650.0 and m.wavelength[-1] == 10000.0
    assert m.wavenorm == 5500.0
    np.testing.assert_allclose(m.mass_to_light, 1 / m.params["FNORM"])


# ----------------------------------------------------------------- optional external data
@pytest.mark.skipif(not os.environ.get("MASTAR_INPUT"), reason="MASTAR_INPUT not set")
def test_reference_spectra_and_error_reproduce_from_mastar_input():
    r = ii.check_mastar_input(REF, os.environ["MASTAR_INPUT"])
    assert r["input_shape"] == [1235, 6351]
    assert all(r["org_param_columns_equal_input_table"].values())
    assert r["spectra_max_abs_diff"] == 0.0 and r["error_max_abs_diff"] == 0.0


@pytest.mark.skipif(not os.environ.get("DESI_MWSALL"), reason="DESI_MWSALL not set")
def test_mwsall_schema_header_only():
    sch = {e["name"]: e for e in ii.catalog_schema(os.environ["DESI_MWSALL"])}
    assert list(sch) == ["RVTAB", "SPTAB", "FIBERMAP", "SCORES", "GAIA"]
    assert len({e["nrows"] for e in sch.values()}) == 1
    rv = {c[0]: c for c in sch["RVTAB"]["columns"]}
    for c in ("TARGETID", "SURVEY", "PROGRAM", "HEALPIX", "PRIMARY", "RVS_WARN",
              "RR_SPECTYPE", "SN_R", "TEFF", "LOGG", "FEH", "ALPHAFE"):
        assert c in rv
    assert rv["TEFF"][2] == "K"                  # linear Kelvin, not log10
    sp = {c[0] for c in sch["SPTAB"]["columns"]}
    assert {"TEFF", "LOGG", "FEH", "ALPHAFE", "COVAR", "BESTGRID"} <= sp
    assert "TEFF_ERR" not in sp                  # SP errors only via COVAR
