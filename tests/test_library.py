"""Library construction reproduces the MaStar reference; DESI-specific masking and trimming."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for d in ("src", "tests"):
    sys.path.insert(0, str(ROOT / d))
from desi_lvm_rsp import library as lib          # noqa: E402
import mastar_notebook_oracle as oracle           # noqa: E402

REF = ROOT / "references" / "mstar-stlib-cl-12.fits.gz"
MASTAR = os.environ.get("MASTAR_INPUT")


def test_map_den_equals_notebook_oracle():
    rng = np.random.default_rng(2)
    x, y = rng.uniform(3.5, 4.0, 7), rng.uniform(0, 5, 7)
    sx, sy = rng.uniform(0.005, 0.02, 7), rng.uniform(0.05, 0.2, 7)
    a = lib.map_den(x, sx, y, sy, (3.0, 4.5), (-0.5, 5.5))
    b = oracle.map_den(x, sx, y, sy, xLims=(3.0, 4.5), yLims=(-0.5, 5.5))
    assert np.array_equal(a, b)


@pytest.mark.skipif(not MASTAR, reason="MASTAR_INPUT not set")
def test_rebuild_reference_library_from_its_inputs_and_labels():
    from astropy.io import fits
    with fits.open(MASTAR) as hi, fits.open(REF) as hr:
        spec = hi[0].data.astype(np.float32)
        inp = hi[1].data
        org_ref = hr[3].data
        cluster = np.asarray(org_ref["cluster"])
        for c in lib.ORG_COLUMNS:
            assert np.array_equal(np.asarray(inp[c]), np.asarray(org_ref[c]))
        org = {c: np.asarray(inp[c]) for c in lib.ORG_COLUMNS}
        org["cluster"] = cluster
        # spectra: the notebook uses np.mean / np.std over all members (no masks)
        mean, std, cnt = lib.aggregate(spec.astype(float), np.ones(spec.shape, bool), cluster)
        # float64 mask-aware mean vs the notebook's float32 np.mean: rounding only (<= 2e-6 rel.)
        assert np.allclose(mean, hr[0].data, rtol=2e-6, atol=0)
        assert np.allclose(std, hr[2].data, rtol=2e-6, atol=1e-7)
        par = lib.mastar_parameters(org, cluster)
        for k in lib.E_KEYLIST:
            assert np.array_equal(par[k], hr[1].data[k]), k          # bit-exact
        pdfs = lib.pdf_cubes(org, cluster)
        for idx, _, _ in lib.PDF_CUBES:
            assert np.allclose(pdfs[idx], hr[idx].data, rtol=0, atol=1e-15), idx


def test_aggregate_masks_and_counts():
    spec = np.array([[1., 2., 3.], [3., 4., 5.], [10., 10., 10.]])
    valid = np.array([[True, False, True], [True, True, True], [True, True, False]])
    cl = np.array([0, 0, 1])
    m, s, n = lib.aggregate(spec, valid, cl)
    assert n.tolist() == [[2, 1, 2], [1, 1, 0]]
    assert np.allclose(m[0], [2, 4, 4]) and np.allclose(s[0], [1, 0, 1])
    assert np.isnan(m[1, 2]) and np.isnan(s[1, 2])


def test_supported_interval_trims_ends_and_reports_interior_gaps():
    cnt = np.array([[1, 1, 1, 1, 0], [2, 1, 1, 1, 0]])
    assert lib.supported_interval(cnt) == (0, 3, 0)
    cnt2 = np.array([[1, 1, 0, 1, 1, 1, 0]])
    assert lib.supported_interval(cnt2) == (3, 5, 1)


def test_d46_range_gaps_and_fill():
    cnt = np.array([[0, 1, 1, 0, 0, 1, 2, 1, 0],
                    [1, 1, 2, 1, 1, 1, 0, 1, 1]])
    i0, i1, runs = lib.d46_range_and_gaps(cnt)
    assert (i0, i1) == (1, 7)
    assert runs == [(0, 3, 5), (1, 6, 7)]
    arr = np.array([[9., 1., 2., np.nan, np.nan, 5., 6., 7., 9.],
                    [0., 1., 2., 3., 4., 5., np.nan, 9., 0.]])
    f = lib.fill_gaps(arr, runs)
    assert np.allclose(f[0, 1:8], [1, 2, 3, 4, 5, 6, 7])
    assert np.allclose(f[1, 1:8], [1, 2, 3, 4, 5, 7, 9])
    assert np.isnan(arr[0, 3])                       # input untouched
    # no gaps: same interval as supported_interval
    c2 = np.array([[1, 1, 1, 1, 0], [2, 1, 1, 1, 0]])
    assert lib.d46_range_and_gaps(c2)[:2] == lib.supported_interval(c2)[:2]
    # runs longer than the approved limit stop the build
    c3 = np.array([[1] + [0] * 5 + [1]])
    with pytest.raises(ValueError):
        lib.d46_range_and_gaps(c3)


def test_mastar_parameters_quirks():
    org = {"N_ST": np.array([1, 1, 1]), "TEFF": np.float32([3.7, 3.8, 3.9]),
           "e_TEFF": np.float32([0.01, 0.03, 0.0]), "cluster": np.array([0, 0, 1])}
    for c in ("LOGG", "MET", "ALPHAM", "FNORM", "e_LOGG", "e_MET", "e_ALPHAM"):
        org[c] = np.float32([1.0, 2.0, 3.0])
    p = lib.mastar_parameters(org, org["cluster"])
    assert np.allclose(p["N_ST"], [1, 1])                       # mean of member N_ST, not count
    assert np.isclose(p["e_TEFF"][0], 0.02)                     # mean of member errors
    assert np.isclose(p["e_TEFF"][1], 0.02)                     # zero replaced by mean of non-zero


def test_zero_width_fallback_only_when_gaussian_underflows():
    # error far below the node spacing, star between nodes -> notebook gives NaN
    x, y = [3.7], [6.449]
    sx, sy = [0.01], [0.00036]
    lim = lib.DESI_PDF_LIMITS
    with np.errstate(invalid="ignore"):
        bad = lib.map_den(x, sx, y, sy, lim["TEFF"], lim["LOGG"])
    assert not np.isfinite(bad).all()
    st = []
    m = lib.map_den(x, sx, y, sy, lim["TEFF"], lim["LOGG"], zero_width_fallback=True, stats=st)
    assert np.isfinite(m).all() and np.isclose(m.sum(), 1) and m.max() == 1.0 and len(st) == 1
    i, j = np.unravel_index(np.argmax(m), m.shape)
    assert i == round((6.449 + 0.5) / 9.5 * 99) and j == round((3.7 - 3.0) / 1.5 * 99)
    # ordinary stars are unaffected by the flag
    a = lib.map_den([3.7], [0.01], [4.4], [0.1], lim["TEFF"], lim["LOGG"])
    b = lib.map_den([3.7], [0.01], [4.4], [0.1], lim["TEFF"], lim["LOGG"], zero_width_fallback=True)
    assert np.array_equal(a, b)


def test_build_hdulist_writes_grid_step_and_rejects_nonlinear_grid():
    from desi_lvm_rsp import preprocess as pp
    wave, _ = pp.output_grid()
    assert (wave[0], wave[1] - wave[0]) == (3600.0, 0.5)              # D-37
    w = wave[:20]
    k = 2
    org = {c: np.ones(k, np.float32) for c in lib.ORG_COLUMNS}
    org["cluster"] = np.arange(k)
    params = {c: np.ones(k) for c in lib.E_KEYLIST}
    pdfs = {idx: np.zeros((k, 100, 100)) for idx, _, _ in lib.PDF_CUBES}
    z = np.ones((k, w.size))
    args = (REF, w, z, z, params, org, pdfs, z, z.astype(int), {"cluster": np.arange(k)}, {}, {})
    hl = lib.build_hdulist(*args)
    assert (hl[0].header["CRVAL1"], hl[0].header["CDELT1"]) == (3600.0, 0.5)
    assert hl["ERROR"].header["CDELT1"] == 0.5 and hl["LSF_SIGMA"].header["CDELT1"] == 0.5
    bad = w.copy(); bad[5] += 0.1
    with pytest.raises(ValueError):
        lib.build_hdulist(REF, bad, *args[2:])


def test_lsf_summary_is_weighted_mean_not_mixture_rms():
    """review LIB-R1: the stored LSF summary is the arithmetic mean of member sigma (2 for 1 and 3),
    not the width of the kernel mixture (sqrt(5)); the extension header says so."""
    sig = np.array([[1.0, 1.0], [3.0, 3.0]])
    mean, _, _ = lib.aggregate(sig, np.ones_like(sig, bool), np.array([0, 0]))
    assert np.allclose(mean, 2.0)
    assert not np.allclose(mean, np.sqrt(5.0))
