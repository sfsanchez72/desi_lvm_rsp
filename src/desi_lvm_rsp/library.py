"""Milestone 3 pilot: clustering and paired RSP library construction.

Reproduces the MaStar recipe (``references/MaStar_Clustering.ipynb``; user decision 2026-11-14
"reproduce MaStar errors"):
  * clustering: ``SpectralClustering(n_clusters, n_neighbors=3, affinity='nearest_neighbors')``
    on the normalised spectra (cell 34), with a recorded ``random_state`` (the notebook has none);
  * SPECTRA = member mean, ERROR = member std (ddof 0) per pixel (cell 50);
  * PARAMETERS: cell 50's loop verbatim, including its quirks: N_ST = mean of member N_ST,
    e_X = mean of member e_X (the sqrt(std^2 + max(e)^2) value is overwritten by the later
    e_X column), zero errors replaced by the mean of non-zero ones;
  * PDF cubes: map_den of cell 9 and limits/headers of cell 36 (headers copied from the
    reference file, including its PDF_LOGG_MET header quirk).
DESI-specific (approved): pixels where a member is invalid do not contribute (mean/std over valid
members, N_ck stored); the observed library's labels are used unchanged for the model library;
the output grid is trimmed to the contiguous interval where every cluster has >= 1 contributor
(D-12); an approximate native LSF-width summary (weighted mean of native sigma; not the effective
template LSF, review LIB-R1) and contributor counts are written as extra extensions after the 10 reference
HDUs (LVM-DAP reads only HDUs 0 and 1 by position).
"""
from __future__ import annotations

import numpy as np

PDF_SIZE = (100, 100)
PDF_LIMITS = {"MET": (-4, 1), "ALPHAM": (-0.5, 1.25), "TEFF": (3.0, 4.5), "LOGG": (-0.5, 5.5)}   # MaStar
# DESI pilot libraries (user decision 2026-11-14): log g axis extended to 9.0 because hot_sp stars
# reach SP log g 8.4 and hot_rvs stars sit at the RVS 6.5 edge; 100 bins are kept.
DESI_PDF_LIMITS = {**PDF_LIMITS, "LOGG": (-0.5, 9.0)}
# (HDU index in the reference, x column, y column) as computed in notebook cell 36
PDF_CUBES = ((4, "TEFF", "LOGG"), (5, "TEFF", "MET"), (6, "TEFF", "ALPHAM"),
             (7, "MET", "ALPHAM"), (8, "MET", "LOGG"), (9, "LOGG", "ALPHAM"))
ORG_COLUMNS = ("N_ST", "TEFF", "LOGG", "MET", "ALPHAM", "FNORM", "e_TEFF", "e_LOGG", "e_MET", "e_ALPHAM")
E_KEYLIST = ["N_ST", "TEFF", "LOGG", "MET", "ALPHAM", "FNORM", "e_TEFF", "e_LOGG", "e_MET", "e_ALPHAM"]


# ----------------------------------------------------------------------------- clustering
def cluster_spectra(X, n_clusters, seed):
    from sklearn.cluster import SpectralClustering
    spec_cl = SpectralClustering(n_clusters=n_clusters, n_neighbors=3, affinity="nearest_neighbors",
                                 random_state=seed)
    return spec_cl.fit_predict(X)


def knn_graph_components(X, n_neighbors=3):
    """Connected components of the symmetrised k-NN graph SpectralClustering builds."""
    from scipy.sparse.csgraph import connected_components
    from sklearn.neighbors import kneighbors_graph
    g = kneighbors_graph(X, n_neighbors=n_neighbors, include_self=True)
    n, lab = connected_components(0.5 * (g + g.T), directed=False)
    return int(n), lab


# ----------------------------------------------------------------------------- PDFs (cell 9)
def gaussian_2d(x, y, sigma_x, sigma_y, size=PDF_SIZE):
    x_vals = np.linspace(0, 1, size[1])
    y_vals = np.linspace(0, 1, size[0])
    xx, yy = np.meshgrid(x_vals, y_vals, indexing="ij")
    g = np.exp(-((xx - x) ** 2 / (2 * sigma_x ** 2) + (yy - y) ** 2 / (2 * sigma_y ** 2)))
    return g / (2 * np.pi * sigma_x * sigma_y)


def map_den(x, s_x, y, s_y, xLims, yLims, size=PDF_SIZE, zero_width_fallback=False, stats=None, weights=None):
    """Notebook cell 9.  zero_width_fallback (DESI pilot only, user decision 2026-11-14): when a
    member's Gaussian is zero on every grid node (width far below the node spacing), all its
    weight goes to the nearest 2-D node (an approximation; not the exact limit when only one
    coordinate has a tiny width) instead of
    the notebook's 0/0.  Off by default, so the MaStar reproduction is unchanged.
    weights (D-42): optional per-entry weight of each normalised Gaussian (mixture components of a
    star share its weight); None = 1 each, which is the notebook behaviour."""
    out_map = np.zeros((size[1], size[0]))
    # float64 scalars: the notebook ran under NumPy 1, where float32 table values promoted to
    # float64 in these scalar expressions (NumPy 2 would keep float32)
    x, s_x, y, s_y = (np.asarray(a, np.float64) for a in (x, s_x, y, s_y))
    w = np.ones(x.size) if weights is None else np.asarray(weights, np.float64)
    for (x_now, s_x_now, y_now, s_y_now, w_now) in zip(x, s_x, y, s_y, w):
        xc = (x_now - xLims[0]) / (xLims[1] - xLims[0])
        yc = (y_now - yLims[0]) / (yLims[1] - yLims[0])
        s_xc = 2 * s_x_now / (xLims[1] - xLims[0])
        s_yc = 2 * s_y_now / (yLims[1] - yLims[0])
        g_now = gaussian_2d(yc, xc, s_yc, s_xc, size=size)
        if zero_width_fallback and not np.sum(g_now) > 0:
            g_now = np.zeros_like(g_now)
            i = int(np.clip(np.rint(yc * (size[1] - 1)), 0, size[1] - 1))
            j = int(np.clip(np.rint(xc * (size[0] - 1)), 0, size[0] - 1))
            g_now[i, j] = 1.0
            if stats is not None:
                stats.append((float(x_now), float(y_now)))
        g_now = g_now / np.sum(g_now)
        out_map = out_map + w_now * g_now
    return out_map / np.sum(out_map)


def pdf_cubes(org, cluster, limits=PDF_LIMITS, zero_width_fallback=False, stats=None, weights=None):
    """weights: None, one array, or a dict {HDU index: array} (D-42: per-projection weights)."""
    labs = np.unique(cluster)
    out = {}
    for idx, xc, yc in PDF_CUBES:
        cube = np.zeros((labs.size, PDF_SIZE[1], PDF_SIZE[0]))
        for I, cl in enumerate(labs):
            m = cluster == cl
            st = [] if stats is not None else None
            cube[I] = map_den(org[xc][m], org["e_" + xc][m], org[yc][m], org["e_" + yc][m],
                              limits[xc], limits[yc], zero_width_fallback=zero_width_fallback, stats=st,
                              weights=None if weights is None else np.asarray(
                                  weights[idx] if isinstance(weights, dict) else weights)[m])
            if stats is not None and st:
                stats.append({"hdu": idx, "cluster": int(cl), "n_fallback": len(st)})
        out[idx] = cube
    return out


# ----------------------------------------------------------------------------- PARAMETERS (cell 50)
def mastar_parameters(org, cluster):
    """org: dict of member columns in table order (ORG_COLUMNS + 'cluster'), as in tab_few."""
    cols = list(org)
    params_mean = []
    for cl in np.unique(cluster):
        sel = cluster == cl
        params = {"N_ST": int(sel.sum())}
        for c in cols:
            v = np.asarray(org[c])[sel]
            params[c] = np.mean(v)
            if "e_" + c in org:
                params["e_" + c] = np.sqrt(np.std(v) ** 2 + np.max(np.asarray(org["e_" + c])[sel]) ** 2)
        params_mean.append(params)
    tab = {}
    for key in E_KEYLIST:
        vals = np.array([p[key] for p in params_mean])
        if key.find("e_") > -1:
            vals[vals == 0.0] = np.mean(vals[vals != 0.0])
        tab[key] = vals
    return tab


# ----------------------------------------------------------------------------- spectra
def aggregate(spec, valid, cluster):
    """Member mean and std (ddof 0) over valid members per pixel; N_ck contributor counts."""
    labs = np.unique(cluster)
    n_pix = spec.shape[1]
    mean = np.full((labs.size, n_pix), np.nan)
    std = np.full((labs.size, n_pix), np.nan)
    cnt = np.zeros((labs.size, n_pix), np.int32)
    for I, cl in enumerate(labs):
        s = spec[cluster == cl]
        v = valid[cluster == cl]
        cnt[I] = v.sum(0)
        x = np.where(v, s, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = x.sum(0) / cnt[I]
            var = (np.where(v, (s - mu) ** 2, 0.0)).sum(0) / cnt[I]
        ok = cnt[I] > 0
        mean[I, ok] = mu[ok]
        std[I, ok] = np.sqrt(var[ok])
    return mean, std, cnt


def supported_interval(cnt):
    """Longest contiguous pixel run with >= 1 contributor in every cluster; also returns the
    number of zero-contributor pixels lying between the first and last supported pixel."""
    ok = (cnt >= 1).all(0)
    best, start = (0, -1, -1), None
    for i, o in enumerate(np.append(ok, False)):
        if o and start is None:
            start = i
        elif not o and start is not None:
            if i - start > best[0]:
                best = (i - start, start, i - 1)
            start = None
    if best[0] == 0:
        return None, None, int((~ok).sum())
    first, last = np.nonzero(ok)[0][[0, -1]]
    interior_zero = int((~ok[first:last + 1]).sum())
    return best[1], best[2], interior_zero


D46_MAX_GAP_PX = 4


def d46_range_and_gaps(cnt, max_gap=D46_MAX_GAP_PX):
    """D-46: library range = first..last pixel where every template has >= 1 contributor; inside it,
    the zero-contributor runs of each template (to be filled by ``fill_gaps``).  Returns
    (i0, i1, runs) with runs = [(template, start, stop_exclusive), ...] in absolute pixels.
    Raises ValueError when a run is longer than ``max_gap`` (not covered by the approval)."""
    ok = (cnt >= 1).all(0)
    if not ok.any():
        return None, None, []
    i0, i1 = (int(x) for x in np.nonzero(ok)[0][[0, -1]])
    runs = []
    for t in range(cnt.shape[0]):
        z = np.append(cnt[t, i0:i1 + 1] == 0, False)
        s = None
        for i, v in enumerate(z):
            if v and s is None:
                s = i
            elif not v and s is not None:
                if i - s > max_gap:
                    raise ValueError(f"template {t}: {i - s}-px zero-contributor run at pixel {i0 + s} "
                                     f"exceeds the D-46 limit of {max_gap}")
                runs.append((t, i0 + s, i0 + i))
                s = None
    return i0, i1, runs


def fill_gaps(arr, runs):
    """Linear interpolation across each (template, start, stop) run between the adjacent pixels
    (which are supported by construction of ``d46_range_and_gaps``).  Returns a copy."""
    out = np.array(arr, dtype=float, copy=True)
    for t, s, e in runs:
        x0, x1 = s - 1, e
        f = (np.arange(s, e) - x0) / (x1 - x0)
        out[t, s:e] = out[t, x0] + f * (out[t, x1] - out[t, x0])
    return out


# ----------------------------------------------------------------------------- FITS
def build_hdulist(ref_path, wave, spectra, error, params, org, pdfs, lsf, ncontrib, members,
                  primary_extra, lsf_extra, limits=PDF_LIMITS):
    """HDUs 0-9 exactly as the reference layout; then LSF_SIGMA, NCONTRIB, MEMBERS."""
    from astropy.io import fits
    from astropy.table import Table
    hdr = fits.Header()
    step = float(np.round(np.diff(wave).mean(), 9))
    if not np.allclose(np.diff(wave), step, rtol=0, atol=1e-9):
        raise ValueError("wavelength grid is not linear")
    hdr["CRVAL1"] = float(wave[0]); hdr["CDELT1"] = step; hdr["CRPIX1"] = 1
    hdr["CTYPE1"] = "wavelength"; hdr["CUNIT1"] = "AA"
    hdr["WAVENORM"] = 5500.0
    h0 = fits.PrimaryHDU(spectra.astype(np.float32), header=hdr.copy())
    h0.name = "SPECTRA"
    for k, v in primary_extra.items():
        h0.header[k] = v
    tab = Table()
    for key in E_KEYLIST:
        tab[key] = params[key]
    h1 = fits.BinTableHDU(tab, name="PARAMETERS")
    h2 = fits.ImageHDU(error.astype(np.float32), header=hdr.copy(), name="ERROR")
    otab = Table()
    for key in list(ORG_COLUMNS) + ["cluster"]:
        otab[key] = org[key]
    h3 = fits.BinTableHDU(otab, name="ORG_PARAM")
    pdf_hdus = []
    with fits.open(ref_path) as ref:
        for idx, xc, yc in PDF_CUBES:
            h = fits.ImageHDU(pdfs[idx], name=ref[idx].name)
            # WCS by the notebook's rule (CRVAL = lower limit, CDELT = range / 100) from the limits
            # actually used; X/Y labels copied verbatim from the reference (incl. its HDU 9 quirk)
            h.header["CRVAL1"] = limits[xc][0]; h.header["CRPIX1"] = 1
            h.header["CDELT1"] = (limits[xc][1] - limits[xc][0]) / PDF_SIZE[0]
            h.header["CRVAL2"] = limits[yc][0]; h.header["CRPIX2"] = 1
            h.header["CDELT2"] = (limits[yc][1] - limits[yc][0]) / PDF_SIZE[1]
            for key in ("X", "Y"):
                h.header[key] = ref[idx].header[key]
            pdf_hdus.append(h)
    hl = fits.ImageHDU(lsf.astype(np.float32), header=hdr.copy(), name="LSF_SIGMA")
    hl.header["BUNIT"] = "Angstrom"
    for k, v in lsf_extra.items():
        hl.header[k] = v
    hn = fits.ImageHDU(ncontrib.astype(np.int16), header=hdr.copy(), name="NCONTRIB")
    hn.header["COMMENT"] = "number of member spectra with a valid paired pixel (0 never written)"
    hm = fits.BinTableHDU(Table(members), name="MEMBERS")
    return fits.HDUList([h0, h1, h2, h3] + pdf_hdus + [hl, hn, hm])
