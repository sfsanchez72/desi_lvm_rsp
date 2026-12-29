"""Test oracle: verbatim transcription of MaStar_Clustering.ipynb cell 9 (gaussian_2d, map_den).

Used ONLY by tests to document the behaviour that produced the reference PDF cubes.
This is not pipeline code and must not be imported by src/.  Quirks kept on purpose:
* the Gaussian width is 2x the parameter error (s_xc = 2*s_x/range);
* grid nodes are linspace(0, 1, 100), i.e. step range/99, while the FITS header
  written in cell 36 declares CDELT = range/100 with CRVAL = lower limit at CRPIX=1;
* each star's Gaussian is normalised over the (possibly truncated) grid, then the
  sum is normalised to 1 (all members weighted equally, N_ST ignored).
"""
import numpy as np


def gaussian_2d(x, y, sigma_x, sigma_y, size=(100, 100)):
    x_vals = np.linspace(0, 1, size[1])
    y_vals = np.linspace(0, 1, size[0])
    xx, yy = np.meshgrid(x_vals, y_vals, indexing='ij')
    gaussian = np.exp(-((xx - x) ** 2 / (2 * sigma_x ** 2) + (yy - y) ** 2 / (2 * sigma_y ** 2)))
    return gaussian / (2 * np.pi * sigma_x * sigma_y)


def map_den(x, s_x, y, s_y, xLims=None, yLims=None, size=(100, 100)):
    out_map = np.zeros((size[1], size[0]))
    if xLims is None:
        xLims = [np.nanmin(x), np.nanmax(x)]
    if yLims is None:
        yLims = [np.nanmin(y), np.nanmax(y)]
    for (x_now, s_x_now, y_now, s_y_now) in zip(x, s_x, y, s_y):
        xc = (x_now - xLims[0]) / (xLims[1] - xLims[0])
        yc = (y_now - yLims[0]) / (yLims[1] - yLims[0])
        s_xc = 2 * s_x_now / (xLims[1] - xLims[0])
        s_yc = 2 * s_y_now / (yLims[1] - yLims[0])
        g_now = gaussian_2d(yc, xc, s_yc, s_xc, size=size)
        g_now = g_now / np.sum(g_now)
        out_map = out_map + g_now
    out_map = out_map / np.sum(out_map)
    return out_map


# Limits hard-coded in notebook cell 36.
LIMITS = {"MET": (-4, 1), "ALPHAM": (-0.5, 1.25), "TEFF": (3.0, 4.5), "LOGG": (-0.5, 5.5)}
