"""Residual of one emission line against the paired model (review EM-R1)."""
import numpy as np


def line_residual(w, f, m, valid, lam, half=100.0, min_pix=50):
    """Observed minus locally scaled paired model for ONE line.

    scale = median(f/m) over valid pixels with |w - lam| < half and m > 0 (NaN if <= min_pix pixels).
    Returns (gas, cont, scale); gas is NaN outside the window and where invalid, cont outside the window."""
    near = np.abs(w - lam) < half
    use = valid & near & (m > 0)
    scale = float(np.median(f[use] / m[use])) if use.sum() > min_pix else np.nan
    gas, cont = np.full(w.size, np.nan), np.full(w.size, np.nan)
    if np.isfinite(scale):
        cont[near] = scale * m[near]
        ok = near & valid
        gas[ok] = f[ok] - cont[ok]
    return gas, cont, scale
