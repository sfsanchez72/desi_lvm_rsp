"""Coefficient-weighted PDF parameters and uncertainties (review TS-R2 follow-up / ALIGN acceptance item):
under LVM-DAP a fitted spectrum is sum_k c_k T_k, so its parameter PDF is the coefficient-weighted
mixture P = sum_k c_k PDF_k / sum_k c_k of the template PDF cubes (HDUs 4-9).

Grid convention: the cubes were evaluated (library.gaussian_2d) at nodes lim0 + t (lim1 - lim0),
t = linspace(0, 1, 100); axis 0 runs along the cube's y column, axis 1 along its x column.  (The
header WCS, CDELT = range/100, places the nodes up to one node spacing differently; this module uses
the evaluation nodes.)
"""
import numpy as np

from .library import PDF_CUBES

# parameter -> (cube HDU, axis of that parameter in the summed 2-D map: 'x' or 'y')
MARGINAL_FROM = {"TEFF": (4, "x"), "LOGG": (4, "y"), "MET": (7, "x"), "ALPHAM": (7, "y")}


def nodes(lim, n=100):
    return lim[0] + np.linspace(0.0, 1.0, n) * (lim[1] - lim[0])


def mixture(cubes, coeffs):
    """cubes: {hdu: (n_templates, ny, nx)}; coeffs (n_templates,) >= 0 -> {hdu: (ny, nx)} normalised."""
    c = np.clip(np.asarray(coeffs, float), 0, None)
    if not c.sum() > 0:
        raise ValueError("no positive coefficient")
    w = c / c.sum()
    return {h: np.tensordot(w, cube, axes=1) / np.tensordot(w, cube, axes=1).sum() for h, cube in cubes.items()}


def marginal_stats(mix, limits):
    """Mean, std and 16/50/84 percentiles of each parameter's marginal from the mixture maps."""
    out = {}
    for p, (h, ax) in MARGINAL_FROM.items():
        m = mix[h].sum(axis=0) if ax == "x" else mix[h].sum(axis=1)
        x = nodes(limits[p], m.size)
        m = m / m.sum()
        mu = float((m * x).sum())
        cdf = np.cumsum(m)
        q = [float(np.interp(v, cdf, x)) for v in (0.16, 0.5, 0.84)]
        out[p] = {"mean": mu, "std": float(np.sqrt((m * (x - mu) ** 2).sum())), "p16": q[0], "p50": q[1], "p84": q[2]}
    return out


def coefficient_mc(cubes, coeffs, coeff_err, limits, n=200, seed=42):
    """Spread of the mixture means when the coefficients are drawn N(c, err), clipped at 0."""
    rng = np.random.default_rng(seed)
    c, e = np.asarray(coeffs, float), np.nan_to_num(np.asarray(coeff_err, float))
    draws = {p: [] for p in MARGINAL_FROM}
    for _ in range(n):
        cc = np.clip(c + rng.normal(size=c.size) * e, 0, None)
        if not cc.sum() > 0:
            continue
        st = marginal_stats(mixture(cubes, cc), limits)
        for p in draws:
            draws[p].append(st[p]["mean"])
    return {p: float(np.std(v, ddof=1)) for p, v in draws.items()}
