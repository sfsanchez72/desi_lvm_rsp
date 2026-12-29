"""Milestone 2: descriptive 1-D/2-D/4-D coverage diagnostics of the candidate manifest.

Descriptive only.  Nothing here selects, weights or removes stars.  Grid cells used for
occupancy statistics are *illustrative* (widths = k x median catalogue uncertainty) to inform
the open coverage-strategy decision; they are not an adopted scale.
"""
from __future__ import annotations

import numpy as np

from .catalog import PARAMS, VALUE_ERROR_FLAGS_MASK

# Coverage dimensions as configured (config/project.yaml: coverage.dimensions).
DIMS = ("LOG10_TEFF", "LOGG", "FEH", "ALPHAFE")
LABELS = {"LOG10_TEFF": r"log$_{10}$ T$_{\rm eff}$ [K]", "LOGG": "log g",
          "FEH": "[Fe/H]", "ALPHAFE": r"[$\alpha$/Fe]"}


def dims_array(man, source, mask=None):
    """(n, 4) array of the coverage dimensions for ``source`` in {'RVS','SP'}."""
    cols = [man[f"{source}_{d}"] for d in DIMS]
    x = np.column_stack([np.asarray(c, float) for c in cols])
    return x if mask is None else x[np.asarray(mask, bool)]


def errs_array(man, source, mask=None):
    cols = [man[f"{source}_{d}_ERR"] for d in DIMS]
    x = np.column_stack([np.asarray(c, float) for c in cols])
    return x if mask is None else x[np.asarray(mask, bool)]


def usable_4d(man, source, mask=None):
    """True where the row has a usable 4-D coverage coordinate for ``source`` (M2-R2).

    Requires (i) finite raw TEFF/LOGG/FEH/ALPHAFE and finite, positive errors
    (``{source}_PARAM_FLAGS`` bits 0-7 clear) **and** (ii) a defined derived log10 Teff with a
    finite, positive error (which needs TEFF > 0).  A finite TEFF <= 0 passes (i) but not (ii).
    Purely a diagnostic mask: rows and original values are never removed or modified, and no
    temperature-range cut is implied.
    """
    f = np.asarray(man[f"{source}_PARAM_FLAGS"])
    lt = np.asarray(man[f"{source}_LOG10_TEFF"], float)
    le = np.asarray(man[f"{source}_LOG10_TEFF_ERR"], float)
    with np.errstate(invalid="ignore"):
        ok = ((f & VALUE_ERROR_FLAGS_MASK) == 0) & np.isfinite(lt) & np.isfinite(le) & (le > 0)
    return ok if mask is None else ok[np.asarray(mask, bool)]


def percentiles(v, qs):
    """Percentiles of the finite values of ``v``; None if there are none (empty samples)."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(q) for q in np.percentile(v, qs)] if v.size else None


def remove_stale(paths):
    """Delete existing generated figure files so stale diagnostics are never presented as
    current (used when a run produces no plots).  Returns the removed paths."""
    import os
    out = [p for p in paths if os.path.exists(p)]
    for p in out:
        os.remove(p)
    return out


def coverage_stats(x):
    """Per-dimension count of finite values, min, max, and 0.5/50/99.5 percentiles."""
    out = {}
    for j, d in enumerate(DIMS):
        v = x[:, j][np.isfinite(x[:, j])]
        out[d] = {"n_finite": int(v.size), "n_nonfinite": int(x.shape[0] - v.size)}
        if v.size:
            out[d].update(min=float(v.min()), max=float(v.max()),
                          p0_5_p50_p99_5=[float(q) for q in np.percentile(v, [0.5, 50, 99.5])])
    return out


def occupancy(x, widths):
    """Occupancy of a regular 4-D grid with cell ``widths`` (origin 0; rows with any
    non-finite coordinate are excluded and counted)."""
    w = np.asarray(widths, float)
    ok = np.all(np.isfinite(x), axis=1)
    if not ok.any():
        return {"n_points": 0, "n_excluded_nonfinite": int((~ok).sum()), "n_cells": 0}
    cells = np.floor(x[ok] / w).astype(np.int64)
    _, cnt = np.unique(cells, axis=0, return_counts=True)
    cnt = np.sort(cnt)[::-1]
    top = max(1, int(np.ceil(0.1 * cnt.size)))
    return {"n_points": int(ok.sum()), "n_excluded_nonfinite": int((~ok).sum()),
            "n_cells": int(cnt.size), "max_per_cell": int(cnt[0]),
            "median_per_cell": float(np.median(cnt)), "n_cells_with_1": int((cnt == 1).sum()),
            "frac_points_in_top10pct_cells": float(cnt[:top].sum() / cnt.sum()),
            "widths": [float(v) for v in w]}


def median_errors(e):
    """Median of the positive finite errors per dimension (NaN if there are none)."""
    out = []
    for j in range(e.shape[1]):
        v = e[:, j][np.isfinite(e[:, j]) & (e[:, j] > 0)]
        out.append(float(np.median(v)) if v.size else float("nan"))
    return out


def _edges(x_all, nb=60):
    edges = []
    for j in range(x_all.shape[1]):
        v = x_all[:, j][np.isfinite(x_all[:, j])]
        lo, hi = (v.min(), v.max()) if v.size else (0.0, 1.0)
        if hi <= lo:
            hi = lo + 1.0
        edges.append(np.linspace(lo, hi, nb + 1))
    return edges


def plot_coverage(stages, path, title):
    """1-D histograms (diagonal) and 2-D log-count maps of every stage.

    ``stages``: list of (label, (n,4) array); the first stage defines the bin edges
    (catalogue-wide range, no limits imposed).  2-D maps show the first and last stage.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    edges = _edges(stages[0][1])
    nd = len(DIMS)
    fig, ax = plt.subplots(nd, nd, figsize=(13, 13))
    first, last = stages[0], stages[-1]
    for i in range(nd):
        for j in range(nd):
            a = ax[i, j]
            if i == j:
                for lab, x in stages:
                    v = x[:, i][np.isfinite(x[:, i])]
                    a.hist(v, bins=edges[i], histtype="step", log=True, label=f"{lab} ({v.size:,})")
                if i == 0:
                    a.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.02))
            else:
                lab, x = (last if i > j else first)
                ok = np.isfinite(x[:, j]) & np.isfinite(x[:, i])
                H, _, _ = np.histogram2d(x[ok, j], x[ok, i], bins=[edges[j], edges[i]])
                if H.max() > 0:
                    a.pcolormesh(edges[j], edges[i], H.T, norm=LogNorm(vmin=1, vmax=H.max()),
                                 cmap="viridis", rasterized=True)
                a.text(0.02, 0.95, "lower: " + last[0] if i > j else "upper: " + first[0],
                       transform=a.transAxes, fontsize=6, va="top", color="k",
                       bbox=dict(fc="w", alpha=0.6, lw=0))
            if i == nd - 1:
                a.set_xlabel(LABELS[DIMS[j]])
            if j == 0 and i != 0:
                a.set_ylabel(LABELS[DIMS[i]])
    fig.suptitle(title, y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


__all__ = ["DIMS", "PARAMS", "dims_array", "errs_array", "coverage_stats", "occupancy",
           "median_errors", "plot_coverage"]
