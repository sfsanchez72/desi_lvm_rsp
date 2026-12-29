"""Milestone 3 proposal: deterministic coverage selection (D-25 proposal) and pilot design.

PROPOSAL ONLY -- nothing here is an adopted production policy.  Operates on the approved final
candidate sample (``quality_selection``) and its FINAL_* parameters; never changes that sample.

Method (``docs/PILOT_PROPOSAL.md``):

* coordinates  : FINAL log10 Teff, log g, [Fe/H], [alpha/Fe]; each divided by a fixed scale =
                 its 0.5-99.5 percentile range over the whole final sample (dimensionless, each
                 dimension's bulk spans ~1 unit);
* cool stars   : greedy farthest-point (max-min) selection in the scaled 4-D space;
* hot stars    : (hot_rvs, hot_sp separately) farthest-point selection in scaled 2-D
                 (log10 Teff, log g) only -- their [Fe/H]/[alpha/Fe] are doubtful (D-28..D-30
                 caveats) and are NOT used to claim coverage;
* comparison   : "common" stars = the densest cells of a regular grid in the scaled 4-D cool
                 space, one star per cell (highest SN_MIN_BRZ, then lowest MWSALL_ROW);
* determinism  : farthest-point seed = the star farthest from the coordinate-wise median; every
                 argmax/argmin resolves ties to the lowest row (rows are in catalogue order);
                 no random numbers (a fixed-seed random draw is used only as a *baseline*
                 for the coverage comparison).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

DIMS = ("LOG10_TEFF", "LOGG", "FEH", "ALPHAFE")
HOT_DIMS = (0, 1)                                     # log10 Teff, log g


@dataclass(frozen=True)
class PilotConfig:
    n_cool: int = 70
    n_hot_rvs: int = 10
    n_hot_sp: int = 10
    n_common: int = 10
    scale_percentiles: tuple = (0.5, 99.5)
    common_cell: float = 0.10          # cell size in scaled units for the "common" grid
    baseline_seed: int = 42            # only for the random-baseline comparison

    @property
    def total(self):
        return self.n_cool + self.n_hot_rvs + self.n_hot_sp + self.n_common


def coords(man, mask=None):
    x = np.column_stack([np.asarray(man[f"FINAL_{d}"], float) for d in DIMS])
    return x if mask is None else x[np.asarray(mask, bool)]


def scales(x, pct=(0.5, 99.5)):
    """Per-dimension scale = percentile range of the finite values."""
    out = []
    for j in range(x.shape[1]):
        v = x[:, j][np.isfinite(x[:, j])]
        lo, hi = np.percentile(v, pct)
        if not hi > lo:
            raise ValueError(f"degenerate scale in dimension {j}")
        out.append(float(hi - lo))
    return np.array(out)


def _d2(z, p):
    return np.einsum("ij,ij->i", z - p, z - p)


def farthest_point(z, k, curve_to=0):
    """Greedy max-min selection of ``k`` rows of ``z`` (n, d), all coordinates finite.

    Seed = row farthest from the coordinate-wise median.  Returns (indices in selection order,
    radius at selection of each pick [distance to the nearest earlier pick; seed: inf],
    covering-radius curve: max over rows of the distance to the nearest of the first m picks,
    for m = 1..max(k, curve_to)).  Ties -> lowest index (np.argmax returns the first); a row is
    selected at most once, so repeated coordinates give distinct rows with radius 0 and the
    covering radius stays 0 once every distinct location is covered."""
    z = np.asarray(z, float)
    n = z.shape[0]
    if not np.all(np.isfinite(z)):
        raise ValueError("non-finite coordinates")
    m = min(max(k, curve_to), n)
    if k > n:
        raise ValueError(f"k={k} > n={n}")
    seed = int(np.argmax(_d2(z, np.median(z, axis=0))))
    sel, rad, curve = [seed], [np.inf], []
    d = _d2(z, z[seed])
    taken = np.zeros(n, bool)
    taken[seed] = True
    for _ in range(1, m):
        curve.append(float(np.sqrt(d.max())))
        # already-selected rows are never re-picked; among the remaining rows the largest
        # nearest-pick distance wins, zero-distance ties (repeated coordinates) -> lowest row
        j = int(np.argmax(np.where(taken, -1.0, d)))
        taken[j] = True
        sel.append(j)
        rad.append(float(np.sqrt(d[j])))
        d = np.minimum(d, _d2(z, z[j]))
    curve.append(float(np.sqrt(d.max())))
    return np.array(sel[:k]), np.array(rad[:k]), np.array(curve)


def nearest_distance(z, picks):
    """Distance of every row of z to its nearest row of picks (chunked)."""
    z, picks = np.asarray(z, float), np.asarray(picks, float)
    out = np.full(z.shape[0], np.inf)
    for a in range(0, picks.shape[0], 64):
        p = picks[a:a + 64]
        d = ((z[:, None, :] - p[None, :, :]) ** 2).sum(-1).min(axis=1)
        out = np.minimum(out, d)
    return np.sqrt(out)


def dense_cell_picks(z, n, cell, sn, rows, exclude=()):
    """One star in each of the ``n`` most populated grid cells (cell size ``cell``) of z:
    highest ``sn``, then lowest ``rows``.  Cells containing an excluded index are skipped."""
    cells = np.floor(z / cell).astype(np.int64)
    _, inv, cnt = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    excl_cells = set(inv[list(exclude)].tolist()) if len(exclude) else set()
    order = np.lexsort((np.arange(cnt.size), -cnt))       # most populated first, then cell id
    picks = []
    for c in order:
        if len(picks) == n:
            break
        if c in excl_cells:
            continue
        members = np.nonzero(inv == c)[0]
        best = members[np.lexsort((rows[members], -sn[members]))[0]]
        picks.append(int(best))
    return np.array(picks, int), cnt


def coverage_stats(dist, radii=(0.05, 0.1, 0.2, 0.3)):
    return {"percentiles_50_90_99_100": [float(q) for q in np.percentile(dist, [50, 90, 99, 100])],
            **{f"frac_within_{r:g}": float((dist <= r).mean()) for r in radii}}


def select_pilot(man, cfg: PilotConfig):
    """Return dict with pilot indices (into man rows), roles, order, radii and diagnostics."""
    reg = np.asarray(man["REGIME"]).astype(str)
    x = coords(man)
    s = scales(x, cfg.scale_percentiles)
    z = x / s
    rows = np.asarray(man["MWSALL_ROW"], np.int64)
    sn = np.fmin(np.fmin(np.asarray(man["SN_B"], float), np.asarray(man["SN_R"], float)),
                 np.asarray(man["SN_Z"], float))
    out = {"scales": s, "z": z, "parts": {}}
    idx, role, order, radius = [], [], [], []
    cool = np.nonzero(reg == "cool")[0]
    sel, rad, curve = farthest_point(z[cool], cfg.n_cool, curve_to=3000)
    out["parts"]["cool_fps"] = {"curve": curve}
    idx += cool[sel].tolist(); role += ["cool_fps"] * len(sel)
    order += list(range(1, len(sel) + 1)); radius += rad.tolist()
    for r, n in (("hot_rvs", cfg.n_hot_rvs), ("hot_sp", cfg.n_hot_sp)):
        pool = np.nonzero(reg == r)[0]
        sel, rad, curve = farthest_point(z[pool][:, HOT_DIMS], min(n, pool.size), curve_to=pool.size)
        out["parts"][f"{r}_fps"] = {"curve": curve}
        idx += pool[sel].tolist(); role += [f"{r}_fps"] * len(sel)
        order += list(range(1, len(sel) + 1)); radius += rad.tolist()
    chosen_cool = [i for i, ro in zip(idx, role) if ro == "cool_fps"]
    pos = {g: k for k, g in enumerate(cool)}
    picks, cnt = dense_cell_picks(z[cool], cfg.n_common, cfg.common_cell, sn[cool], rows[cool],
                                  exclude=[pos[i] for i in chosen_cool])
    out["parts"]["common_dense"] = {"cell_counts_top": np.sort(cnt)[::-1][:cfg.n_common].tolist()}
    idx += cool[picks].tolist(); role += ["common_dense"] * len(picks)
    order += list(range(1, len(picks) + 1)); radius += [np.nan] * len(picks)
    idx = np.array(idx, int)
    if np.unique(idx).size != idx.size:
        raise RuntimeError("duplicate pilot star")
    out.update(idx=idx, role=np.array(role), order=np.array(order), radius=np.array(radius),
               sn_min=sn, config=asdict(cfg))
    return out


def rest_frame_support(edges_obs, valid_obs, v_kms, out_edges, convention):
    """DIAGNOSTIC (PILOT-R1; not an adopted processing policy).  Which output bins are fully
    supported by valid input bins after shifting an observed-frame grid to the rest frame.

    edges_obs : (n+1,) increasing observed-frame bin edges [Angstrom]
    valid_obs : (n,) bool, input-bin validity (e.g. MASK == 0 and IVAR > 0)
    v_kms     : line-of-sight velocity [km/s]
    out_edges : (m+1,) increasing output bin edges [Angstrom]
    convention: "first_order" (lambda / (1 + v/c)) or "relativistic"
                (lambda * sqrt((1 - beta) / (1 + beta))) -- no default: the Doppler
                convention is an open choice and must be named explicitly.
    Returns (m,) bool: True only where the output bin lies inside the shifted grid and every
    input bin it overlaps is valid.  Unsupported bins are reported, never filled."""
    c = 299792.458
    e, out = np.asarray(edges_obs, float), np.asarray(out_edges, float)
    valid = np.asarray(valid_obs, bool)
    if e.ndim != 1 or valid.shape != (e.size - 1,) or np.any(np.diff(e) <= 0) or np.any(np.diff(out) <= 0):
        raise ValueError("edges must be increasing and valid_obs must have one entry per bin")
    beta = float(v_kms) / c
    if convention == "first_order":
        f = 1.0 / (1.0 + beta)
    elif convention == "relativistic":
        f = np.sqrt((1.0 - beta) / (1.0 + beta))
    else:
        raise ValueError(f"unknown convention {convention!r}")
    es = e * f
    lo, hi = out[:-1], out[1:]
    inside = (lo >= es[0]) & (hi <= es[-1])
    bad = np.concatenate([[0], np.cumsum(~valid)])                  # invalid bins before edge i
    i0 = np.clip(np.searchsorted(es, lo, side="right") - 1, 0, valid.size)
    i1 = np.clip(np.searchsorted(es, hi, side="left"), 0, valid.size)
    return inside & (bad[i1] - bad[i0] == 0)
