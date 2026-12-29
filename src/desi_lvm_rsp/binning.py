"""Stage 1 of the MaStar recipe: binning in physical-parameter space (D-39, reports/11_two_stage_proposal.md).

Faithful port of references/mastar_paper/scripts/MaStar_Library.ipynb:
  * find_bins_fix(data, 200, min_width) builds data-adaptive edges (quirk kept: the 200-point
    minimum is tested on the global sorted index, so it constrains only the first bin);
  * outer edges replaced by -1000 / +1000 (open-ended bins);
  * membership (min, max] in every parameter; bins with n > 2 kept (min_N_ST = 2).
Plus a noise-only S/N model for the unweighted mean of the k highest-S/N members.
"""
import numpy as np

# reference minimum widths (log Teff, log g, [Fe/H], [alpha/Fe]); log g 0.3 as in code (paper: 0.03)
MIN_WIDTH = {"LOG10_TEFF": 0.03, "LOGG": 0.3, "FEH": 0.2, "ALPHAFE": 0.15}
MIN_POINTS = 200
MIN_N_ST = 2          # keep bins with n > MIN_N_ST


def find_bins_fix(data, min_points_per_bin, min_bin_width):
    """Verbatim logic of the reference find_bins_fix (returns a list of edges)."""
    sorted_data = np.sort(np.asarray(data, float))
    bins = [sorted_data[0]]
    for i in range(1, len(sorted_data)):
        if sorted_data[i] - bins[-1] >= min_bin_width:
            if i >= min_points_per_bin:
                bins.append(sorted_data[i])
    bins.append(sorted_data[-1])
    return bins


def open_edges(data, min_width, min_points=MIN_POINTS):
    e = np.array(find_bins_fix(data, min_points, min_width), float)
    e[0], e[-1] = -1000.0, 1000.0
    return e


def assign(x, edges):
    """Index j with edges[j] < x <= edges[j+1] (reference (min, max] membership); -1 if outside."""
    j = np.searchsorted(edges, np.asarray(x, float), side="left") - 1
    j[(j < 0) | (j >= edges.size - 1)] = -1
    return j


def bin_stars(params, widths=MIN_WIDTH):
    """params: dict name -> array (same order as widths).  Returns (edges, per-star 4-index array,
    per-star integer bin id (-1 if any parameter is outside/non-finite), bin ids, counts)."""
    names = list(widths)
    edges = {k: open_edges(params[k][np.isfinite(params[k])], widths[k]) for k in names}
    idx = np.stack([assign(params[k], edges[k]) for k in names], 1)
    ok = (idx >= 0).all(1)
    shape = [edges[k].size - 1 for k in names]
    flat = np.full(idx.shape[0], -1, np.int64)
    flat[ok] = np.ravel_multi_index(idx[ok].T, shape)
    ids, counts = np.unique(flat[ok], return_counts=True)
    return edges, idx, flat, ids, counts


def sn_of_mean_topk(sn_desc):
    """S/N of the unweighted mean of the k best members, k = 1..n (sn sorted descending).
    sigma_i ∝ 1/SN_i, independent: SN(k) = k / sqrt(sum_{i<=k} SN_i^-2)."""
    s = np.asarray(sn_desc, float)
    k = np.arange(1, s.size + 1)
    return k / np.sqrt(np.cumsum(s ** -2.0))


def sn_weighted(sn):
    """Inverse-variance weighted mean: SN_w = sqrt(sum SN_i^2) (never below max SN_i)."""
    return float(np.sqrt(np.sum(np.asarray(sn, float) ** 2)))


def k_opt(curve, k_min=1):
    """argmax of SN(k) over k_min <= k <= n, evaluated on the whole allowed curve (SN(k) need
    not be unimodal); ties -> smallest k.  Returns None if n < k_min (review BIN-R1)."""
    if curve.size < k_min:
        return None
    return int(np.argmax(curve[k_min - 1:])) + k_min


def bin_sn_metrics(sn, k_min=MIN_N_ST + 1):
    """Per-bin metrics for one S/N vector (any order): unrestricted optimum (descriptive) and the
    constrained optimum over k >= k_min (the minimum-three policy), computed separately."""
    s = np.sort(np.asarray(sn, float))[::-1]
    curve = sn_of_mean_topk(s)
    k1 = k_opt(curve)
    km = k_opt(curve, k_min)
    return {"n": int(s.size), "sn_max": float(s[0]), "sn_all": float(curve[-1]), "k_opt": k1,
            "sn_kopt": float(curve[k1 - 1]), "k_opt_min3": km,
            "sn_kopt_min3": float(curve[km - 1]) if km else None, "sn_weighted": sn_weighted(s)}


STAGE1_KEYS = ("TEFF", "LOGG", "MET", "ALPHAM", "FNORM")


def stage1_parameters(org, inp):
    """Stage-1 bin parameters, references/mastar_paper/scripts/MaStar_Library.ipynb cell 43:
    N_ST = number of members, X = member mean, e_X = member std (ddof 0; the catalogue there has no
    e_ columns, so no overwrite quirk), then zero e_X replaced by the mean of the non-zero e_X.
    org: dict of per-star arrays (STAGE1_KEYS); inp: stage-1 input index per star (0..n_in-1).
    Inputs are returned in index order."""
    inp = np.asarray(inp)
    ids = np.unique(inp)
    if not np.array_equal(ids, np.arange(ids.size)):
        raise ValueError("input indices must be 0..n_in-1")
    out = {"N_ST": np.bincount(inp).astype(np.int64)}
    for k in STAGE1_KEYS:
        v = np.asarray(org[k], float)
        out[k] = np.array([v[inp == i].mean() for i in ids])
        if k == "FNORM":
            continue
        e = np.array([v[inp == i].std() for i in ids])
        if (e != 0).any():
            e[e == 0.0] = e[e != 0.0].mean()
        out["e_" + k] = e
    return out
