"""D-42 (user 2026-11-15): per-star parameter PDFs as mixtures of independent estimates.

Under LVM-DAP a template does not carry one set of properties but a PDF; each member star therefore
contributes several equally weighted Gaussian components (weight 1/n_components per star):
  RVS   the final labels (RVS for cool/hot_rvs; the D-28 hybrid for hot_sp) with their errors;
  SP    cool stars only: the SP set (TEFF, LOGG, FEH, ALPHAFE) when all four values are finite,
        errors finite > 0, Teff > 0 and not the FEH = -10 sentinel; SP_SUCCESS is NOT required
        (user: "Include, equal weight");
  GAIA  cool stars only: the Gaia parallax log g (user: "Gaia log g only"); defined for
        4000 <= RVS Teff <= 8000 K (documented BC_G branch) and parallax_over_error > 10.
        Gaia supplies no independent Teff, [Fe/H] or [alpha/Fe] (review ALIGN-R1/TS-R1), so:
          * projections without log g (TEFF-MET, TEFF-ALPHAM, MET-ALPHAM) use weight W_NOGRAV:
            the star's m non-Gaia components at 1/m each, Gaia 0 (invariant to Gaia availability);
          * projections with log g use weight W: the star's n = m + 1 gravity estimates at 1/n each;
            the Gaia log g is paired with each non-Gaia component's companion coordinates
            (m rows, 1/(n m) each), so the companion-coordinate marginal is exactly the non-Gaia
            mixture and the inherited RVS/SP coordinates are not counted as Gaia measurements.
Coordinates follow the library convention: TEFF = log10(Teff_K), e_TEFF = err/(Teff ln 10) (D-06);
MET = [Fe/H], ALPHAM = [alpha/Fe].
"""
import numpy as np

BC_G = (6.000e-02, 6.731e-05, -6.647e-08, 2.859e-11, -7.197e-15)   # Andrae+2018, 4000-8000 K branch
BC_DOMAIN = (4000.0, 8000.0)
PLX_SNR_MIN = 10.0
MASS_SIGMA_DEX = 0.1          # log g uncertainty from the unknown mass (about +-25 %)
LN10 = np.log(10.0)


def gaia_logg(teff, teff_err, G, plx, plx_err, ag, ag_lower=None, ag_upper=None, mass=1.0, plx_zp=0.0):
    """Gaia parallax log g (a proxy: assumed mass, GSP-Phot A_G, BC_G on DR3 G) and its uncertainty:
    sigma^2 = (5/ln10 * 0.4 * s_plx/plx)^2 + (4/ln10 * s_T/T)^2 + (0.4 s_AG)^2 + (0.4 dBC/dT s_T)^2
              + MASS_SIGMA_DEX^2.  NaN outside the BC domain or for parallax/error <= PLX_SNR_MIN."""
    teff, teff_err, G, plx, plx_err, ag = (np.asarray(a, float) for a in (teff, teff_err, G, plx, plx_err, ag))
    with np.errstate(invalid="ignore", divide="ignore"):
        x = teff - 5772.0
        bc = sum(c * x ** i for i, c in enumerate(BC_G))
        dbc = sum(i * c * x ** (i - 1) for i, c in enumerate(BC_G) if i > 0)
        p = plx + plx_zp
        mbol = G + 5 * np.log10(p) - 10 - ag + bc
        lg = 4.438 + np.log10(mass) + 4 * np.log10(teff / 5772.0) + 0.4 * (mbol - 4.74)
        s_ag = np.zeros_like(ag) if ag_lower is None else 0.5 * (np.asarray(ag_upper, float) - np.asarray(ag_lower, float))
        s_ag = np.where(np.isfinite(s_ag), s_ag, 0.0)
        var = ((2.0 / LN10) * plx_err / p) ** 2 + ((4 / LN10) * teff_err / teff + 0.4 * dbc * teff_err) ** 2 \
            + (0.4 * s_ag) ** 2 + MASS_SIGMA_DEX ** 2
        ok = (teff >= BC_DOMAIN[0]) & (teff <= BC_DOMAIN[1]) & (plx / plx_err > PLX_SNR_MIN) & np.isfinite(lg) & np.isfinite(var)
    return np.where(ok, lg, np.nan), np.where(ok, np.sqrt(var), np.nan)


def _log_teff(t, e):
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = np.isfinite(t) & (t > 0)
        return np.where(ok, np.log10(np.where(ok, t, 1)), np.nan), np.where(ok, e / (np.where(ok, t, 1) * LN10), np.nan)


def components(star):
    """star: dict of per-star arrays (n,) with FINAL_{TEFF,LOGG,FEH,ALPHAFE}(_ERR), SP_{...}(_ERR),
    REGIME, and GAIA_LOGG / GAIA_LOGG_ERR (from gaia_logg; NaN where undefined).
    Returns a component table (dict of arrays, one row per component) with STAR (index into the
    input), COMPONENT ('RVS'/'SP'/'GAIA'), TEFF, LOGG, MET, ALPHAM, e_*, W (weight in projections
    with log g) and W_NOGRAV (weight in projections without log g); both sum to 1 per star."""
    n = len(star["REGIME"])
    reg = np.asarray(star["REGIME"]).astype(str)
    cool = reg == "cool"
    f = {p: np.asarray(star[f"FINAL_{p}"], float) for p in ("TEFF", "LOGG", "FEH", "ALPHAFE")}
    fe = {p: np.asarray(star[f"FINAL_{p}_ERR"], float) for p in ("TEFF", "LOGG", "FEH", "ALPHAFE")}
    s = {p: np.asarray(star[f"SP_{p}"], float) for p in ("TEFF", "LOGG", "FEH", "ALPHAFE")}
    se = {p: np.asarray(star[f"SP_{p}_ERR"], float) for p in ("TEFF", "LOGG", "FEH", "ALPHAFE")}
    with np.errstate(invalid="ignore"):
        sp_ok = cool & np.all([np.isfinite(s[p]) & np.isfinite(se[p]) & (se[p] > 0) for p in s], 0) \
            & (s["TEFF"] > 0) & (s["FEH"] != -10)
    gl, gle = np.asarray(star["GAIA_LOGG"], float), np.asarray(star["GAIA_LOGG_ERR"], float)
    ga_ok = cool & np.isfinite(gl) & np.isfinite(gle) & (gle > 0)
    m_ng = 1 + sp_ok.astype(int)                  # non-Gaia components per star
    n_gr = m_ng + ga_ok.astype(int)               # gravity estimates per star
    lt, elt = _log_teff(f["TEFF"], fe["TEFF"])
    i = np.flatnonzero(sp_ok)
    slt, selt = _log_teff(s["TEFF"][i], se["TEFF"][i])
    ng = [("RVS", np.arange(n), lt, elt, f["LOGG"], fe["LOGG"], f["FEH"], fe["FEH"], f["ALPHAFE"], fe["ALPHAFE"]),
          ("SP", i, slt, selt, s["LOGG"][i], se["LOGG"][i], s["FEH"][i], se["FEH"][i], s["ALPHAFE"][i], se["ALPHAFE"][i])]
    keys = ("TEFF", "e_TEFF", "LOGG", "e_LOGG", "MET", "e_MET", "ALPHAM", "e_ALPHAM")
    out = {k: [] for k in ("STAR", "COMPONENT") + keys + ("W", "W_NOGRAV")}

    def add(name, idx, vals, w, wng):
        out["STAR"].append(idx)
        out["COMPONENT"].append(np.full(idx.size, name))
        for k, v in zip(keys, vals):
            out[k].append(np.asarray(v, float))
        out["W"].append(np.asarray(w, float)); out["W_NOGRAV"].append(np.asarray(wng, float))
    for name, idx, *vals in ng:
        add(name, idx, vals, 1.0 / n_gr[idx], 1.0 / m_ng[idx])
    # Gaia log g paired with each non-Gaia component's companion coordinates
    j = np.flatnonzero(ga_ok)
    for name, idx, *vals in ng:
        pos = {int(x): q for q, x in enumerate(idx)}
        jj = np.array([x for x in j if int(x) in pos], int)
        q = np.array([pos[int(x)] for x in jj], int)
        v = [np.asarray(a)[q] for a in vals]
        v[2], v[3] = gl[jj], gle[jj]               # LOGG, e_LOGG from Gaia
        add("GAIA", jj, v, 1.0 / (n_gr[jj] * m_ng[jj]), np.zeros(jj.size))
    return {k: np.concatenate(v) for k, v in out.items()}


def hierarchical_weights(comp_star, star_bin, bin_template):
    """Weight of each component for a template PDF built as the equal-weight average of its bins'
    PDFs, each bin PDF the equal-weight average of its stars' mixtures (two-stage recipe: bins are
    weighted equally, as the unweighted mean of bin means weights bins, not stars).
    comp_star: star index per component; star_bin: bin id per star; bin_template: dict bin -> template.
    Returns (template id per component, weight per component) to be used with the component W."""
    b = np.asarray(star_bin)[comp_star]
    tmpl = np.array([bin_template[int(x)] for x in b])
    stars_per_bin = {}
    for x in np.asarray(star_bin):
        stars_per_bin[int(x)] = stars_per_bin.get(int(x), 0) + 1
    bins_per_t = {}
    for bb, tt in bin_template.items():
        bins_per_t[tt] = bins_per_t.get(tt, 0) + 1
    w = np.array([1.0 / (stars_per_bin[int(x)] * bins_per_t[t]) for x, t in zip(b, tmpl)])
    return tmpl, w


def projection_weights(comp, extra=1.0):
    """{PDF HDU index: weight per component} for library.pdf_cubes: W where the projection has a
    log g axis, W_NOGRAV otherwise; times `extra` (e.g. the hierarchical bin weights)."""
    from .library import PDF_CUBES
    return {idx: (comp["W"] if "LOGG" in (xc, yc) else comp["W_NOGRAV"]) * extra for idx, xc, yc in PDF_CUBES}
