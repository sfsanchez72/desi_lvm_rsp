"""D-44 (user 2026-11-15, option 1): deredden each star before averaging.

Extinction law: Fitzpatrick (1999, PASP 111, 63), R_V = 3.1, the law Gaia DR3 GSP-Phot assumes when
it fits A0 (monochromatic extinction at 541.4 nm; AZERO_GSPPHOT).  Optical/IR part: the published
cubic spline through anchor points in x = 1/lambda [1/micron] (with the two UV anchor points from
the FM90 parametrisation, as in the reference implementation).  A(lambda) = A0 * k(lambda) / k(541.4 nm).
"""
import numpy as np
from scipy.interpolate import CubicSpline

LAMBDA_A0 = 5414.0      # Angstrom; GSP-Phot A0 reference wavelength (541.4 nm)


def _f99_spline(rv=3.1):
    c2 = -0.824 + 4.717 / rv
    c1 = 2.030 - 3.007 * c2
    x0, gamma, c3 = 4.596, 0.99, 3.23

    def uv(x):                                    # A(lambda)/E(B-V) in the UV (no far-UV term needed)
        return c1 + c2 * x + c3 * x ** 2 / ((x ** 2 - x0 ** 2) ** 2 + (x * gamma) ** 2) + rv
    xk = np.array([0.0, 1e4 / 26500.0, 1e4 / 12200.0, 1e4 / 6000.0, 1e4 / 5470.0, 1e4 / 4670.0,
                   1e4 / 4110.0, 1e4 / 2700.0, 1e4 / 2600.0])
    yk = np.array([0.0, 0.26469 * rv / 3.1, 0.82925 * rv / 3.1,
                   -0.422809 + 1.00270 * rv + 2.13572e-4 * rv ** 2,
                   -5.13540e-2 + 1.00216 * rv - 7.35778e-5 * rv ** 2,
                   0.700127 + 1.00184 * rv - 3.32598e-5 * rv ** 2,
                   1.19456 + 1.01707 * rv - 5.46959e-3 * rv ** 2 + 7.97809e-4 * rv ** 3 - 4.45636e-5 * rv ** 4,
                   uv(1e4 / 2700.0), uv(1e4 / 2600.0)])
    return CubicSpline(xk, yk, bc_type="natural")


_SPL = {}


def a_lambda_over_a0(wave_A, rv=3.1):
    """A(lambda)/A0 for the Fitzpatrick (1999) law, valid here for 2 700 A < lambda < 26 500 A."""
    if rv not in _SPL:
        _SPL[rv] = _f99_spline(rv)
    s = _SPL[rv]
    w = np.asarray(wave_A, float)
    if np.any((w <= 2700.0) | (w >= 26500.0)):
        raise ValueError("wavelength outside the optical/IR range of this implementation")
    return s(1e4 / w) / s(1e4 / LAMBDA_A0)


def deredden_factor(wave_A, a0, rv=3.1):
    """Multiplicative factor 10**(0.4 A(lambda)) that removes extinction A0 (mag at 541.4 nm)."""
    return 10.0 ** (0.4 * float(a0) * a_lambda_over_a0(wave_A, rv))


# ----------------------------------------------------------------------------- D-45 empirical A0(sky, distance)
def neighbour_a0(ra, dec, dist, ref_ra, ref_dec, ref_dist, ref_a0, radii_deg=(1.0, 2.0, 4.0),
                 dlog=0.1, min_n=20, tree=None):
    """Empirical A0 for stars without GSP-Phot A0 (D-45, user 2026-11-15: "an empirical relation
    between distance and dust [...] better than nothing"): median A0 of reference stars within the
    smallest radius in radii_deg (sky) that holds >= min_n of them with |log10 d - log10 d_ref| <= dlog.
    Returns (a0, robust scatter 1.4826 MAD, n used, radius used); NaN where no radius reaches min_n.
    Distances in any common unit; coordinates in degrees."""
    from sklearn.neighbors import BallTree
    ra, dec, dist = (np.atleast_1d(np.asarray(x, float)) for x in (ra, dec, dist))
    if tree is None:
        tree = BallTree(np.radians(np.c_[ref_dec, ref_ra]), metric="haversine")
    lref = np.log10(np.asarray(ref_dist, float))
    ref_a0 = np.asarray(ref_a0, float)
    out = np.full((ra.size, 4), np.nan)
    q = np.radians(np.c_[dec, ra])
    for r in radii_deg:
        todo = np.flatnonzero(np.isnan(out[:, 0]) & np.isfinite(dist) & (dist > 0))
        if not todo.size:
            break
        ind = tree.query_radius(q[todo], np.radians(r))
        ld = np.log10(dist[todo])
        for k, j in zip(todo, range(todo.size)):
            nb = ind[j][np.abs(lref[ind[j]] - ld[j]) <= dlog]
            if nb.size >= min_n:
                v = ref_a0[nb]
                m = np.median(v)
                out[k] = (m, 1.4826 * np.median(np.abs(v - m)), nb.size, r)
    return out[:, 0], out[:, 1], out[:, 2], out[:, 3]


# ----------------------------------------------------------------------------- D-45 policy (provisional)
D45_TEFF_MAX = 4500.0       # cool stars below this adopted Teff: GSP-Phot A0 not used (reports/18 §1)
D45_POE_MIN = 5.0           # distance = 1000/parallax only for parallax/error > 5 (estimator settings)
D45_REF_TEFF = (5000.0, 7000.0)


def d45_reference(regime, teff, a0, parallax, parallax_error, ra, dec):
    """Reference stars of the empirical estimator: cool regime, 5000 <= Teff < 7000 K, finite
    GSP-Phot A0 and parallax/error > 5.  Returns (ra, dec, distance_pc, a0) of the references."""
    regime, teff, a0, plx, ple, ra, dec = (np.asarray(x) for x in (regime, teff, a0, parallax, parallax_error, ra, dec))
    d = d45_distance(plx, ple)
    m = (regime.astype(str) == "cool") & (teff >= D45_REF_TEFF[0]) & (teff < D45_REF_TEFF[1]) \
        & np.isfinite(a0.astype(float)) & np.isfinite(d)
    return ra[m].astype(float), dec[m].astype(float), d[m], a0[m].astype(float)


def d45_distance(parallax, parallax_error):
    plx, ple = np.asarray(parallax, float), np.asarray(parallax_error, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = np.isfinite(plx) & np.isfinite(ple) & (ple > 0) & (plx / ple > D45_POE_MIN)
        return np.where(ok, 1000.0 / plx, np.nan)


def d45_a0(regime, teff, a0_gspphot, parallax, parallax_error, ra, dec, ref, tree=None):
    """D-45 (provisionally approved by the user A0 per star.

    - cool stars with adopted Teff < 4500 K, and hot stars without GSP-Phot A0: neighbour estimate
      (neighbour_a0, default settings) where supported; otherwise A0 = NaN (not dereddened, flagged).
      The suspect cool-star GSP-Phot A0 is never a fallback; no extrapolation in distance.
    - every other star: GSP-Phot A0 as in D-44 (NaN, not dereddened, where it is missing).
    Returns dict of arrays: A0, SOURCE (GSPPHOT/EMPIRICAL/NONE), STATUS (CORRECTED, NO_DISTANCE,
    NO_NEIGHBOURS, NO_GSPPHOT), NNB, RADIUS (deg), SCATTER (robust neighbour scatter: internal
    consistency of the GSP-Phot reference values, not an independent extinction accuracy)."""
    regime = np.asarray(regime).astype(str)
    teff, ag = np.asarray(teff, float), np.asarray(a0_gspphot, float)
    n = teff.size
    emp = ((regime == "cool") & (teff < D45_TEFF_MAX)) | ((regime != "cool") & ~np.isfinite(ag))
    d = d45_distance(parallax, parallax_error)
    out = {"A0": np.where(emp, np.nan, ag), "SOURCE": np.where(emp, "NONE", np.where(np.isfinite(ag), "GSPPHOT", "NONE")),
           "STATUS": np.where(emp, "NO_DISTANCE", np.where(np.isfinite(ag), "CORRECTED", "NO_GSPPHOT")),
           "NNB": np.zeros(n, np.int32), "RADIUS": np.full(n, np.nan), "SCATTER": np.full(n, np.nan)}
    out["SOURCE"] = out["SOURCE"].astype("U9"); out["STATUS"] = out["STATUS"].astype("U13")
    q = np.flatnonzero(emp & np.isfinite(d))
    if q.size:
        ra, dec = np.asarray(ra, float), np.asarray(dec, float)
        p, s, nn, r = neighbour_a0(ra[q], dec[q], d[q], *ref, tree=tree)
        ok = np.isfinite(p)
        out["A0"][q[ok]] = p[ok]
        out["SOURCE"][q[ok]] = "EMPIRICAL"
        out["STATUS"][q] = np.where(ok, "CORRECTED", "NO_NEIGHBOURS")
        out["NNB"][q[ok]] = nn[ok].astype(np.int32)
        out["RADIUS"][q[ok]] = r[ok]
        out["SCATTER"][q[ok]] = s[ok]
    return out
