"""Emission-line diagnostic for the D-41 capped manifest (read-only; no product is changed, no cut applied).

User 2026-11-18: use the LVM-DAP routines to decouple continuum and emission lines, then measure the
possible emission lines, mainly at the two lines of the MaStar reference tests (3970 A and H-alpha).

Per star (the same preprocessing as the library build, without dereddening: rest-frame air 0.5-A grid,
normalised at 5450-5550 A, pp.process_star):
  * Reference pixel tests (reports/11_two_stage_proposal.md, MaStar notebook), on 1-A averages:
      T1 emission if f(3970) > mean(f(3960), f(3980));  T2 emission if f(6563) > 1.1 mean(f(6540), f(6583)).
  * Decoupling A (LVM-DAP): lvmdap.dap_tools.decompose_spectrum with the defaults used by
    lvmdap.dap_core.fit_individual_rss_spectrum (n_narrow 3, n_medium 5, n_broad 21, n_iter 5);
    gas = eline_only, continuum = trend_cw.
  * Decoupling B (cross-check): gas = observed - paired DESI model (RVMOD / scaled SPMOD), the
    DAP sequence "observed minus stellar model" with the star's own synthetic fit.
  * Measurement: lvmdap.flux_elines_tools.flux_elines_RSS_EW_tab (moments, MC errors, sideband
    baseline), rest frame (velocity 0, fixed), sigma = the star's native LSF sigma at the line.
    EW < 0 means emission (LVM-DAP convention).

Run with the lvmdap environment; LVM-DAP is imported read-only from the user's installation.
"""
import os
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LVMDAP_SITE = os.environ.get("LVMDAP_SITE", "lvmdap_site")     # user's LVM-DAP install (reports 0.1.0)
sys.path.insert(0, LVMDAP_SITE)
sys.path.insert(0, str(ROOT / "src"))

import numpy as np                                                    # noqa: E402
from astropy.io import fits                                           # noqa: E402
from astropy.table import Table                                       # noqa: E402

from desi_lvm_rsp import preprocess as pp                             # noqa: E402
from desi_lvm_rsp.emission import line_residual                      # noqa: E402

STORAGE = Path(os.environ.get("DESI_RSP_STORAGE", "."))
MANIFEST = ROOT / "data/interim/desi_dr1_bins_d41_top10_SN_B.parquet"
SPECTRA = STORAGE / "data/interim/bins_d41_top10_spectra"
EXT_MANIFEST = ROOT / "data/interim/desi_dr1_ext1000_proposed.parquet"
EXT_SPECTRA = ROOT / "data/interim/ext1000_spectra"
LINES = (("Ha", 6562.80), ("Hb", 4861.33), ("He", 3970.07), ("CaK", 3933.66))   # air, Angstrom
DECOMP = dict(n_narrow=3, n_medium=5, n_broad=21, n_iter=5)
N_MC = 50
_G = {}


def avg1(w, f, v, lam):
    """1-A average centred on lam (0.5-A pixels weighted 0.5, 1, 0.5); NaN if any pixel invalid."""
    i = int(round((lam - w[0]) / (w[1] - w[0])))
    idx = np.array([i - 1, i, i + 1]); wt = np.array([0.5, 1.0, 0.5])
    if idx.min() < 0 or idx.max() >= w.size or not v[idx].all():
        return np.nan
    return float(np.sum(wt * f[idx]) / wt.sum())


def reference_tests(w, f, v):
    a = [avg1(w, f, v, x) for x in (3960, 3970, 3980, 6540, 6563, 6583)]
    t1 = np.nan if not np.isfinite(a[:3]).all() else float(a[1] > 0.5 * (a[0] + a[2]))
    t2 = np.nan if not np.isfinite(a[3:]).all() else float(a[4] > 1.1 * 0.5 * (a[3] + a[5]))
    r1 = a[1] / (0.5 * (a[0] + a[2])) if np.isfinite(a[:3]).all() else np.nan
    r2 = a[4] / (0.5 * (a[3] + a[5])) if np.isfinite(a[3:]).all() else np.nan
    return t1, t2, r1, r2


def measure(wave, gas, err, cont, bad, sig_line, lines=LINES):
    from lvmdap.flux_elines_tools import flux_elines_RSS_EW_tab
    hdr = fits.Header({"CRVAL1": float(wave[0]), "CDELT1": float(wave[1] - wave[0])})
    out = {}
    for (name, lam), s in zip(lines, sig_line):
        tab = Table({"wl": [lam], "id": [name], "blended": [False]})
        res, _ = flux_elines_RSS_EW_tab(gas[None], hdr, N_MC, tab, 0.0, s, eflux__wyx=err[None],
                                        flux_ssp__wyx=cont[None], bad_pixel_mask=bad[None],
                                        random_state=_G["seed"], fixed_velocity=True)
        F, _, disp, EW, eF, _, _, eEW = res[:, 0]
        out.update({f"{name}_F": F, f"{name}_eF": eF, f"{name}_EW": EW, f"{name}_eEW": eEW, f"{name}_disp": disp})
    return out


def _one(i):
    from lvmdap.dap_tools import decompose_spectrum
    g = _G
    sid, tid = int(g["STAR_ID"][i]), int(g["TARGETID"][i])
    p = Path(g["spectra"]) / f"star_{sid:06d}.npz"
    if not p.exists() and g["IN_PILOT"][i]:
        p = EXT_SPECTRA / f"ext_{g['ext_by_tid'][tid]:04d}.npz"
    s = dict(np.load(p))
    if int(s["TARGETID"]) != tid:
        raise RuntimeError(f"TARGETID mismatch in {p}")
    r = pp.process_star(s, g["SRC"][i], g["VEL"][i], a0=None)
    w, f, e, m, v = r["wave"], r["flux"], r["err"], r["model"], r["valid"]
    row = {"STAR_ID": sid, "TARGETID": tid}
    row["T1_emis"], row["T2_emis"], row["T1_ratio"], row["T2_ratio"] = reference_tests(w, f, v)
    sig = []
    for _, lam in LINES:
        k = int(round((lam - w[0]) / 0.5))
        sv = r["sigma"][k] if 0 <= k < w.size else np.nan
        sig.append(float(sv) if np.isfinite(sv) and sv > 0 else 0.7)
    bad = ~v
    fn = np.where(v, f, np.nan)
    # A: LVM-DAP decomposition (as fit_individual_rss_spectrum) on the valid pixels
    d = decompose_spectrum(w, fn, **DECOMP)
    gasA = np.where(v, d["eline_only"], np.nan)
    for k, x in measure(w, gasA, np.where(v, e, np.nan), d["trend_cw"], bad, sig).items():
        row["A_" + k] = x
    # B: observed minus the paired DESI model.  Both are normalised separately at 5450-5550 A, so the model is
    # rescaled to the observed flux within 100 A of the line; each line is measured on its own residual (EM-R1)
    eB = np.where(v, e, np.nan)
    for line, s_line in zip(LINES, sig):
        gas, cont, row[f"B_scale_{line[0]}"] = line_residual(w, f, m, v, line[1])
        for k, x in measure(w, gas, eB, cont, bad | ~np.isfinite(gas), [s_line], [line]).items():
            row["B_" + k] = x
    for (name, _), sv in zip(LINES, sig):
        row[f"sigLSF_{name}"] = sv
    return row


def complete(p):
    """True if the star file exists with the coadd arms and both fitted models."""
    if not p.exists():
        return False
    with np.load(p) as z:
        n = set(z.files)
    return {f"coadd_{x}_WAVELENGTH" for x in "BRZ"} | {"rvmod_B_MODEL", "spmod_B_MODEL_fit"} <= n


def main(argv=None):
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/20_emission_lines"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--spectra", default=str(SPECTRA))
    ap.add_argument("--skip-missing", action="store_true")
    a = ap.parse_args(argv)
    man = pq.read_table(a.manifest).to_pandas()
    if a.skip_missing:
        ok = [bool(q) or complete(Path(a.spectra) / f"star_{int(s):06d}.npz") for s, q in zip(man["STAR_ID"], man["IN_PILOT"])]
        print("missing or incomplete spectra:", man["STAR_ID"][~np.array(ok)].tolist())
        man = man[ok].reset_index(drop=True)
    ext = pq.read_table(EXT_MANIFEST).to_pandas()
    reg = man["REGIME"].astype(str).to_numpy()
    src = np.where(reg == "hot_sp", "SPMOD", "RVMOD")
    vel = np.where(src == "SPMOD", man["SP_RV_ADOP"].to_numpy(float), man["RVS_VRAD"].to_numpy(float))
    _G.update({"STAR_ID": man["STAR_ID"].to_numpy(), "TARGETID": man["TARGETID"].to_numpy(),
               "IN_PILOT": man["IN_PILOT"].to_numpy(bool), "SRC": src, "VEL": vel, "seed": 42, "spectra": a.spectra,
               "ext_by_tid": {int(t): int(e) for t, e in zip(ext["TARGETID"], ext["EXT_ID"])}})
    n = len(man) if not a.limit else a.limit
    t0 = time.time()
    with Pool(a.workers, initializer=_G.update, initargs=(dict(_G),)) as pool:
        rows = pool.map(_one, range(n), chunksize=20)
    import pandas as pd
    df = pd.DataFrame(rows)
    for c in ("REGIME", "FINAL_TEFF", "FINAL_LOGG", "FINAL_FEH", "SN_B", "SN_R"):
        df[c] = man[c].to_numpy()[:n]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / ("20_emission_lines.parquet" if not a.limit else "20_emission_lines_test.parquet"))
    meta = {"n": n, "seconds": round(time.time() - t0, 1), "lines_air_A": dict(LINES), "decompose": DECOMP,
            "n_MC": N_MC, "lvmdap_site": LVMDAP_SITE}
    import lvmdap
    import hashlib
    h = hashlib.sha256()
    for q in sorted(Path(lvmdap.__file__).parent.rglob("*.py")):
        h.update(q.read_bytes())
    meta["lvmdap_py_sha256"] = h.hexdigest()
    meta["lvmdap"] = [getattr(lvmdap, "__version__", "?"), lvmdap.__file__]
    (out / ("20_run_meta.json" if not a.limit else "20_run_meta_test.json")).write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
