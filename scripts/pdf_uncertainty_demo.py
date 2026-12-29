#!/usr/bin/env python3
"""Demonstrate the PDF-based parameter/uncertainty calculation from actual LVM-DAP coefficients
(review TS-R2/acceptance item).  Input: the user's LVM-DAP run junk-00010553_few_desi_05 (pilot observed
library desi-pilot-obs-cl-10, identified by COEFFS TEFF/LOGG); only fibres with all 10 COEFFS rows.

    PYTHONNOUSERSITE=1 python -I scripts/pdf_uncertainty_demo.py
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import catalog as cat                # noqa: E402
from desi_lvm_rsp import library as lib                # noqa: E402
from desi_lvm_rsp import pdf_propagation as pp         # noqa: E402
from astropy.io import fits

LIBF = ROOT / "data/processed/pilot/desi-pilot-obs-cl-10.fits"
DAPF = ROOT / "data/raw/lvmdap_test_fit/junk-00010553_few_desi_05.dap.fits.gz"
OUT = ROOT / "reports/19_pdf_uncertainty/19_pdf_uncertainty.json"
with fits.open(LIBF) as h:
    cubes = {idx: np.asarray(h[idx].data, float) for idx, _, _ in lib.PDF_CUBES}
    par = h["PARAMETERS"].data
    lim = {}
    for idx, xc, yc in lib.PDF_CUBES:                  # limits from the stored WCS (CDELT = range/100)
        hd = h[idx].header
        lim[xc] = (hd["CRVAL1"], hd["CRVAL1"] + 100 * hd["CDELT1"]); lim[yc] = (hd["CRVAL2"], hd["CRVAL2"] + 100 * hd["CDELT2"])
with fits.open(DAPF) as h:
    C = h["COEFFS"].data; R = h["RSP"].data
assert np.allclose(np.asarray(C["TEFF"][:10]), par["TEFF"], atol=1e-4)
res = {"library": str(LIBF), "library_sha256": cat.sha256_file(LIBF), "dap": str(DAPF), "dap_sha256": cat.sha256_file(DAPF),
       "limits": lim, "fibres": {}}
for f in np.unique(C["id_fib"]):
    m = C["id_fib"] == f
    if m.sum() != 10 or not np.array_equal(C["rsp"][m], np.arange(10)):
        continue
    c, e = np.asarray(C["COEFF"][m], float), np.asarray(C["Err.Coeff"][m], float)
    st = pp.marginal_stats(pp.mixture(cubes, c), lim)
    mc = pp.coefficient_mc(cubes, c, e, lim, n=200, seed=42)
    w = np.clip(c, 0, None) / np.clip(c, 0, None).sum()
    lw = {p: float((w * par[p]).sum()) for p in ("TEFF", "LOGG", "MET", "ALPHAM")}
    r = R[R["id_fib"] == f][0]
    res["fibres"][int(f)] = {"n_nonzero_coeff": int((c > 0).sum()), "pdf": st, "coeff_mc_std_of_mean": mc,
                             "central_values_weighted": lw,
                             "dap_rsp": {"Teff": float(r["Teff"]), "e_Teff": float(r["e_Teff"]), "Log_g": float(r["Log_g"]),
                                         "e_Log_g": float(r["e_Log_g"]), "Fe": float(r["Fe"]), "e_Fe": float(r["e_Fe"]),
                                         "alpha": float(r["alpha"]), "e_alpha": float(r["e_alpha"])}}
OUT.write_text(json.dumps(res, indent=1))
print(f"{'fib':>3} {'nc':>2} | {'logT pdf mean±std':>18} {'MCσ':>6} {'cen':>6} {'DAP logT':>8} | {'logg pdf':>12} {'MCσ':>5} {'DAP':>10} | {'[Fe/H] pdf':>12} {'MCσ':>5} {'DAP':>12} | {'[a/Fe] pdf':>11} {'DAP':>11}")
for f, d in res["fibres"].items():
    p, mc, cv, dr = d["pdf"], d["coeff_mc_std_of_mean"], d["central_values_weighted"], d["dap_rsp"]
    print(f"{f:3d} {d['n_nonzero_coeff']:2d} | {p['TEFF']['mean']:.4f}±{p['TEFF']['std']:.4f} {mc['TEFF']:.4f} {cv['TEFF']:.4f} {np.log10(dr['Teff']):.4f}  | "
          f"{p['LOGG']['mean']:.2f}±{p['LOGG']['std']:.2f} {mc['LOGG']:.3f} {dr['Log_g']:.2f}±{dr['e_Log_g']:.2f} | "
          f"{p['MET']['mean']:.2f}±{p['MET']['std']:.2f} {mc['MET']:.3f} {dr['Fe']:.2f}±{dr['e_Fe']:.3f} | "
          f"{p['ALPHAM']['mean']:.2f}±{p['ALPHAM']['std']:.2f} {dr['alpha']:.2f}±{dr['e_alpha']:.3f}")
