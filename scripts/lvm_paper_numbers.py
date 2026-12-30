#!/usr/bin/env python
"""Numbers of the MaStar comparison in the article: lvm_paper_numbers.py REPORT_DIR OBS_ARM (as in reports/37 paper_numbers.json)."""
import os
import gzip, io, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from astropy.io import fits
ROOT = Path(os.environ.get("DESI_RSP_STORAGE", ".") + "/mastar_test/out"); W = ("3700-4500", "4500-5800", "5800-7600", "7600-9800"); C = 299792.458


def vel(z):
    e, arm = z; o = {}
    for a in ("mastar2", arm):
        with fits.open(io.BytesIO(gzip.open(next((ROOT / a / e).glob("dap-*.dap.fits.gz"))).read())) as h:
            r = h["RSP"].data; o[a] = [np.asarray(r["z"], float) * C, np.asarray(r["e_z"], float), np.asarray(h["BEST_ELINES_R_1_C01"].data["vel_Halpha_6562.85_best_C01"], float), np.asarray(r["med_flux"] / r["e_med_flux"], float), np.asarray(r["id"]).astype(str)]
    x, y = o["mastar2"], o[arm]; assert np.array_equal(x[4], y[4])
    ok = (x[3] >= 10) & np.isfinite(x[0] * x[1] * x[2] * y[0] * y[1] * y[2]); g = lambda v: float(np.median(v[ok])) if ok.any() else None
    return int(ok.sum()), g(x[2] - x[0]), g(y[2] - y[0]), g(y[0] - x[0])


def main(P, arm):
    P = Path(P); D = json.loads((P / "per_exposure.json").read_text()); S = json.loads((P / "summary.json").read_text())["arms"]; use = [e for e in D if "obs" in D[e]]; rng = np.random.default_rng(49)
    med = lambda v: [round(float(np.median(v)), 4), round(float(np.std([np.median(rng.choice(v, len(v))) for _ in range(1000)])), 4)]
    O = {"N": sum(D[e]["n_spec"] for e in use), "exposures": len(use)}
    for a in ("obs", "mod"):
        m = np.array([np.median(np.array(D[e][a]["chi2"]) / np.array(D[e]["mastar"]["chi2"])) for e in use]); r = O[a] = {"chi2 ratio all, lower": [S[a]["chi2 ratio"], S[a]["chi2 lower"]], "per exposure chi2 ratio": med(m), "exposures lower": int((m < 1).sum())}
        r["diff"] = {k: [round(v, 3) for v in S[a][k + " diff"]] for k in ("Teff", "Log_g", "Fe", "alpha", "Av")}
        d = lambda k, E: np.concatenate([np.array(D[e][a][k], float) - np.array(D[e]["mastar"][k], float) for e in E])
        r["without 00010553"] = {k: round(float(np.nanmedian(d(k, [e for e in use if e != "00010553"]))), 3) for k in r["diff"]}
        r["only 00010553"] = {k: round(float(np.nanmedian(d(k, ["00010553"]))), 3) for k in r["diff"]}
        r["exposures with positive diff"] = {k: int(sum(np.nanmedian(d(k, [e])) > 0 for e in use)) for k in r["diff"]}
        for k in ("np_flux_Halpha", "np_flux_OIII", "np_flux_Hbeta"):
            x = np.concatenate([np.array(D[e][a][k], float) / np.array(D[e]["mastar"][k], float) - 1 for e in use]); r[k] = {"median_%": [round(100 * v, 2) for v in S[a][k + " rel.diff"]], "median_abs_%": round(100 * float(np.nanmedian(abs(x))), 2)}
        r["windows lower"] = [S[a][w + " lower than MaStar"][0] for w in W]
    O["windows %"] = {a: [round(100 * S[a][w][0], 2) for w in W] for a in ("mastar", "obs", "mod")}; O["noise obs %"] = [round(100 * S["obs"][w][2], 2) for w in W]
    with ProcessPoolExecutor(3) as p:
        V = [v for v in p.map(vel, [(e, arm) for e in use]) if v[0] >= 3]
    O["velocity"] = {k: med(np.array([v[i] for v in V])) for i, k in ((1, "gas-stars MaStar"), (2, "gas-stars DESI"), (3, "stars DESI-MaStar"))}
    (P / "lvm_paper_numbers.json").write_text(json.dumps(O, indent=1)); print(P.name, json.dumps(O))


if __name__ == "__main__":
    main(*sys.argv[1:])
