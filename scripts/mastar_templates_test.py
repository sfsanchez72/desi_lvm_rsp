#!/usr/bin/env python
"""D-58: LVM-DAP fits of the MaStar template spectra themselves with the DESI D-57 templates.

  frames           simulated frames (SFrame layout, one spectrum per row) of the 342 templates and of their 1235 input spectra
  run SET PART N   LVM-DAP fits of the frames of a set, part PART of N
  compare          reports/36_mastar_templates: fitted minus MaStar parameters
Sets: a342, a1235 = DESI D-57 (342; 36 for the non-linear part); m1235 = the same spectra with the MaStar 342 and 36 (control);
w342 = a342 with the upper limit of the broadening at 150 instead of 30 km/s (MaStar has lower resolution).
The spectra are used as they are (MaStar is not corrected for extinction), with white noise for S/N = 50 at 5450-5550 A.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recovery_test as rt                       # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
D, OUT = rt.S / "mastar_templates", ROOT / "reports/36_mastar_templates"
M = os.environ.get("LVMDAP_WORKDIR", ".") + "/my_templates/mstar-stlib-{}.fits.gz"
M2 = str(rt.S / "mastar_v2/mstar-stlib-v2-cl-{}.fits.gz")   # D-59: corrected zero point (CRVAL1 3650); the 1235 are right as they are
SRC = {"342": M2.format(342), "1235": M.format("n1235-SN5")}
DESI = str(ROOT / "data/processed/two_stage_d57/desi-d57ts-obs-cl-{}.fits")
DESI60 = str(ROOT / "data/processed/two_stage_d60/desi-d60ts-obs-cl-{}.fits")   # D-60
SETS = {"a342": ("342", DESI, 30), "a1235": ("1235", DESI, 30), "m1235": ("1235", M2, 30), "w342": ("342", DESI, 150),
        "b1235": ("1235", DESI60, 30), "b342": ("342", DESI60, 30)}
P = {"lteff": ("Teff", "TEFF"), "logg": ("Log_g", "LOGG"), "feh": ("Fe", "MET"), "afe": ("alpha", "ALPHAM")}
NF, SN = 110, 50.0


def frames():
    from astropy.io import fits
    w = 3600 + 0.5 * np.arange(rt.NW); rng = np.random.default_rng(58); (D / "yaml").mkdir(parents=True, exist_ok=True); nf = {}
    with fits.open(rt.TEMPLATE) as h:
        for name, f in SRC.items():
            m = fits.open(f); x = m[0].header; wm = x["CRVAL1"] + x["CDELT1"] * np.arange(x["NAXIS1"]); F = m[0].data.astype(float)
            order = np.random.default_rng(1).permutation(len(F)); nf[name] = int(np.ceil(len(F) / NF)); T = []
            for k in range(nf[name]):
                ix = order[k * NF:(k + 1) * NF]; n = len(ix); Y = np.array([np.interp(w, wm, F[i]) for i in ix])
                s = np.median(Y[:, (w > 5450) & (w < 5550)], 1) / SN; Y = (Y + rng.normal(size=Y.shape) * s[:, None]) * rt.SCALE
                V = np.repeat(1 / (s * rt.SCALE)[:, None] ** 2, rt.NW, 1); V[:, (w < wm[0]) | (w > wm[-1])] = 0
                b = h["SLITMAP"].data; b = b[np.resize(np.flatnonzero((b["targettype"] == "science") & (b["fibstatus"] == 0)), n)].copy()
                b["fiberid"] = np.arange(1, n + 1); b["ra"], b["dec"] = 100 + 0.01 * (np.arange(n) % 11), 0.01 * (np.arange(n) // 11)
                hh = fits.Header([("EXPOSURE", k + 1), ("POSCIRA", 100.05), ("POSCIDE", 0.05), ("POSCIPA", 0.0), ("COMMENT", "MaStar template spectra; not an LVM exposure")])
                z = np.zeros((n, rt.NW), np.float32)
                fits.HDUList([fits.PrimaryHDU(header=hh), fits.ImageHDU(Y.astype(np.float32), h["FLUX"].header, "FLUX"), fits.ImageHDU(V.astype(np.float32), h["IVAR"].header, "IVAR"),
                              fits.ImageHDU((V == 0).astype(np.uint8), h["MASK"].header, "MASK"), fits.ImageHDU(w.astype(np.float32), h["WAVE"].header, "WAVE"),
                              fits.ImageHDU(z + (w / 1800).astype(np.float32), h["LSF"].header, "LSF"), fits.ImageHDU(z, h["SKY"].header, "SKY"),
                              fits.BinTableHDU(b, name="SLITMAP")]).writeto(D / f"mastar{name}_{k}.fits", overwrite=True)
                T.append(pd.DataFrame({"frame": k, "row": np.arange(n), "template": ix, **{a: np.asarray(m["PARAMETERS"].data[c][ix], float) for a, (_, c) in P.items()}}))
            pd.concat(T).to_csv(D / f"truth_{name}.csv", index=False)
    yamls(SETS, nf)
    print("frames", nf)


def yamls(sets, nf):
    import yaml
    for s in sets:
        name, lib, smax = SETS[s]
        for k in range(nf[name]):
            c = yaml.safe_load((rt.D / "yaml/sim_0.yaml").read_text()); o = D / f"out/{s}/{k}"; o.mkdir(parents=True, exist_ok=True)
            c.update({"output_path": str(o) + "/", "rsp-file": lib.format(342), "rsp-nl-file": lib.format(36), "sigma": [1, 5, 0.1, smax]})
            (D / f"yaml/{s}_{k}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))


def run(s, part=0, n=1):
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH=str(rt.MT / "code"), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    name, bad = SETS[s][0], 0; K = len(list(D.glob(f"mastar{name}_*.fits")))
    for k in range(int(part), K, int(n)):
        out = D / f"out/{s}/{k}/{s}-{k}.dap.fits.gz"
        if out.exists():
            continue
        with open(D / f"run_{s}_{k}.log", "w") as f:
            r = subprocess.run(["nice", "-n", "10", f"{rt.ENV}/bin/python", f"{rt.ENV}/bin/lvm-dap-conf", str(D / f"mastar{name}_{k}.fits"), f"{s}-{k}", str(D / f"yaml/{s}_{k}.yaml"),
                                "--output-profile", "compact", "--fiber-workers", "4"], cwd=os.environ.get("LVMDAP_WORKDIR", "."), env=env, stdout=f, stderr=subprocess.STDOUT)
        ok = r.returncode == 0 and out.exists(); bad += not ok; print(s, k, "ok" if ok else f"FAILED {r.returncode}", flush=True)
    sys.exit(bad > 0)


def collect(s):
    from astropy.io import fits
    t = pd.read_csv(D / f"truth_{SETS[s][0]}.csv"); R = []
    for k, q in t.groupby("frame"):
        f = D / f"out/{s}/{k}/{s}-{k}.dap.fits.gz"
        if not f.exists():
            print("missing", s, k); continue
        r = fits.getdata(f, "RSP"); q = q.sort_values("row").reset_index(drop=True)
        if not np.array_equal([int(str(x).split(".")[1]) for x in r["id"]], q.row + 1):
            raise SystemExit(f"rows of {s} {k} do not match")
        for a, (c, _) in P.items():
            v = np.asarray(r[c], float); q["r_" + a] = np.log10(v) if a == "lteff" else v
        q["av"], q["v"], q["sigma"], q["chi2"], q["fitted"] = np.asarray(r["Av"], float), np.asarray(r["z"], float) * 299792.458, np.asarray(r["disp"], float), np.asarray(r["MIN_CHISQ"], float), np.isfinite(np.asarray(r["e_z"], float))
        R.append(q)
    return pd.concat(R, ignore_index=True) if R else None


def stats(g, rng):
    o = {"N": len(g), "Av": round(float(g.av.median()), 3), "v": round(float(g.v.median()), 1), "sigma": round(float(g.sigma.median()), 1), "chi2": round(float(g.chi2.median()), 3)}
    for a in P:
        d = (g["r_" + a] - g[a]).to_numpy(); m = np.median(d)
        o[a] = {"bias": round(float(m), 4), "e_bias": round(float(np.std([np.median(rng.choice(d, d.size)) for _ in range(300)])), 4), "scatter": round(float(1.4826 * np.median(np.abs(d - m))), 4),
                "slope": round(float(np.polyfit(g[a], g["r_" + a], 1)[0]), 3), "corr": round(float(np.corrcoef(g[a], g["r_" + a])[0, 1]), 3)}
    return o


def compare():
    OUT.mkdir(exist_ok=True); rng = np.random.default_rng(58); S = {}
    for s in SETS:
        r = collect(s)
        if r is None:
            continue
        r.to_csv(OUT / f"{s}.csv", index=False); g = r[r.fitted]; T = 10 ** g.lteff; S[s] = {"not_fitted": int((~r.fitted).sum()), "all": stats(g, rng)}
        for n, k in (("giants logg<3.5", g.logg < 3.5), ("dwarfs Teff<5000", (g.logg >= 3.5) & (T < 5000)), ("dwarfs 5000-7000", (g.logg >= 3.5) & (T >= 5000) & (T < 7000)), ("dwarfs >7000", (g.logg >= 3.5) & (T >= 7000))):
            if k.sum() >= 5:
                S[s][n] = stats(g[k], rng)
    (OUT / "36_summary.json").write_text(json.dumps(S, indent=1))
    for s, v in S.items():
        for n, o in v.items():
            if n != "not_fitted":
                print(f"{s:6s}{n:18s} N={o['N']:4d} Av {o['Av']:.2f} sig {o['sigma']:.0f} " + "  ".join(f"{a} {o[a]['bias']:+.3f}±{o[a]['e_bias']:.3f} ({o[a]['scatter']:.3f}; {o[a]['slope']:.2f})" for a in P))


if __name__ == "__main__":
    {"frames": frames, "yaml": lambda *s: yamls(s, {n: len(list(D.glob(f"mastar{n}_*.fits"))) for n in SRC}), "run": run, "compare": compare}[sys.argv[1]](*sys.argv[2:])
